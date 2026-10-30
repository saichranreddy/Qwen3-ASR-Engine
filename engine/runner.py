"""Batched decode.

One process-wide KV cache with `max_batch` slots, filled by per-request prefill and
then stepped together.  The decode step has fixed shapes, so it is captured in a CUDA
graph: per-step cost becomes GPU work instead of ~300 kernel launches.

Length handling: every step attends over the full capacity with a validity mask
(`arange(cap) <= pos`).  That keeps the shapes static for graph capture; the wasted
masked-out lanes cost far less than per-step kernel launches did.
"""
import torch

from .llm import HEAD_DIM, N_KV_HEADS, KVCache

EOS = (151643, 151645)


class DecodeGraph:
    """CUDA-graph the decode step.

    Two layers, both needed:
      torch.compile  - fuses the ~2,800 Python-dispatched ops into a few kernels
                       (37.0 -> 14.4 ms/step at batch 10)
      CUDAGraph      - removes the remaining per-kernel launch cost
                       (14.4 -> 4.7 ms/step at batch 10)

    torch.compile's own `reduce-overhead` mode cannot capture this because the KV
    cache is mutated in place, so we capture the compiled function ourselves.
    """

    def __init__(self, llm, cache, batch, dtype=torch.bfloat16, compile_step=True):
        self.llm, self.cache, self.B = llm, cache, batch
        self._fn = llm.step
        if compile_step:
            # inductor's own cudagraph trees collide with a manual capture, so compile
            # for kernel fusion only and let us own the graph
            self._fn = torch.compile(llm.step, dynamic=False, fullgraph=False,
                                     options={"triton.cudagraphs": False})
        dev = cache.k[0].device
        self.tokens = torch.zeros(batch, 1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(batch, dtype=torch.long, device=dev)
        self._arange = torch.arange(cache.capacity, device=dev)
        self.out = None

    def _mask(self):
        # (B, 1, 1, cap) - key j is visible when j <= pos[b]
        return (self._arange[None, :] <= self.pos[:, None])[:, None, None, :]

    def _run(self):
        # `t` is a plain int so the compiled graph has no length-dependent shapes;
        # correctness is carried by the mask, which is built from self.pos.
        return self._fn(self.tokens, self.cache, self.pos, self._mask(), None)

    def capture(self):
        for _ in range(5):          # warm the allocator / cuBLAS handles first
            self._run()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self._run()
        self.graph.replay()
        torch.cuda.synchronize()
        return self

    def step(self, tokens, pos):
        self.tokens.copy_(tokens)
        self.pos.copy_(pos)
        self.graph.replay()
        return self.out

    def step_sync(self, tokens, pos):
        out = self.step(tokens, pos)
        torch.cuda.synchronize()
        return out


GRAPH_BUCKETS = (10, 20, 40, 80)


class BatchRunner:
    """Decode in fixed-size buckets.

    A CUDA graph holds every intermediate allocation it captured (~1.1 GB per
    sequence), so capturing at 640 is impossible.  Instead we capture a few small
    buckets once and route each decode step through the smallest bucket that fits,
    padding the tail with inactive slots.  Padded slots still attend over a valid
    (all-zero) cache and their tokens are simply ignored.
    """

    def __init__(self, engine, batch, capacity, use_graph=True, prefill_block=64,
                 buckets=GRAPH_BUCKETS):
        self.eng = engine
        self.B, self.cap = batch, capacity
        self.prefill_block = prefill_block
        self.cache = KVCache(batch, capacity, engine.device, engine.dtype, fp8=getattr(engine, 'fp8', False))
        self.buckets = []
        if use_graph:
            for b in buckets:
                if b > batch:
                    break
                try:
                    self.buckets.append((b, DecodeGraph(engine.llm, self.cache.view(0, b), b).capture()))
                except Exception:
                    break
        self.graph = self.buckets[-1][1] if self.buckets else None

    def _step(self, nxt, pos, t):
        """t: number of keys to attend over (this step's token included)."""
        B = nxt.shape[0]
        for b, g in self.buckets:            # buckets are ascending
            if B <= b:
                if B < b:                    # pad the tail with inactive slots
                    nxt_p = torch.zeros(b, 1, dtype=nxt.dtype, device=nxt.device)
                    nxt_p[:B] = nxt
                    pos_p = torch.zeros(b, dtype=pos.dtype, device=pos.device)
                    pos_p[:B] = pos
                else:
                    nxt_p, pos_p = nxt, pos
                out = g.step(nxt_p, pos_p)
                return out if B == b else out[:B]
        mask = None
        if not bool((pos == pos[0]).all()):
            arange = torch.arange(t, device=nxt.device)
            mask = (arange[None, :] <= pos[:, None])[:, None, None, :]
        return self.eng.llm.step(nxt, self.cache, pos, mask, t)

    @torch.inference_mode()
    def run(self, wavs, input_ids, max_new=2048):
        """wavs: list of float32 arrays.  input_ids: list of (S,) long prompts (same S).
        Returns list of generated token lists."""
        B = len(wavs)
        assert B <= self.B, "batch larger than the cache"
        audio, _ = self.eng.embeddings(wavs)

        # 1. prefill in blocks.  One sequence at a time is a skinny GEMM (GEMV-ish,
        #    ~126 TFLOP/s); 64 sequences together is a real matrix and much faster.
        #    Prompts here share a length (all chunks are the same duration).
        S = input_ids[0].shape[0]
        ids_all = torch.stack([p.to(self.eng.device) for p in input_ids])
        mask_all = ids_all == 151676
        emb_all = self.eng.llm.embed_tokens(ids_all)
        counts = mask_all.sum(-1).tolist()
        off = 0
        for b, n in enumerate(counts):
            emb_all[b][mask_all[b]] = audio[off:off + n].to(emb_all.dtype)
            off += n

        done = []
        for lo in range(0, B, self.prefill_block):
            hi = min(lo + self.prefill_block, B)
            logits = self.eng.llm(emb_all[lo:hi], self.cache.view(lo, hi))
            done.extend(logits[:, -1].argmax(-1).tolist())
        pos = torch.full((B,), S, dtype=torch.long, device=self.eng.device)
        nxt = torch.tensor(done, dtype=torch.long, device=self.eng.device).view(B, 1)

        # 2. decode
        out = [[t] for t in done]
        finished = [t in EOS for t in done]
        t = S + 1
        for _ in range(max_new - 1):
            if all(finished):
                break
            logits = self._step(nxt, pos, t)
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            pos = pos + 1
            t += 1
            toks = nxt[:, 0].tolist()          # one sync per step, not one per sequence
            for b, tok in enumerate(toks):
                if not finished[b]:
                    out[b].append(tok)
                    if tok in EOS:
                        finished[b] = True
        return out
