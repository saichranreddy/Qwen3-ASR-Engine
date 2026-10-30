"""Stage 5: the Qwen3-1.7B backbone.

28 decoder layers, hidden 2048, 16 query heads / 8 KV heads (GQA), head_dim 128,
SwiGLU MLP, RMSNorm, RoPE (theta 1e6), tied input/output embeddings.

Two entry points:

  forward()  prefill - one prompt (possibly batched on dim 0), causal attention,
             writes its keys/values into the cache.
  step()     decode  - one new token per sequence, attends over each sequence's
             whole cache with a validity mask.  Shapes are fixed for a given
             (batch, capacity), which is what lets us CUDA-graph it later.

GQA is done with enable_gqa=True: broadcasting 8 KV heads to 16 query heads instead
of materialising a copy.  A repeat_interleave here would move ~1.6 GB per layer per
decode step and dominate everything.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

HIDDEN = 2048
LAYERS = 28
N_Q_HEADS = 16
N_KV_HEADS = 8
HEAD_DIM = 128
FFN = 6144
VOCAB = 151936
EPS = 1e-6
ROPE_THETA = 1_000_000


class RMSNorm(nn.Module):
    def __init__(self, d, eps=EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        # fused kernel: one dispatch instead of ~7 elementwise ops x 56 norms per step
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def rope_tables(seq_len, device, dtype=torch.float32):
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, device=device).float() / HEAD_DIM))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x, cos, sin):
    """x: (B, H, L, D).  cos/sin: (L, D) shared, or (B, D) per sequence."""
    def rotate_half(t):
        a, b = t.chunk(2, dim=-1)
        return torch.cat([-b, a], dim=-1)

    # cos/sin arrive already broadcastable to x's (B, H, L, D); only dtype is forced
    return x * cos.to(x.dtype) + rotate_half(x) * sin.to(x.dtype)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(HIDDEN, N_Q_HEADS * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(HIDDEN, N_KV_HEADS * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(HIDDEN, N_KV_HEADS * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(N_Q_HEADS * HEAD_DIM, HIDDEN, bias=False)
        self.q_norm = RMSNorm(HEAD_DIM)
        self.k_norm = RMSNorm(HEAD_DIM)

    def _qkv(self, x, cos, sin):
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, N_Q_HEADS, HEAD_DIM)
        k = self.k_proj(x).view(B, L, N_KV_HEADS, HEAD_DIM)
        v = self.v_proj(x).view(B, L, N_KV_HEADS, HEAD_DIM)
        q = apply_rope(self.q_norm(q).transpose(1, 2), cos, sin)
        k = apply_rope(self.k_norm(k).transpose(1, 2), cos, sin)
        return q, k, v.transpose(1, 2)

    def forward(self, x, cos, sin, cache, layer_idx, start):
        """Prefill: causal attention over the prompt, cache written at [start:start+L]."""
        B, L, _ = x.shape
        q, k, v = self._qkv(x, cos[None, None], sin[None, None])
        if cache is not None:
            cache.write(layer_idx, slice(start, start + L), k, v)
            if start > 0:                      # only when a cached prefix is attended
                k, v = cache.read(layer_idx, start + L)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=L > 1, enable_gqa=True,
                                           scale=HEAD_DIM ** -0.5)
        return self.o_proj(y.transpose(1, 2).reshape(B, L, HIDDEN))

    def step(self, x, cos, sin, cache, layer_idx, pos, key_mask=None, t=None):
        """Decode: write one token at `pos` (B,), attend over keys [0, t).

        `t` is the current sequence length INCLUDING this token. Slicing to it avoids
        touching the whole preallocated cache every layer every step.  `key_mask` is
        only needed when sequences are at different lengths.
        """
        B = x.shape[0]
        q, k, v = self._qkv(x, cos[:, None, None], sin[:, None, None])   # k,v: (B,kv,1,D)
        cache.write(layer_idx, pos, k, v)
        if not cache.fp8 and key_mask is None and t is not None:
            # bf16 in-place path: the cache is read directly, so no (B,kv,T,D)
            # dequantised copy is allocated - this is what keeps a CUDA graph small
            from .fp8_attn import fused_decode_attention_bf16
            y = fused_decode_attention_bf16(q[:, :, 0], cache.k[layer_idx],
                                            cache.v[layer_idx], t,
                                            HEAD_DIM ** -0.5).unsqueeze(2)
        elif cache.fp8 and key_mask is None and t is not None:
            # fused int8 path: dequant happens inside the kernel, so only 1 byte per
            # element is ever read from HBM (dequantising outside measured 13x slower)
            from .fp8_attn import fused_decode_attention
            y = fused_decode_attention(q[:, :, 0], cache.k[layer_idx], cache.v[layer_idx],
                                       cache.ks[layer_idx], cache.vs[layer_idx], t,
                                       HEAD_DIM ** -0.5).unsqueeze(2)
        else:
            kk, vv = cache.read(layer_idx, cache.capacity if t is None else t)
            y = F.scaled_dot_product_attention(q, kk, vv, attn_mask=key_mask,
                                               enable_gqa=True, scale=HEAD_DIM ** -0.5)
        return self.o_proj(y.transpose(1, 2).reshape(B, 1, HIDDEN))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, FFN, bias=False)
        self.up_proj = nn.Linear(HIDDEN, FFN, bias=False)
        self.down_proj = nn.Linear(FFN, HIDDEN, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = RMSNorm(HIDDEN)
        self.self_attn = Attention()
        self.post_attention_layernorm = RMSNorm(HIDDEN)
        self.mlp = MLP()

    def forward(self, x, cos, sin, cache, layer_idx, start):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, layer_idx, start)
        return x + self.mlp(self.post_attention_layernorm(x))

    def step(self, x, cos, sin, cache, layer_idx, pos, key_mask=None, t=None):
        x = x + self.self_attn.step(self.input_layernorm(x), cos, sin, cache, layer_idx,
                                    pos, key_mask, t)
        return x + self.mlp(self.post_attention_layernorm(x))


KV8_MAX = 127.0   # symmetric int8 range (A100 has no fp8 tensor core; int8 is
                 # the same 1 byte/token and at least as accurate as e4m3 at equal bits)


class KVCache:
    """One buffer per layer for K and V, optionally stored in fp8.

    bf16 mode:  (B, kv_heads, capacity, head_dim) bf16
    fp8  mode:  (B, kv_heads, capacity, head_dim) float8_e4m3fn
                + (B, kv_heads, capacity, 1) fp32 scale, one per token per head.

    Quantise at write, dequantise at read.  Weights and all arithmetic stay bf16 -
    this is the same trade Baseten describe ("attention computation remains in full
    precision, each layer recomputes its cache from full-precision activations").
    """

    def __init__(self, batch, capacity, device="cuda", dtype=torch.bfloat16, layers=LAYERS,
                 fp8=False):
        shape = (batch, N_KV_HEADS, capacity, HEAD_DIM)
        self.fp8 = fp8
        store = torch.int8 if fp8 else dtype
        self.k = [torch.zeros(shape, device=device, dtype=store) for _ in range(layers)]
        self.v = [torch.zeros(shape, device=device, dtype=store) for _ in range(layers)]
        self.ks = self.vs = None
        if fp8:
            sshape = (batch, N_KV_HEADS, capacity, 1)
            self.ks = [torch.ones(sshape, device=device, dtype=torch.float32) for _ in range(layers)]
            self.vs = [torch.ones(sshape, device=device, dtype=torch.float32) for _ in range(layers)]
        self.capacity = capacity

    def _quant(self, x):
        s = (x.float().abs().amax(-1, keepdim=True) / KV8_MAX).clamp_min(1e-8)
        return (x.float() / s).round().clamp(-KV8_MAX, KV8_MAX).to(torch.int8), s

    def write(self, layer, idx, k, v):
        """idx: a slice for prefill, or a (B,) tensor of positions for decode.
        k, v are (B, kv, L, D); for decode L == 1 and each row writes at its own pos."""
        if self.fp8:
            qk, sk = self._quant(k)
            qv, sv = self._quant(v)
        else:
            qk, qv, sk, sv = k, v, None, None
        kt, vt, kst, vst = self.k[layer], self.v[layer], self.ks, self.vs
        if isinstance(idx, torch.Tensor):
            b = torch.arange(k.shape[0], device=k.device)
            kt[b, :, idx] = qk[:, :, 0]
            vt[b, :, idx] = qv[:, :, 0]
            if self.fp8:
                kst[layer][b, :, idx] = sk[:, :, 0]
                vst[layer][b, :, idx] = sv[:, :, 0]
        else:
            kt[:, :, idx] = qk
            vt[:, :, idx] = qv
            if self.fp8:
                kst[layer][:, :, idx] = sk
                vst[layer][:, :, idx] = sv

    def read(self, layer, t):
        if not self.fp8:
            return self.k[layer][:, :, :t], self.v[layer][:, :, :t]
        k = self.k[layer][:, :, :t].float() * self.ks[layer][:, :, :t]
        v = self.v[layer][:, :, :t].float() * self.vs[layer][:, :, :t]
        return k.to(torch.bfloat16), v.to(torch.bfloat16)

    def view(self, lo, hi):
        """A batch slice of the same buffers (no copy - batch is dim 0)."""
        c = KVCache.__new__(KVCache)
        c.fp8 = self.fp8
        c.k = [t[lo:hi] for t in self.k]
        c.v = [t[lo:hi] for t in self.v]
        c.ks = None if self.ks is None else [t[lo:hi] for t in self.ks]
        c.vs = None if self.vs is None else [t[lo:hi] for t in self.vs]
        c.capacity = self.capacity
        return c

    @property
    def nbytes(self):
        tot = sum(t.numel() * t.element_size() for t in self.k + self.v)
        if self.fp8:
            tot += sum(t.numel() * t.element_size() for t in self.ks + self.vs)
        return tot


class LLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.layers = nn.ModuleList(DecoderLayer() for _ in range(LAYERS))
        self.norm = RMSNorm(HIDDEN)
        self.register_buffer("_rope_c", torch.empty(0), persistent=False)

    def _rope(self, n, device):
        """Grow the cos/sin table to at least n positions."""
        if self._rope_c.shape[0] < n:
            c, s = rope_tables(n, device)
            self._rope_c, self._rope_s = c, s
        return self._rope_c, self._rope_s

    def forward(self, embeds, cache=None, start=0):
        """Prefill. Returns logits for the last position only."""
        B, L, _ = embeds.shape
        cos, sin = self._rope(start + L, embeds.device)
        cos, sin = cos[start:start + L], sin[start:start + L]
        x = embeds
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, cache, i, start)
        return F.linear(self.norm(x)[:, -1:], self.embed_tokens.weight)

    @torch.inference_mode()
    def generate_greedy(self, embeds, cache, max_new_tokens, eos_ids, start=0):
        """Single-sequence greedy loop (reference path and parity checks)."""
        B = embeds.shape[0]
        logits = self.forward(embeds, cache, start=start)
        start += embeds.shape[1]
        ids = logits[:, -1].argmax(-1, keepdim=True)
        tokens = [ids]
        pos = torch.full((B,), start, dtype=torch.long, device=embeds.device)
        t = start + 1
        for _ in range(max_new_tokens - 1):
            if all(int(i) in eos_ids for i in ids[:, 0]):
                break
            logits = self.step(ids, cache, pos, None, t)   # single sequence: no mask needed
            pos = pos + 1
            t += 1
            ids = logits[:, -1].argmax(-1, keepdim=True)
            tokens.append(ids)
        return torch.cat(tokens, dim=1)

    def step(self, tokens, cache, pos, key_mask=None, t=None):
        """Decode one token per sequence.  pos: (B,) write index; t: length incl. token."""
        cos, sin = self._rope(cache.capacity, tokens.device)
        cos, sin = cos[pos], sin[pos]                       # (B, D)
        x = self.embed_tokens(tokens)                       # (B, 1, H)
        for i, layer in enumerate(self.layers):
            x = layer.step(x, cos, sin, cache, i, pos, key_mask, t)
        return F.linear(self.norm(x)[:, -1:], self.embed_tokens.weight)
