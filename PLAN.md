# Qwen3-ASR-1.7B inference engine — plan

Owner: Charan. Every decision goes through him; nothing starts without his word.
Goal: an open-source inference engine that **beats Baseten's published Qwen3-ASR numbers**,
with an end-to-end explanation Charan can read and defend, then a reply on Baseten's tweet.

## The bar (Baseten, 2026-10-28, blog: /blog/fastest-lowest-cost-qwen3-asr-batch-transcription)
Hardware: ONE RTX PRO 6000. Model: Qwen3-ASR-1.7B, same weights. Baseline: vanilla vLLM.

| metric | Baseten | vanilla vLLM |
|---|---|---|
| throughput, 5-min clips, conc 64 | 2,645 audio-s/s | ~380 |
| throughput, 1-hour files | 3,128 audio-s/s | — |
| median latency, 5-min, conc 64 | 7.3 s | 50 s |
| single request, 5-min clip | 1.5 s | 5.1 s |
| cost | $0.0013 / audio-hour | $0.011 |
| WER (HF Open ASR Leaderboard avg) | 5.40 % | same |

Streaming (library page, NOT the blog): 64 concurrent streams, p95 finalization < 0.50 s.

Reference numbers from Qwen itself (arXiv:2601.21337, vLLM v0.14.0, CUDA graphs, bf16):
- 1.7B online conc 1: RTF 0.01483 (67.4x), TTFT 102 ms avg / 113 ms p95
- 1.7B online conc 128: RTF 0.1050 (1,219x), TTFT 3.4 s avg / 6.2 s p95
- 0.6B online conc 128: 2,000x
- Offline vs streaming WER (1.7B): 2.69 -> 3.33 average
- Max input per inference: 1,200 s; official long-audio path chunks on a low-energy boundary.

## Decisions (Charan)
- [2026-10-30] Headline hardware: **A100-80GB first** (local, free), rent RTX PRO 6000 later for the
  same-silicon claim — rental needs his explicit go-ahead.
- [2026-10-30] Scope v1: **batch/offline**, matching the blog. Streaming is phase 2.
- [2026-10-30] Correctness: **exact** — transcript must match HF greedy character-for-character.
  No KV quantization in the headline engine. Approximations only as a separately-reported side branch.
- [2026-10-30] Forget the local 0.6B Hindi fine-tune entirely; this is a clean 1.7B effort.

## Model facts (verified from the downloaded weights + upstream modeling code)
- Frontend: 128-bin log-mel, 16 kHz, hop 160 (10 ms), n_fft 400, slaney norm.
  Reference pads mel to a multiple of 100 frames (1 s); HF force-pads every clip to 30 s.
- Conv frontend: 3× (k3,s2,p1) over 1-s chunks -> 13 frames per chunk; + sinusoidal pos-emb (len 13).
- Audio encoder: 24 layers, d=1024, 16 heads, ffn 4096, non-causal, **attention windowed to 8 s**
  (n_window_infer=800 raw frames = 104 post-CNN frames). Windows are independent.
- Projector: 1024 -> 1024 (gelu) -> 2048.
- Backbone: Qwen3-1.7B — 28 layers, hidden 2048, 16 q / 8 kv heads, head_dim 128, ffn 6144,
  vocab 151936, tied embeddings, ctx 65536.
- Audio enters the LLM at **13 tokens/s** (5-min clip = 3,900 audio tokens; 1 h = 46,800).
- Decode: greedy, temperature 0. Prompt = chat template with `language <X><asr_text>` prefill.

Implied cost order: **LLM prefill over audio tokens >> audio encoder > mel > decode**.

## Phases
P0 setup + baseline reproduction  [doing]
- venv, transformers 5.x (qwen3_asr landed after 4.57), weights (done)
- bench harness reproducing Baseten's exact protocol: 10 s / 30 s / 1 m / 5 m / 30 m / 1 h, conc 1..64,
  RTF = audio-seconds / wall-seconds, median + p95, 300 s windows
- HF reference baseline (greedy) + vanilla vLLM baseline, both on A100-80GB
P1 our engine, exact parity
- own PyTorch: GPU mel, fused conv frontend, packed 8-s-window encoder, paged KV, batched greedy decode
- gate: transcripts identical to HF greedy on the eval set
P2 stage-wise optimisation (numbers before/after each)
P3 same-silicon head-to-head on RTX PRO 6000 (needs Charan's go-ahead)
P4 repo `Qwen3-ASR-Engine`, explainer walkthrough, benchmark page, tweet-ready summary

## Eval set (fixed, versioned)
LibriSpeech test-clean/test-other subsets, FLEURS en/zh/hi/es/de, plus 5/30/300/3600 s synthetic-load clips.
WER computed with the Indic-WER normaliser rules where relevant; report judged WER alongside strict.

## Rules
- One GPU job at a time. Report times in IST. No production deploys.
- Never destroy a rented box without explicit go-ahead; label new Vast instances `charan_`.
- Save every measurement to `results/`; sync derived artefacts to R2 `charan-experiments`.
- Anything quoted must come from a 300 s window and open-loop load, never closed-loop.

## P2 strategy (Charan, 2026-10-30): fp8 KV + parity proof
Decision: go after Baseten's 2,645x with fp8 KV (their own lever), plus better kernels,
batched prefill and overlap. Prove transcripts still match on a large eval set and publish
exact-match %.

Measured facts that shape this:
- Decode is KV-bandwidth-bound. bf16 KV at 64 concurrent x 3,920 ctx = 28.6 GB/step,
  0.86 ms/layer for attention alone -> ~15 s to emit 1,031 tokens -> exact ceiling ~1,290x.
- Naive fp8 is a LOSS: dequantising to bf16 before SDPA measured 11.5 ms/layer vs 0.86 ms
  bf16, because the dequant materialises 2 bytes/token in HBM (0.5 read + 1 write + 1 read).
- Therefore the dequant must be fused INTO the attention kernel. Triton 3.4 is available.
- Projected: fp8 ~1,900-2,600x (ties Baseten), 4-bit ~3,300x. Baseten's 7.3 s is below what
  fp8 at their 1.79 TB/s allows (~8.3 s), so they quantise harder than fp8 or their test
  text is shorter - record this before claiming a win.

P2 tasks
- [ ] Triton flash-decoding kernel: GQA, per-sequence lengths, fp8 (e4m3) and int4 KV,
      dequant in registers, split-K combine. Validate against bf16 SDPA.
- [ ] KV quantisation at write time: per-token-per-head scales; store scales alongside.
- [ ] Parity harness at scale: N>=200 clips (LibriSpeech + FLEURS en/zh/hi/es/de),
      report exact-match % and WER delta vs HF greedy for fp8 and int4.
- [ ] Batched prefill (currently 103 ms/request, sequential) and padding-free batching.
- [ ] Overlap prefill with decode (prefill is compute-bound, decode is bandwidth-bound).
- [ ] Encoder tiling: conv activations for 64x300 s OOM (59 GB); process chunks in tiles.
- [ ] Re-run the full protocol (10 s .. 1 h, conc 1..64) and record everything.

## CRITICAL correction (2026-10-30): Baseten chunks at 30 s
Three independent sources (their blog, their public deployment config, vLLM 0.29 source):
- "vLLM's OpenAI-compatible transcriptions endpoint ... chunks audio into 30-second windows and
  batches them through the model" - they kept that baseline behaviour.
- "Decode attention is memory-bound: every step reads every cached key and value for every running
  sequence, and with 1,000 30-second windows in flight, that is the whole cache, every step."
- Their docs: "/v1/audio/transcriptions decodes the whole upload before chunking it into 30 s
  pieces." Each chunk is its OWN engine sequence; texts are concatenated, no overlap.
Consequences:
- Their per-sequence context is ~390 tokens, not 3,900. KV traffic per generated token is ~10x
  lower than our whole-file engine. Their 2,645x is a CHUNKING result, not mainly a KV-quant one.
- Their WER 5.40% is the HF Open ASR Leaderboard figure (short clips), NOT measured on their
  chunked 5-min pipeline. The speed/accuracy trade of 30-s chunking is unpublished.
- KV quant is FP8 e4m3 via FlashInfer (Exact words: "Storing the KV cache in FP8 halves the bytes
  each step reads..."). Weights stay BF16 because quantising them raised WER.
Recomputed projection for us, 64 x 5-min, exact bf16, no KV quant:
- 30-s chunks: decode KV traffic ~2.9 TB -> ~1.5 s; prefill 250k tokens -> 4.2-6.8 s -> PREFILL BOUND
  -> RTF ~2,900 (today's prefill efficiency) to ~4,500 (200 TFLOP/s).
- 60-s chunks: decode ~3 s -> still prefill bound -> same ~4,500.
- 120-s chunks: decode ~6 s -> RTF ~3,200.
- whole file: decode ~15 s -> RTF ~1,300.
So chunking + batched prefill beats Baseten at ~1.5-1.7x WITHOUT quantization, and 60-s chunks
should also beat their accuracy. Exactness gate becomes "exact vs the chunked reference pipeline"
(HF run per chunk), which is fully replicable.
