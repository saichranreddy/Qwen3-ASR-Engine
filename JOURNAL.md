# Journal

## 2026-10-30 (IST)

- Downloaded Qwen3-ASR-1.7B (native + -hf layouts) and read the reference modelling code.
- Built `.venv`: torch 2.8.0+cu128, transformers 5.22.1, torchvision 0.23.0, torchaudio 2.8.0.
  (vLLM aborted on purpose: 0.32 pins torch==2.13 and transformers<5.20 and would have
  downgraded the reference venv.)
- Smoke test on LibriSpeech test-clean: transcript exact. 3.5 s clip -> 400 mel frames,
  46 audio tokens, 11 output tokens.
- Measured the HF reference on the A100-80GB:
    * batch 8 short clips: 28x RTF (batch padding to the longest clip dominates)
    * 5-min clip, batch 1: 37.3 s -> 8.0x RTF, 3,900 audio tokens, 1,031 output tokens
  Almost all of that is decode: ~36 ms/token through eager HF. A graphed engine should be
  ~2 ms/token, so the single-request floor is ~2 s, not 37 s.
- Wrote docs/01-architecture.md (end-to-end walkthrough with a worked 10 s example).
- Corrected one doc claim after measuring: the HF *processor* pads to the longest clip in the
  batch, not to 30 s. Only a bare feature-extractor call pads to 30 s.

### Engine v0 built, exact parity reached
- `engine/`: own PyTorch implementation (mel, conv frontend, 24-layer windowed encoder,
  projector, 28-layer Qwen3-1.7B with GQA/KV cache, batched greedy decode).
- Bugs found by stage isolation, in order: mel peak was per-mel-bin instead of one scalar;
  chunk reshape reinterpreted memory instead of permuting; rope table for `(B,D)` was
  treated as shared `(L,D)`; **every layer wrote into one shared KV buffer**; cache
  allocated with `empty` leaked NaN into masked softmax; rope table growth test was
  wrong so prefill built a table of length S and decode indexed S.
- Parity: transcripts identical to HF on LibriSpeech test clips.

### Measured (A100-80GB, 5-min clip, prompt 3,918 tokens, ~1,031 output tokens)
- prefill: 103 ms/request -> 38k tok/s (13 TFLOP at ~126 TFLOP/s)
- decode GPU time/step: B=1 9.9 ms, B=8 12.8, B=32 21.7, B=64 30.1
- KV read per decode step at B=64: 28.8 GB (28 layers x 2 x 8 heads x 128 x 2 B x 3,920)
- CPU dispatch dominates eager (38 ms/step at every batch); torch.compile 37.8 -> 17.8 ms

### The wall
Decode is bandwidth-bound on KV. At B=64 the floor is 28.8 GB / ~2 TB/s = ~14.4 ms/step,
i.e. ~15 s to emit 1,031 tokens -> ceiling ~1,290x RTF on Baseten's 5-min/64 protocol,
before any prefill overlap. Baseten's 2,645x cannot be reached with exact bf16 full attention;
their own post says KV-cache quantization "halves the bytes each step reads" - that is exactly
this bottleneck. A100-80 has MORE bandwidth (2.0 TB/s) than RTX PRO 6000 (1.79 TB/s), so
hardware is not the explanation.

### CORRECTION 2026-10-30 (later)
- Earlier I reported 2,232x at 64 concurrent (8.6 s). That does NOT reproduce: two repeats of the
  identical command give 14.35 s / 1,338x (bf16) and 15.24 s / 1,260x (int8 KV). Retract 2,232x.
- Phase costs at 64 concurrent, measured with syncs: encoder 2.78 s + prefill 5.90 s + decode 5.4 s
  = 14.1 s, which matches the 14.35 s bench exactly. The 8.6 s figure was never consistent with
  these phases and should not have been quoted.
- fp8 (int8 storage, fused Triton kernel) is NOT yet a win: 15.24 s vs 14.35 s. GPU step at B=640
  is 45.7 ms vs 48.7 ms bf16 - attention drops 26.7 -> ~19 ms but quantise-on-write adds ~6 ms of
  elementwise work. Needs a fused quantise+scatter kernel before it pays.
- Bugs fixed on the way: decode-loop variable shadowing (`for b, t in enumerate` clobbered the
  sequence-length counter `t` -> Triton got T=27832 -> illegal memory access); fp8 prefill was
  reading the cache back through a bf16 dequant when it already had K/V in registers.
