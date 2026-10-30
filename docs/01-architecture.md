# Qwen3-ASR-1.7B, end to end

Everything below is read off the weights we downloaded and the reference modelling code
(`research/modeling_qwen3_asr.py`, `research/feature_extraction_qwen3_asr.py`), not from memory.

## The five stages

```
 16 kHz PCM
   │
   │  (1) log-mel frontend        128 bins, 10 ms hop, 25 ms window, slaney norm
   ▼
 128 × T  mel frames             T = 1 + floor(samples/160), padded up to a multiple of 100
   │
   │  (2) conv frontend           split into 1-second blocks (100 frames); each block
   │                              3 × [k3,s2,p1] conv + GELU  →  (480 ch × 16 freq × 13 time)
   │                              linear 7,680 → 1,024      →  13 frames per second of audio
   │                              + fixed sinusoidal position table of length 13 (same for every block)
   ▼
 1,024-d encoder tokens          13 per 1-second chunk (12.5/s on the paper's 80 ms timestamp
   │                              grid; the extra token is conv padding)
   ▼
   │
   │  (3) audio encoder          24 transformer layers, d=1024, 16 heads, ffn 4096, non-causal
   │                              attention is WINDOWED to 8 s (104 tokens); windows are independent
   ▼
 1,024-d contextual audio
   │
   │  (4) projector              Linear 1024→1024, GELU, Linear 1024→2048
   ▼
 2,048-d audio tokens  ──►  spliced into the chat prompt where <|audio_pad|> was
   │
   │  (5) Qwen3-1.7B backbone   28 layers, hidden 2048, 16 q / 8 kv heads, head_dim 128,
   │                              ffn 6144, RoPE, tied embeddings, vocab 151,936
   ▼
 transcript tokens (greedy), stop at <|im_end|>
```

## Worked example: a 10-second clip

| stage | shape | notes |
|---|---|---|
| PCM | 160,000 samples | 10 s × 16 kHz |
| mel | 1,001 frames → padded to **1,100** | pad to a multiple of 100 (1 s). The HF reference instead pads the *audio* to 30 s first → 3,000 frames |
| conv frontend | 11 blocks × 13 = **143 tokens** | each block independent, same 13-slot position table |
| encoder attention | 143 tokens → windows of 104 | two windows: 104 + 39, no attention between them |
| LLM prompt | ~163 tokens (143 audio + system/user/assistant tags) | |
| generation | ~30 tokens for ~25 words | greedy |

So a 10 s clip produces **143 audio tokens**, a 5-minute clip **3,900**, and an hour **46,800**.
That ~13-tokens-per-second rate is why long audio is expensive: the LLM sees the whole audio as
a dense token stream. The paper quotes 12.5 tokens/s (80 ms per token); the code yields 13 per
1-second chunk because the padded conv emits one extra frame.

The official max input is **1,200 s (20 min)** per inference, which is why long files are chunked
on a low-energy boundary.

## Where the time goes (why an engine can win)

1. **Batch padding, not length padding.** The HF *processor* passes `padding=True`, so a batch
   is padded to its longest clip (rounded up to 100 mel frames) — a single 3.5 s clip really is
   400 mel frames, 46 audio tokens (measured). But the *feature extractor* called directly with
   its defaults pads to `max_length=30 s` = 3,000 frames. Any serving path that calls it that
   way burns 3× the encoder work on short clips; we need to measure which one vLLM does. Baseten
   reports their smallest gain at 10 s clips (4×), which is the signature of exactly this.
2. **Encoder windows are independent.** 24 layers over 8 s windows means encoder work is a pure
   batch of small matrices — it parallelises across all windows of all requests.
3. **LLM prefill dominates.** 13 tokens per audio second through 1.7 B parameters: for 64
   concurrent 5-minute clips that is ~250 k prefill tokens per wave.
4. **Decode is bandwidth-bound.** 3.4 GB of weights read per token step; with a batch of 64 that
   is 64 tokens per ~1.7 ms on an A100. Decode and prefill want different resources — overlapping
   them is free throughput.
5. **Attention is quadratic in prefill.** An hour treated as one sequence costs 9× the attention
   FLOPs of three 20-minute chunks. The official Qwen implementation chunks long audio at
   **1,200 s** on a low-energy boundary (MAX_ASR_INPUT_SECONDS = 1200), so chunking is also the
   quality-correct behaviour.
6. **KV cache is the memory budget.** 114 KB per audio token (28 layers × 8 kv heads × 128 dim ×
   K and V × bf16). 64 concurrent 5-minute requests ≈ 28 GB; 64 concurrent hours ≈ 342 GB, so
   long audio must be processed in bounded waves.

## The prompt

```
<|im_start|>system
<|im_end|>
<|im_start|>user
<|audio_start|><|audio_pad|>×N<|audio_end|><|im_end|>
<|im_start|>assistant
language English<asr_text>
```
`language <NAME><asr_text>` is a prefill: when a language is forced, the model only has to
generate the transcript. With no language the model generates `language X<asr_text>…` itself.

## What "exact" means for us

Greedy decoding, bf16, same weights, same prompt. Our engine must produce the same token
sequence as the reference. Any optimisation that changes numerics (KV quantisation, fp8, etc.)
is **not** part of the headline number.
