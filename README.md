# Qwen3-ASR-1.7B inference engine

A from-scratch PyTorch inference engine for [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B),
with a benchmark harness that reproduces the protocol used in
[Baseten's Qwen3-ASR post](https://www.baseten.co/blog/fastest-lowest-cost-qwen3-asr-batch-transcription/).

No HuggingFace in the inference path. The reference implementation is used only as a
correctness oracle.

## What it is

The model is a Whisper-style encoder bolted onto a Qwen3-1.7B language model:

```
16 kHz PCM
  -> log-mel, 128 bins, 10 ms hop                        (engine/mel.py)
  -> conv frontend, 13 tokens per second of audio        (engine/encoder.py)
  -> 24-layer encoder, attention windowed to 8 s         (engine/encoder.py)
  -> projector 1024 -> 2048                              (engine/encoder.py)
  -> Qwen3-1.7B, 28 layers, GQA, greedy decode           (engine/llm.py)
  -> transcript
```

A 5-minute file becomes ~3,900 audio tokens; split into 30-second windows it becomes
10 sequences of ~390 tokens each.

## Correctness

`bench/parity.py` checks four stages against the HuggingFace reference in order — mel,
audio embeddings, next-token logits, and the full greedy transcript. A failure at the
earliest stage localises the bug.

Transcripts are **character-identical** to the reference on LibriSpeech test clips.
That is the bar: no optimisation enters the headline engine unless it preserves them.

## Performance

Measured on one A100-80GB, 30-second windows, 64 concurrent 5-minute files
(19,200 audio-seconds, 640 model sequences):

| | value |
|---|---|
| throughput | ~1,400x real-time |
| wall time | 13.9 s |
| single 5-minute file | 4.68 s |
| decode step, 640 sequences | 49 ms |

For reference, the Baseten post reports 2,645x (7.3 s) for the same workload on an
RTX PRO 6000. The remaining gap is identified and documented in `PLAN.md` — decode
launch overhead, encoder running at 56 TFLOP/s, and no continuous batching.

## Layout

| path | what |
|---|---|
| `engine/` | the engine: mel, encoder, LLM, batching, chunking |
| `engine/fp8_attn.py` | fused Triton decode-attention (int8 KV, dequant in registers) |
| `bench/parity.py` | stage-by-stage check against the reference |
| `bench/chunked_bench.py` | the Baseten protocol: 30 s windows, N concurrent files |
| `bench/step_bench.py` | per-phase timing (encoder / prefill / decode) |
| `bench/score.py` | WER with a Unicode-safe normaliser |
| `docs/01-architecture.md` | end-to-end walkthrough with a worked example |
| `PLAN.md` | decisions, measurements, and the plan of record |
| `JOURNAL.md` | chronological log, including two retracted measurements |

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
# weights (~4 GB), not in the repo
.venv/bin/python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('Qwen/Qwen3-ASR-1.7B-hf', local_dir='weights_hf')"
```

Requires a CUDA GPU. Written and measured against torch 2.8 / transformers 5.22 / triton 3.4.

## Run

```bash
# correctness gate
.venv/bin/python bench/parity.py

# throughput at 64 concurrent 5-minute files
.venv/bin/python bench/chunked_bench.py --clip eval/load/load_300s.wav --chunk 30 --copies 64

# per-phase timing
.venv/bin/python bench/step_bench.py --batch 64
```

## Notes on the comparison

The published Baseten numbers come from a pipeline that cuts audio into 30-second
windows and transcribes each independently, then concatenates the text. That is a
significant accuracy trade — window boundaries cut mid-sentence and lose context — and
the post does not measure WER on that pipeline (the 5.40% figure cited is from the
HuggingFace Open ASR Leaderboard, which uses short clips).

This repo reproduces the same windowing so the throughput comparison is like-for-like,
and exposes the window length as a knob because accuracy and speed trade directly
against it.
