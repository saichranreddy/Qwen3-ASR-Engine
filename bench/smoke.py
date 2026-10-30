#!/usr/bin/env python3
"""Load the reference model and transcribe a real clip. Prints stage shapes so the
architecture doc can be checked against reality."""
import os
import sys
import time

import numpy as np
import torch
import io

import soundfile as sf
from datasets import Audio, load_dataset
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "weights_hf")


def main():
    dev = "cuda"
    t0 = time.perf_counter()
    proc = AutoProcessor.from_pretrained(MODEL)
    model = Qwen3ASRForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map=dev
    ).eval()
    print(f"load {time.perf_counter()-t0:.1f}s  params {sum(p.numel() for p in model.parameters())/1e9:.2f}B")

    ds = load_dataset("openslr/librispeech_asr", "clean", split="test", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    for ex in ds:
        wav, sr = sf.read(io.BytesIO(ex["audio"]["bytes"]), dtype="float32")
        if sr != 16000:
            continue
        if 2.0 < len(wav) / 16000 < 12.0:
            break
    print(f"clip {len(wav)/16000:.2f}s  ref={ex['text'][:60]!r}")

    inputs = proc.apply_transcription_request(audio=[wav], language="English")
    feats = inputs["input_features"]
    mask = inputs["input_features_mask"]
    print(f"mel {tuple(feats.shape)}  valid_frames {int(mask.sum())}")
    n_audio_tok = int(inputs["input_ids"].eq(proc.tokenizer.convert_tokens_to_ids("<|audio_pad|>")).sum())

    t = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs.to(dev, torch.bfloat16), max_new_tokens=512, do_sample=False)
    dt = time.perf_counter() - t
    gen = out[:, inputs["input_ids"].shape[1]:]
    text = proc.batch_decode(gen, skip_special_tokens=False)[0]
    print(f"audio_tokens {n_audio_tok}  gen {dt:.3f}s  out_tokens {gen.shape[1]}")
    print("RAW:", text[:300])
    body = text.split("<asr_text>", 1)[-1].split("<|im_end|>")[0].strip()
    print("HYP:", body)
    print("REF:", ex["text"])


if __name__ == "__main__":
    main()
