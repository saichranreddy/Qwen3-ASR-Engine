#!/usr/bin/env python3
"""Reference path: HuggingFace transformers, greedy.  This is the parity oracle
and the first baseline.  No batching tricks, no cache surgery - just the library.
"""
import argparse
import json
import os
import time

import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "weights_hf")


def load(model_dir=MODEL, dtype=torch.bfloat16):
    proc = AutoProcessor.from_pretrained(model_dir)
    model = Qwen3ASRForConditionalGeneration.from_pretrained(
        model_dir, dtype=dtype, device_map="cuda", attn_implementation="sdpa"
    ).eval()
    return proc, model


@torch.inference_mode()
def transcribe(proc, model, wavs, language="English", max_new_tokens=2048):
    """wavs: list of float32 arrays at 16 kHz.  Returns list of transcripts."""
    inputs = proc.apply_transcription_request(audio=wavs, language=language)
    inputs = inputs.to(model.device, model.dtype)
    t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    dt = time.perf_counter() - t0
    gen = out[:, inputs["input_ids"].shape[1]:]
    texts = proc.batch_decode(gen, skip_special_tokens=False)
    clean = []
    for t in texts:
        if "<|im_end|>" in t:
            t = t.split("<|im_end|>")[0]
        if "<asr_text>" in t:
            t = t.split("<asr_text>", 1)[1]
        clean.append(t.strip())
    return clean, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(ROOT, "eval/accuracy/manifest.json"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--language", default="English")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/ref_hf.json"))
    args = ap.parse_args()

    proc, model = load()
    man = json.load(open(args.manifest))
    if args.limit:
        man = man[: args.limit]
    base = os.path.dirname(args.manifest)

    rows, t_all = [], 0.0
    for i, m in enumerate(man):
        wav, sr = sf.read(os.path.join(base, m["path"]), dtype="float32")
        assert sr == 16000
        out, dt = transcribe(proc, model, [wav], language=args.language)
        t_all += dt
        rows.append({**m, "hyp": out[0], "gen_s": dt})
        if i % 10 == 0:
            print(f"[{i+1}/{len(man)}] {dt:.2f}s  {out[0][:70]!r}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(rows, open(args.out, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {args.out}  total {t_all:.1f}s  audio {sum(r['seconds'] for r in rows):.1f}s")


if __name__ == "__main__":
    main()
