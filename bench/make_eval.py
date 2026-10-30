#!/usr/bin/env python3
"""Build the fixed evaluation set.

Two things live here:
  * accuracy clips  - LibriSpeech test-clean/other + FLEURS subsets, with references
  * load clips      - 10 s, 30 s, 1 m, 5 m, 30 m, 1 h WAVs for throughput runs

Everything is written once and then treated as immutable, so every benchmark
run sees exactly the same bytes.  Manifests are JSON with {path, seconds, ref, lang}.
"""
import argparse
import json
import os
import random

import numpy as np
import soundfile as sf

SR = 16000
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval")


def _load_audio(example):
    """datasets gives {'array': float32, 'sampling_rate': int} (decode=True)."""
    a = example["audio"]
    arr = np.asarray(a["array"], dtype=np.float32)
    sr = int(a["sampling_rate"])
    if sr != SR:
        import librosa
        arr = librosa.resample(arr, orig_sr=sr, target_sr=SR)
    return arr


def build_accuracy(outdir, per_lang=40, langs=("en", "zh", "hi", "es", "de"), seed=0):
    from datasets import load_dataset
    rng = random.Random(seed)
    manifest = []
    os.makedirs(outdir, exist_ok=True)

    # LibriSpeech: same split Baseten quotes WER on.
    for split in ("test.clean", "test.other"):
        ds = load_dataset("librispeech_asr", split, split="test", streaming=True)
        n = 0
        for ex in ds:
            arr = _load_audio(ex)
            if len(arr) < SR * 1.0 or len(arr) > SR * 20:
                continue
            name = f"ls_{split}_{n:03d}.wav"
            sf.write(os.path.join(outdir, name), arr, SR)
            manifest.append({"path": name, "seconds": len(arr) / SR, "ref": ex["text"].strip(),
                             "lang": "en", "set": f"librispeech_{split}"})
            n += 1
            if n >= per_lang:
                break

    # FLEURS: multilingual, one config per language.
    for lang in langs:
        try:
            ds = load_dataset("google/fleurs", lang, split="test", streaming=True)
        except Exception as e:  # noqa: BLE001
            print(f"skip fleurs {lang}: {e}")
            continue
        picked, n = [], 0
        for ex in ds:
            if len(picked) < per_lang * 3:
                picked.append(ex)
            else:
                break
        rng.shuffle(picked)
        for ex in picked[:per_lang]:
            arr = _load_audio(ex)
            if len(arr) < SR * 0.5:
                continue
            name = f"fleurs_{lang}_{n:03d}.wav"
            sf.write(os.path.join(outdir, name), arr, SR)
            manifest.append({"path": name, "seconds": len(arr) / SR,
                             "ref": ex["transcription"].strip(), "lang": lang,
                             "set": f"fleurs_{lang}"})
            n += 1

    with open(os.path.join(outdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"{len(manifest)} accuracy clips -> {outdir}")


def build_load(outdir, lengths=(10, 30, 60, 300, 1800, 3600), seed=1):
    """Load-test audio: real speech concatenated from the accuracy set (never silence,
    so the model cannot shortcut decode), one file per duration."""
    os.makedirs(outdir, exist_ok=True)
    src = sorted(f for f in os.listdir(os.path.join(os.path.dirname(outdir), "eval"))
                 if f.endswith(".wav"))
    rng = random.Random(seed)
    pool = []
    for f in src:
        arr, _ = sf.read(os.path.join(os.path.dirname(outdir), "eval", f), dtype="float32")
        pool.append(arr)
    if not pool:
        raise SystemExit("no source clips; run --accuracy first")
    rng.shuffle(pool)

    manifest = []
    for secs in lengths:
        need = int(secs * SR)
        parts, have = [], 0
        i = 0
        while have < need:
            chunk = pool[i % len(pool)]
            parts.append(chunk)
            have += len(chunk)
            i += 1
        full = np.concatenate(parts)[:need]
        name = f"load_{secs}s.wav"
        sf.write(os.path.join(outdir, name), full, SR)
        manifest.append({"path": name, "seconds": secs})
        print(f"{name}")
    with open(os.path.join(outdir, "load_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--accuracy", action="store_true")
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    if args.accuracy:
        build_accuracy(os.path.join(args.out, "accuracy"))
    if args.load:
        build_load(os.path.join(args.out, "load"))
