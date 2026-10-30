#!/usr/bin/env python3
"""Run one file through the chunked protocol and report throughput.

Protocol (matches Baseten / vLLM): split into `--chunk` second pieces, each piece is
its own sequence, texts joined.  `--copies` repeats the file to emulate concurrency.
"""
import argparse
import json
import os
import sys
import time

import soundfile as sf
import torch
from transformers import AutoProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.chunking import join_texts, split_chunks  # noqa: E402
from engine.model import AsrEngine  # noqa: E402
from engine.runner import BatchRunner  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default=os.path.join(ROOT, "eval/load/load_300s.wav"))
    ap.add_argument("--chunk", type=float, default=30.0)
    ap.add_argument("--copies", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--fp8", action="store_true")
    args = ap.parse_args()

    wav, _ = sf.read(args.clip, dtype="float32")
    chunks = split_chunks(wav, args.chunk)
    proc = AutoProcessor.from_pretrained(os.path.join(ROOT, "weights_hf"))
    ids = proc.apply_transcription_request(audio=[chunks[0]], language="English")["input_ids"][0]
    S = ids.shape[0]

    eng = AsrEngine(fp8=args.fp8)
    seqs = [torch.from_numpy(c) for c in chunks] * args.copies
    prompts = [ids] * len(seqs)
    r = BatchRunner(eng, len(seqs), S + args.max_new, use_graph=not args.no_graph)

    t = time.perf_counter()
    out = r.run(seqs, prompts, max_new=args.max_new)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t

    per_file = [[] for _ in range(args.copies)]
    for i, toks in enumerate(out):
        f = i // len(chunks)
        per_file[f].append(proc.tokenizer.decode(torch.tensor(toks), skip_special_tokens=True))
    audio_s = len(wav) / 16000 * args.copies
    print(json.dumps({
        "chunk_s": args.chunk, "copies": args.copies, "sequences": len(seqs),
        "prompt_tokens": S, "wall_s": round(dt, 3),
        "rtf": round(audio_s / dt, 1), "kv_gb": round(r.cache.nbytes / 1e9, 1),
        "sample": join_texts(per_file[0])[:160],
    }))


if __name__ == "__main__":
    main()
