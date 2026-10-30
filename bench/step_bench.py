#!/usr/bin/env python3
"""Measure prefill and decode step cost for one batch size (one process per batch:
CUDA graph pools are not reliably released by del, so sharing a process OOMs)."""
import argparse
import json
import os
import sys
import time

import soundfile as sf
import torch
from transformers import AutoProcessor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.model import AsrEngine  # noqa: E402
from engine.runner import BatchRunner  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--clip", default=os.path.join(ROOT, "eval/load/load_300s.wav"))
    ap.add_argument("--max-new", type=int, default=1200)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--graph", action="store_true")
    args = ap.parse_args()

    wav, _ = sf.read(args.clip, dtype="float32")
    proc = AutoProcessor.from_pretrained(os.path.join(ROOT, "weights_hf"))
    inp = proc.apply_transcription_request(audio=[wav], language="English")
    ids = inp["input_ids"][0].to("cuda")
    S = ids.shape[0]
    eng = AsrEngine()
    B = args.batch
    cap = S + args.max_new
    r = BatchRunner(eng, B, cap, use_graph=args.graph)
    w = torch.from_numpy(wav)
    audio, _ = eng.embeddings([w] * B)

    with torch.inference_mode():
        t = time.perf_counter()
        off = 0
        for b in range(B):
            emb = eng.llm.embed_tokens(ids)
            m = ids == 151676
            n = int(m.sum())
            emb[m] = audio[off:off + n]
            off += n
            eng.llm(emb.unsqueeze(0), r.cache.view(b, b + 1))
        torch.cuda.synchronize()
        t_pre = time.perf_counter() - t

        pos = torch.full((B,), S, dtype=torch.long, device="cuda")
        nxt = torch.zeros(B, 1, dtype=torch.long, device="cuda")
        t = S + 1
        for _ in range(3):
            r._step(nxt, pos, t)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.steps):
            r._step(nxt, pos, t)
            pos = pos + 1
            t += 1
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / args.steps

    out = {"batch": B, "graph": args.graph, "prompt_tokens": S, "clip_s": len(wav) / 16000,
           "prefill_s": round(t_pre, 3), "prefill_per_req_s": round(t_pre / B, 4),
           "decode_ms_per_step": round(dt * 1000, 2), "kv_gb": round(r.cache.nbytes / 1e9, 2),
           "projected_decode_s": round(dt * args.max_new, 2)}
    out["projected_total_s"] = round(out["prefill_s"] + out["projected_decode_s"], 2)
    out["projected_rtf"] = round(out["clip_s"] * B / out["projected_total_s"], 1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
