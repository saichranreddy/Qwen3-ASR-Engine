#!/usr/bin/env python3
"""Stage-by-stage parity between our engine and the HuggingFace reference.

Checks, in order:
  1. mel features
  2. audio encoder + projector output (the embeddings spliced into the LLM)
  3. next-token logits at the end of the prompt
  4. the full greedy transcript

A failure at the earliest stage localises the bug; nothing is optimised until 4 passes.
"""
import io
import os
import sys

import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.llm import KVCache  # noqa: E402
from engine.model import AsrEngine  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "weights_hf")


def clips(n=3):
    ds = load_dataset("openslr/librispeech_asr", "clean", split="test", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    out = []
    for ex in ds:
        w, sr = sf.read(io.BytesIO(ex["audio"]["bytes"]), dtype="float32")
        if sr == 16000 and 2.0 < len(w) / 16000 < 12.0:
            out.append((w, ex["text"]))
        if len(out) >= n:
            return out
    return out


def main():
    torch.manual_seed(0)
    proc = AutoProcessor.from_pretrained(MODEL)
    ref = Qwen3ASRForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    eng = AsrEngine()

    for i, (wav, text) in enumerate(clips()):
        print(f"\n=== clip {i}: {len(wav)/16000:.2f}s  ref={text[:50]!r}")
        inp = proc.apply_transcription_request(audio=[wav], language="English")
        ids = inp["input_ids"].to("cuda")

        # 1. mel, compared in fp32 (bf16 rounding would swamp the difference)
        rf32 = inp["input_features"].to("cuda").float()
        of32, lengths = eng.mel([torch.from_numpy(wav).to("cuda")])
        rf = rf32.to(torch.bfloat16)
        print(f"mel       ref {tuple(rf32.shape)} ours {tuple(of32.shape)}  "
              f"max|d| {float((rf32 - of32).abs().max()):.2e}")

        # 2. audio embeddings
        with torch.inference_mode():
            ra = ref.model.get_audio_features(
                rf, inp["input_features_mask"].to("cuda"), return_dict=True).pooler_output
            oa, _ = eng.embeddings([torch.from_numpy(wav)])
        d = (ra.float() - oa.float()).abs()
        rel = d.max() / ra.float().abs().max()
        print(f"audio_emb ref {tuple(ra.shape)} ours {tuple(oa.shape)}  "
              f"max|d| {float(d.max()):.3e}  rel {float(rel):.3e}")

        # 3. logits on the last prompt token
        with torch.inference_mode():
            e = ref.model.get_input_embeddings()(ids)
            m = ids == 151676
            e[m] = ra.to(e.dtype)
            rl = ref.model.language_model(inputs_embeds=e).last_hidden_state[:, -1]
            rl = ref.lm_head(rl)
        with torch.inference_mode():
            oe = eng.llm.embed_tokens(ids)
            oe[m] = oa.to(oe.dtype)
            ol = eng.llm(oe, KVCache(1, ids.shape[1] + 8))
        print(f"logits    ref_argmax {int(rl.argmax(-1))} ours {int(ol[0, -1].argmax())}  "
              f"max|d| {float((rl.float()-ol[0,-1].float()).abs().max()):.3e}")

        # 4. transcript
        with torch.inference_mode():
            ra_out = ref.generate(**inp.to("cuda", torch.bfloat16), max_new_tokens=256, do_sample=False)
        rtext = proc.batch_decode(ra_out[:, ids.shape[1]:], skip_special_tokens=False)[0]
        rtext = rtext.split("<asr_text>", 1)[-1].split("<|im_end|>")[0].strip()

        with torch.inference_mode():
            o_out = eng.transcribe(ids, [torch.from_numpy(wav)], max_new_tokens=256)
        otext = proc.tokenizer.decode(o_out[0], skip_special_tokens=False)
        otext = otext.split("<asr_text>", 1)[-1].split("<|im_end|>")[0].strip()
        print(f"text      ref={rtext!r}")
        print(f"          our={otext!r}   {'MATCH' if rtext == otext else 'DIFF'}")


if __name__ == "__main__":
    main()
