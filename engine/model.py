"""Assembly: load the checkpoint into our own modules and run one request.

    wav -> LogMel -> AudioEncoder -> Projector -> splice into token embeddings -> LLM
"""
import os

import torch
from safetensors.torch import load_file

from .encoder import AudioEncoder, Projector
from .llm import KVCache, LLM
from .mel import LogMel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(ROOT, "weights_hf", "model.safetensors")

AUDIO_TOKEN_ID = 151676


class AsrEngine:
    def __init__(self, weights=WEIGHTS, device="cuda", dtype=torch.bfloat16, fp8=False):
        self.device, self.dtype, self.fp8 = device, dtype, fp8
        self.mel = LogMel(device=device, dtype=torch.float32)
        self.encoder = AudioEncoder().to(device, dtype).eval()
        self.projector = Projector().to(device, dtype).eval()
        self.llm = LLM().to(device, dtype).eval()
        self._load(weights)

    @torch.inference_mode()
    def _load(self, path):
        sd = load_file(path)
        audio = {k[len("model.audio_tower."):]: v for k, v in sd.items()
                 if k.startswith("model.audio_tower.") and "positional_embedding" not in k}
        proj = {k[len("model.multi_modal_projector."):]: v for k, v in sd.items()
                if k.startswith("model.multi_modal_projector.")}
        lm = {k[len("model.language_model."):]: v for k, v in sd.items()
              if k.startswith("model.language_model.")}
        self.encoder.load_state_dict(audio, strict=True)
        self.projector.load_state_dict(proj, strict=True)
        self.llm.load_state_dict(lm, strict=True)

    @torch.inference_mode()
    def embeddings(self, wavs, group=8):
        """wavs: list of 1-D float32 CPU tensors.  Returns (audio_embeds, lengths).

        The encoder is run in groups of clips: its conv staging buffers scale with
        (clips x chunks), and a full 64 x 5-minute batch would try to hold ~59 GB of
        activations.  Windows never span clips, so grouping is exact."""
        outs, lens = [], []
        for i in range(0, len(wavs), group):
            part = wavs[i:i + group]
            feats, lengths = self.mel([w.to(self.device) for w in part])
            frames = self.encoder(feats.to(self.dtype), lengths)
            outs.append(self.projector(frames))
            lens.append(lengths)
            del feats, frames
            torch.cuda.empty_cache() if i + group < len(wavs) else None
        return torch.cat(outs), torch.cat(lens)

    @torch.inference_mode()
    def transcribe(self, input_ids, wavs, max_new_tokens=2048, eos_ids=(151643, 151645)):
        """input_ids: (1, S) prompt with <|audio_pad|> placeholders, from the HF processor."""
        audio_embeds, _ = self.embeddings(wavs)
        tok = input_ids.to(self.device)
        if tok.dim() == 1:
            tok = tok.unsqueeze(0)
        embeds = self.llm.embed_tokens(tok)
        mask = tok == AUDIO_TOKEN_ID
        assert int(mask.sum()) == audio_embeds.shape[0], (
            f"placeholder count {int(mask.sum())} != audio tokens {audio_embeds.shape[0]}")
        embeds[mask] = audio_embeds.to(embeds.dtype)

        cap = embeds.shape[1] + max_new_tokens
        cache = KVCache(1, cap, self.device, self.dtype, fp8=self.fp8)
        return self.llm.generate_greedy(embeds, cache, max_new_tokens, set(eos_ids))
