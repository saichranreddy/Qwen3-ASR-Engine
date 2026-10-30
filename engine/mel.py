"""Stage 1: log-mel frontend, on the GPU.

Reference semantics (transformers Qwen3ASRFeatureExtractor):
  * torch.stft, n_fft=400, hop=160, hann window, center=True (reflect pad)
  * drop the last frame:  magnitudes = stft[..., :-1].abs()**2
  * mel = filters.T @ magnitudes        (128 x 201 @ 201 x T)
  * log10(clamp(mel, 1e-10)); floor at (per-utterance max - 8); then (x + 4) / 4
  * mel time axis padded up to a multiple of 100 frames (n_window * 2)

Everything here is per-batch and length-aware: we pad to the longest clip, and carry
the true frame count so later stages can ignore the padding without recomputing.
"""
import torch
import torch.nn.functional as F

SR = 16000
N_FFT = 400
HOP = 160
N_MELS = 128
CHUNK_FRAMES = 100  # n_window * 2 -> 1 second of audio


def mel_filter_bank(device=None, dtype=torch.float32):
    """Slaney-normalised mel filters, identical to the reference."""
    from transformers.audio_utils import mel_filter_bank as _mfb

    m = _mfb(num_frequency_bins=1 + N_FFT // 2, num_mel_filters=N_MELS, min_frequency=0.0,
             max_frequency=8000.0, sampling_rate=SR, norm="slaney", mel_scale="slaney")
    return torch.from_numpy(m).to(device=device, dtype=dtype)


class LogMel(torch.nn.Module):
    def __init__(self, device="cuda", dtype=torch.float32):
        super().__init__()
        self.register_buffer("filters", mel_filter_bank(device, dtype), persistent=False)
        self.register_buffer("window", torch.hann_window(N_FFT, device=device, dtype=dtype),
                             persistent=False)

    def forward(self, wavs, lengths=None):
        """wavs: (B, N) float32 padded, or a list of 1-D tensors.
        Returns feats (B, 128, T_pad) and the true frame count per clip (B,)."""
        if isinstance(wavs, (list, tuple)):
            lengths = torch.tensor([w.numel() for w in wavs], device=self.filters.device)
            wavs = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True)
        B, N = wavs.shape
        wavs = wavs.to(self.filters.dtype)
        # exact fp32: the mel matmul must not run in TF32 (it would move values by ~1e-3)
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False

        stft = torch.stft(wavs, N_FFT, HOP, window=self.window, return_complex=True)
        mag = stft[..., :-1].abs() ** 2                      # (B, 201, T)
        mel = self.filters.T @ mag                           # (B, 128, T)
        log_spec = torch.clamp(mel, min=1e-10).log10()

        # one scalar per utterance: max over mel bins AND time (this is what the
        # reference does - max(dim=2) then max(dim=1)), not a per-bin floor
        peak = log_spec.amax(dim=(1, 2), keepdim=True)
        log_spec = torch.maximum(log_spec, peak - 8.0)
        log_spec = (log_spec + 4.0) / 4.0

        T = log_spec.shape[-1]
        if lengths is None:
            lengths = torch.full((B,), T, device=wavs.device)
        else:
            lengths = (lengths // HOP).clamp(max=T)   # samples -> mel frames
        # pad up to a multiple of 100 frames (1 s) so the conv frontend sees whole chunks
        pad = (-T) % CHUNK_FRAMES
        if pad:
            log_spec = F.pad(log_spec, (0, pad))
        torch.backends.cuda.matmul.allow_tf32 = prev
        return log_spec, lengths
