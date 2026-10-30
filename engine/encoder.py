"""Stage 2-4: conv frontend, windowed audio encoder, projector.

Data path for one clip of T mel frames (T is a multiple of 100):
  * split into T/100 chunks of 100 frames (1 second each)
  * per chunk: 3x [conv3x3, stride 2, pad 1] + GELU   (128x100 -> 480x16x13)
               linear 7680 -> 1024, plus a fixed 13-slot sinusoid position table
  * drop the frames that fall past the end of the last partial chunk
  * pack the surviving frames and run 24 non-causal transformer layers where attention
    is confined to 8-second windows (104 frames) - windows never see each other
  * LayerNorm, then the projector: 1024 -> 1024 (GELU) -> 2048
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mel import CHUNK_FRAMES

N_WINDOW = 50            # half a chunk, in mel frames
N_WINDOW_INFER = 800     # attention window, in mel frames (8 s)
N_LAYERS = 24
D_MODEL = 1024
N_HEADS = 16
HEAD_DIM = D_MODEL // N_HEADS
FFN = 4096


def post_cnn_length(lengths: torch.Tensor) -> torch.Tensor:
    """Length after three (k3, s2, p1) convolutions."""
    for _ in range(3):
        lengths = torch.where(lengths > 0, (lengths - 1) // 2 + 1, torch.zeros_like(lengths))
    return lengths


def after_cnn_len(feature_lens: torch.Tensor) -> torch.Tensor:
    """Total encoder frames for a clip with `feature_lens` valid mel frames.
    Full 100-frame chunks give 13 frames each; the tail is convolved separately."""
    chunk = N_WINDOW * 2
    rem = feature_lens % chunk
    feat = (rem - 1) // 2 + 1
    per = (feat - 1) // 2 + 1
    return (per - 1) // 2 + 1 + (feature_lens // chunk) * 13


def sinusoid_table(length=13, channels=D_MODEL, max_timescale=10000):
    log_inc = math.log(max_timescale) / (channels // 2 - 1)
    inv = torch.exp(-log_inc * torch.arange(channels // 2).float())
    t = torch.arange(length)[:, None] * inv[None, :]
    return torch.cat([torch.sin(t), torch.cos(t)], dim=1)


class AudioAttention(nn.Module):
    def __init__(self, d=D_MODEL, heads=N_HEADS):
        super().__init__()
        self.heads, self.d = heads, d
        self.q_proj = nn.Linear(d, d, bias=True)
        self.k_proj = nn.Linear(d, d, bias=True)
        self.v_proj = nn.Linear(d, d, bias=True)
        self.out_proj = nn.Linear(d, d, bias=True)

    def forward(self, x, pad_mask):
        """x: (W, L, d) padded windows.  pad_mask: (W, L) True = real token."""
        W, L, _ = x.shape
        q = self.q_proj(x).view(W, L, self.heads, HEAD_DIM).transpose(1, 2)
        k = self.k_proj(x).view(W, L, self.heads, HEAD_DIM).transpose(1, 2)
        v = self.v_proj(x).view(W, L, self.heads, HEAD_DIM).transpose(1, 2)
        mask = pad_mask[:, None, None, :]                     # (W, 1, 1, L)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False,
                                           scale=HEAD_DIM ** -0.5)
        y = y.transpose(1, 2).reshape(W, L, self.d)
        return self.out_proj(y)


class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = AudioAttention()
        self.self_attn_layer_norm = nn.LayerNorm(D_MODEL)
        self.fc1 = nn.Linear(D_MODEL, FFN)
        self.fc2 = nn.Linear(FFN, D_MODEL)
        self.final_layer_norm = nn.LayerNorm(D_MODEL)

    def forward(self, x, pad_mask):
        x = x + self.self_attn(self.self_attn_layer_norm(x), pad_mask)
        h = self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))
        return x + h


class AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv2d1 = nn.Conv2d(1, 480, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(480, 480, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(480, 480, 3, 2, padding=1)
        self.conv_out = nn.Linear(480 * 16, D_MODEL, bias=False)
        self.layers = nn.ModuleList(EncoderLayer() for _ in range(N_LAYERS))
        self.ln_post = nn.LayerNorm(D_MODEL)
        self.register_buffer("pos", sinusoid_table(), persistent=False)

    def forward(self, feats, lengths):
        """feats: (B, 128, T) padded to a multiple of 100.  lengths: (B,) valid frames.
        Returns (packed_frames (total, d), window_ranges) for the LLM splice step."""
        B, _, T = feats.shape
        n_chunks = T // CHUNK_FRAMES
        dev = feats.device

        # per-chunk valid length (0..100)
        idx = torch.arange(n_chunks, device=dev)[None, :] * CHUNK_FRAMES
        chunk_lens = (lengths[:, None] - idx).clamp(0, CHUNK_FRAMES)          # (B, C)

        # (B, 128, T) -> (B, n_chunks, 128, 100): split TIME, keep mel bins as rows.
        # view() alone would reinterpret memory and silently scramble bins/time.
        chunked = feats.view(B, 128, n_chunks, CHUNK_FRAMES).permute(0, 2, 1, 3)
        chunked = chunked.reshape(B * n_chunks, 1, 128, CHUNK_FRAMES)
        x = F.gelu(self.conv2d1(chunked))
        x = F.gelu(self.conv2d2(x))
        x = F.gelu(self.conv2d3(x))                                          # (BC,480,16,13)
        x = x.permute(0, 3, 1, 2).reshape(B * n_chunks, 13, 480 * 16)
        x = self.conv_out(x) + self.pos[:13].to(x.dtype)

        # keep only frames the conv actually produced for valid audio
        clen = post_cnn_length(chunk_lens)                                   # (B, C)
        valid = torch.arange(13, device=dev)[None, None, :] < clen[..., None]  # (B,C,13)
        x = x.view(B, n_chunks, 13, D_MODEL)[valid]                          # (total, d)

        # window size: 104 frames when chunks are full (13 * 800/100)
        max_after = post_cnn_length(chunk_lens).max()
        window = int(max_after.item()) * (N_WINDOW_INFER // (N_WINDOW * 2))
        window = max(window, 1)

        # window boundaries over the packed sequence, per clip
        bounds, off = [], 0
        for b in range(B):
            n = int(after_cnn_len(lengths[b:b + 1]).item())
            full, rem = divmod(n, window)
            for _ in range(full):
                bounds.append((off, off + window)); off += window
            if rem:
                bounds.append((off, off + rem)); off += rem

        # pack windows into a padded (n_win, window, d) tensor with a validity mask
        n_win = len(bounds)
        packed = x.new_zeros(n_win, window, D_MODEL)
        mask = torch.zeros(n_win, window, dtype=torch.bool, device=dev)
        for i, (a, b) in enumerate(bounds):
            packed[i, : b - a] = x[a:b]
            mask[i, : b - a] = True

        for layer in self.layers:
            packed = layer(packed, mask)

        packed = self.ln_post(packed)
        out = x.new_empty(x.shape)
        for i, (a, b) in enumerate(bounds):
            out[a:b] = packed[i, : b - a]
        return out


class Projector(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_1 = nn.Linear(D_MODEL, D_MODEL)
        self.linear_2 = nn.Linear(D_MODEL, 2048)

    def forward(self, x):
        return self.linear_2(F.gelu(self.linear_1(x)))
