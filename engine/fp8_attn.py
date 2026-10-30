"""Fused fp8 decode attention (Triton).

Why this exists: storing the KV cache in fp8 halves the bytes, but if you dequantise
it into a bf16 tensor first, you pay 0.5 (read fp8) + 1 (write bf16) + 1 (read bf16)
bytes per element - 2.5x the bf16 baseline, measured at 11.5 ms/layer vs 0.86 ms.
The dequant has to happen inside the attention kernel, in registers, where the values
are already in flight.

Layout per sequence:
    q  (H=16, D=128) bf16            one query
    k8 (KV=8, T, D) int8             + ks (KV, T) fp32 scales  (per token per head)
    v8 (KV=8, T, D) int8             + vs (KV, T) fp32 scales

One program per (sequence, kv head); the GROUP=H/KV query heads that share a kv head
are handled together, so the kv block is read once rather than once per query head.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _attn_fwd(q_ptr, k_ptr, v_ptr, ks_ptr, vs_ptr, o_ptr,
              T,
              qsh, qhh,                       # q strides: (seq, head, dim)
              ksb, ksh, kst, ksd,             # k strides: (seq, kvhead, token, dim)
              ssb, ssh, sst,                  # scale strides: (seq, kvhead, token)
              osb, osh,                       # out strides
              scale,
              D: tl.constexpr, G: tl.constexpr, GB: tl.constexpr, BT: tl.constexpr):
    seq = tl.program_id(0)
    kvh = tl.program_id(1)

    offs_d = tl.arange(0, D)
    offs_g = tl.arange(0, GB)          # padded to 16: tl.dot needs M >= 16
    g_mask = offs_g < G
    q = tl.load(q_ptr + seq * qsh + (kvh * G + offs_g)[:, None] * qhh + offs_d[None, :],
                mask=g_mask[:, None], other=0.0)
    q = q.to(tl.bfloat16)

    m = tl.full((GB,), -float("inf"), tl.float32)
    l = tl.zeros((GB,), tl.float32)
    acc = tl.zeros((GB, D), tl.float32)

    k_base = k_ptr + seq * ksb + kvh * ksh
    v_base = v_ptr + seq * ksb + kvh * ksh
    ks_base = ks_ptr + seq * ssb + kvh * ssh
    vs_base = vs_ptr + seq * ssb + kvh * ssh

    for start in range(0, T, BT):
        offs_t = start + tl.arange(0, BT)
        mask = offs_t < T

        k = tl.load(k_base + offs_t[:, None] * kst + offs_d[None, :] * ksd,
                    mask=mask[:, None], other=0.0)
        ks = tl.load(ks_base + offs_t * sst, mask=mask, other=0.0)
        k = (k.to(tl.float32) * ks[:, None]).to(tl.bfloat16)

        s = tl.dot(q, tl.trans(k)) * scale                 # (G, BT) fp32
        s = tl.where(mask[None, :], s, -float("inf"))

        m_new = tl.maximum(m, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m - m_new)
        l = l * alpha + tl.sum(p, 1)

        v = tl.load(v_base + offs_t[:, None] * kst + offs_d[None, :] * ksd,
                    mask=mask[:, None], other=0.0)
        vs = tl.load(vs_base + offs_t * sst, mask=mask, other=0.0)
        v = (v.to(tl.float32) * vs[:, None]).to(tl.bfloat16)

        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m = m_new

    acc = acc / l[:, None]
    tl.store(o_ptr + seq * osb + (kvh * G + offs_g)[:, None] * osh + offs_d[None, :],
             acc.to(tl.bfloat16), mask=g_mask[:, None])


def fused_decode_attention(q, k8, v8, ks, vs, t, scale):
    """q (B, H, D) bf16; k8/v8 (B, KV, T, D) fp8; ks/vs (B, KV, T, 1) fp32.
    Returns (B, H, D) bf16."""
    B, H, D = q.shape
    KV = k8.shape[1]
    G = H // KV
    out = torch.empty_like(q)
    grid = (B, KV)
    _attn_fwd[grid](
        q, k8, v8, ks, vs, out,
        t,
        q.stride(0), q.stride(1),
        k8.stride(0), k8.stride(1), k8.stride(2), k8.stride(3),
        ks.stride(0), ks.stride(1), ks.stride(2),
        out.stride(0), out.stride(1),
        scale,
        D=D, G=G, GB=16, BT=64,
        num_warps=4,
    )
    return out


@triton.jit
def _attn_fwd_bf16(q_ptr, k_ptr, v_ptr, o_ptr,
                   T,
                   qsh, qhh,
                   ksb, ksh, kst, ksd,
                   osb, osh,
                   scale,
                   D: tl.constexpr, G: tl.constexpr, GB: tl.constexpr, BT: tl.constexpr):
    """bf16 variant: reads the cache in place, so no dequantised copy is ever
    materialised. That is what keeps a CUDA-graph capture small."""
    seq = tl.program_id(0)
    kvh = tl.program_id(1)

    offs_d = tl.arange(0, D)
    offs_g = tl.arange(0, GB)
    g_mask = offs_g < G
    q = tl.load(q_ptr + seq * qsh + (kvh * G + offs_g)[:, None] * qhh + offs_d[None, :],
                mask=g_mask[:, None], other=0.0)

    m = tl.full((GB,), -float("inf"), tl.float32)
    l = tl.zeros((GB,), tl.float32)
    acc = tl.zeros((GB, D), tl.float32)

    k_base = k_ptr + seq * ksb + kvh * ksh
    v_base = v_ptr + seq * ksb + kvh * ksh

    for start in range(0, T, BT):
        offs_t = start + tl.arange(0, BT)
        mask = offs_t < T
        k = tl.load(k_base + offs_t[:, None] * kst + offs_d[None, :] * ksd,
                    mask=mask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(mask[None, :], s, -float("inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m - m_new)
        l = l * alpha + tl.sum(p, 1)
        v = tl.load(v_base + offs_t[:, None] * kst + offs_d[None, :] * ksd,
                    mask=mask[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m = m_new

    acc = acc / l[:, None]
    tl.store(o_ptr + seq * osb + (kvh * G + offs_g)[:, None] * osh + offs_d[None, :],
             acc.to(tl.bfloat16), mask=g_mask[:, None])


def fused_decode_attention_bf16(q, k, v, t, scale):
    """q (B, H, D) bf16; k/v (B, KV, cap, D) bf16 read in place. Returns (B, H, D)."""
    B, H, D = q.shape
    KV = k.shape[1]
    G = H // KV
    out = torch.empty_like(q)
    _attn_fwd_bf16[(B, KV)](
        q, k, v, out, t,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        out.stride(0), out.stride(1),
        scale,
        D=D, G=G, GB=16, BT=128, num_warps=4,
    )
    return out
