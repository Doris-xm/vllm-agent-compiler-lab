# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Liger query RMSNorm + Triton interleaved RoPE and paged FP8 cache insertion."""

import torch

from vllm.triton_utils import tl, triton

from .liger_ops import rms_norm


@triton.jit
def _rope(
    X,
    Y,
    POS,
    CS,
    N: tl.constexpr,
    H: tl.constexpr,
    OH: tl.constexpr,
    D: tl.constexpr,
    ROT: tl.constexpr,
    XS: tl.constexpr,
    XH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    c = tl.arange(0, BLOCK)
    x = tl.load(X + row * XS + head * XH + c, (head < H) & (c < D), 0).to(tl.float32)
    rc = c - (D - ROT)
    pair = tl.maximum(rc // 2, 0)
    base = D - ROT + pair * 2
    a = tl.load(
        X + row * XS + head * XH + base, (head < H) & (rc >= 0) & (c < D), 0
    ).to(tl.float32)
    b = tl.load(
        X + row * XS + head * XH + base + 1, (head < H) & (rc >= 0) & (c < D), 0
    ).to(tl.float32)
    pos = tl.load(POS + row).to(tl.int64)
    co = tl.load(CS + pos * ROT + pair, rc >= 0, 0).to(tl.float32)
    si = tl.load(CS + pos * ROT + ROT // 2 + pair, rc >= 0, 0).to(tl.float32)
    rot = tl.where(rc % 2 == 0, a * co - b * si, b * co + a * si)
    x = tl.where(rc >= 0, rot, x)
    tl.store(Y + (row * OH + head) * D + c, x, c < D)


def rotate(x, positions, cos_sin, padded_heads=None):
    n, h, d = x.shape
    oh = padded_heads or h
    out = torch.empty((n, oh, d), device=x.device, dtype=x.dtype)
    _rope[(n, oh)](
        x,
        out,
        positions,
        cos_sin,
        n,
        h,
        oh,
        d,
        cos_sin.shape[-1],
        x.stride(0),
        x.stride(1),
        triton.next_power_of_2(d),
        enable_fp_fusion=True,
    )
    return out


def qnorm_rope_insert(
    q,
    kv,
    cache,
    slot_mapping,
    positions,
    cos_sin_cache,
    padded_heads,
    eps,
    block_size,
    apply_q_norm=True,
    kv_mxfp8=False,
    apply_q_rope=True,
    is_q_interleaved=False,
):
    from vllm.models.deepseek_v4.common.ops.cache_utils import (
        quantize_and_insert_k_cache,
    )

    if kv_mxfp8 or is_q_interleaved:
        raise ValueError(
            "This profile preserves the captured legacy KV and "
            "non-interleaved query layout"
        )
    n, h, d = q.shape
    if apply_q_norm:
        qn = torch.empty_like(q)
        rms_norm(qn.view(-1, d), q.view(-1, d), None, eps)
    else:
        qn = q
    if apply_q_rope:
        query = rotate(qn, positions, cos_sin_cache, padded_heads)
    else:
        query = (
            torch.nn.functional.pad(qn, (0, 0, 0, max(0, padded_heads - h)))
            if padded_heads
            else qn
        )
    key = rotate(kv.view(n, 1, d), positions, cos_sin_cache).view(n, d)
    quantize_and_insert_k_cache(key, cache, slot_mapping, block_size)
    return query
