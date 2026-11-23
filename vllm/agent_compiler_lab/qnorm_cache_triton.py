# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Liger RMSNorm, FlagGems interleaved RoPE and vLLM paged FP8 cache insertion."""

import torch

from .liger_ops import rms_norm


def rotate(x, positions, cos_sin, padded_heads=None):
    from flag_gems import apply_rotary_pos_emb

    n, h, d = x.shape
    rot = cos_sin.shape[-1]
    cos, sin = cos_sin.chunk(2, dim=-1)
    tail = x[..., d - rot :]
    rotated, _ = apply_rotary_pos_emb(
        tail, tail, cos, sin, positions, rotary_interleaved=True
    )
    out = torch.cat((x[..., : d - rot], rotated), dim=-1)
    if padded_heads and padded_heads > h:
        out = torch.nn.functional.pad(out, (0, 0, 0, padded_heads - h))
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
