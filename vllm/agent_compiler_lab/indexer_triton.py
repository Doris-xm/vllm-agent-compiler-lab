# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""FP8 indexer logits using Triton; original checkpoint scale conventions retained."""

import torch

from vllm.triton_utils import triton


def dense(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, clean_logits):
    from flag_gems import fp8_fp4_mqa_logits

    values, qscale = q
    if qscale is not None or values.dtype != torch.float8_e4m3fn:
        raise ValueError("FP8 indexer profile requires folded query scale")
    return fp8_fp4_mqa_logits(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, clean_logits)


def paged(
    q,
    kv_cache,
    weights,
    context_lens,
    block_tables,
    schedule_metadata,
    max_model_len,
    clean_logits,
    indices=None,
):
    # Reuse vLLM's portable Triton paging/scoring kernel without its workspace
    # manager or ROCm device-tuning wrapper. Library retains Apache-2.0 notices.
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        _fp8_paged_mqa_logits_decode_kernel,
    )

    values, qscale = q
    if qscale is not None or indices is not None:
        raise ValueError("Captured FP8 uniform decode contract required")
    b, steps, h, d = values.shape
    block = kv_cache.shape[1]
    flat = kv_cache.reshape(kv_cache.shape[0], -1)
    val = flat.view(torch.float8_e4m3fn)
    scale = flat.view(torch.float32)
    out = torch.full(
        (b * steps, max_model_len),
        -float("inf"),
        device=values.device,
        dtype=torch.float32,
    )
    splits = max(1, min(78, triton.cdiv(max_model_len, 64), 1024 // (b * steps)))
    _fp8_paged_mqa_logits_decode_kernel[(b * steps, splits)](
        values,
        val,
        scale,
        weights,
        context_lens,
        block_tables,
        out,
        *values.stride()[:3],
        weights.stride(0),
        val.stride(0),
        scale.stride(0),
        block * d // 4,
        block_tables.stride(0),
        out.stride(0),
        block_tables.shape[1],
        max_model_len,
        NUM_HEADS=h,
        HEAD_SIZE=d,
        BLOCK_SIZE=block,
        BLOCK_KV=64,
        N_SPLITS=splits,
        NEXT_N=steps,
        CTX_PER_ROW=context_lens.numel() == b * steps,
        num_warps=4,
    )
    return out
