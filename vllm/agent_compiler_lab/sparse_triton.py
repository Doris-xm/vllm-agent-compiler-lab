# Derived from vLLM v0.32.0 v1/attention/ops/xpu_mla_sparse.py.
# Apache-2.0; original copyright headers below retained.
# Agent Compiler Lab changes: portable CUDA launch, attention sink, variable
# sparse lengths, FP8 paged gather, and caller-owned outputs.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.triton_utils import LOG2E, LOGE2, tl, triton


@triton.jit
def _sparse_core(
    q_buffer,
    k_buffer,
    v_buffer,
    indices_ptr,
    out_ptr,
    softmax_lse_ptr,
    max_logits_ptr,
    seq_q,
    seq_kv,
    h_q,
    dim_qk,
    dim_v,
    stride_q_token,
    stride_q_head,
    stride_k_token,
    stride_k_head,
    stride_v_token,
    stride_v_head,
    stride_out_token,
    stride_out_head,
    stride_lse,
    stride_indices_token,
    stride_indices_head,
    sm_scale,
    kv_group_num: tl.constexpr,
    index_topk: tl.constexpr,
    BLOCK_H: tl.constexpr,  # block size for num heads
    BLOCK_M: tl.constexpr,  # block size for num tokens
    BLOCK_N: tl.constexpr,  # block size for indices
    BLOCK_DV: tl.constexpr,  # block size for dim_v
    BLOCK_DMODEL: tl.constexpr,  # block size for dim_nope
    BLOCK_DPE: tl.constexpr,  # block size for positional embedding
    LOGE2: tl.constexpr,
    TOPK_LENS,
    SINK,
    HAS_LENS: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    cur_q = tl.program_id(0)
    cur_head_id = tl.program_id(1)
    cur_kv_head_id = cur_head_id // tl.cdiv(kv_group_num, BLOCK_H)

    VALID_BLOCK_H: tl.constexpr = BLOCK_H if kv_group_num > BLOCK_H else kv_group_num
    cur_head = cur_head_id * VALID_BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < (cur_head_id + 1) * VALID_BLOCK_H
    mask_h = mask_h & (cur_head < h_q)

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)

    off_q = cur_q * stride_q_token + cur_head[:, None] * stride_q_head + offs_d[None, :]
    mask_dmodel = offs_d < BLOCK_DMODEL
    q = tl.load(
        q_buffer + off_q, mask=(mask_h[:, None]) & (mask_dmodel[None, :]), other=0.0
    )

    if BLOCK_DPE > 0:
        offs_dpe = BLOCK_DMODEL + tl.arange(0, BLOCK_DPE)
        off_qpe = (
            cur_q * stride_q_token
            + cur_head[:, None] * stride_q_head
            + offs_dpe[None, :]
        )
        # assume dim_qk == BLOCK_DMODEL + BLOCK_DPE
        mask_dpe = offs_dpe < dim_qk
        qpe = tl.load(
            q_buffer + off_qpe, mask=(mask_h[:, None]) & (mask_dpe[None, :]), other=0.0
        )

    # Use a finite sentinel rather than -inf: if every key in a chunk is
    # masked (e.g. leading -1 padding in `indices`) an -inf running max gives
    # re_scale = exp2(-inf - -inf) = NaN, permanently poisoning acc / e_sum.
    e_max = tl.zeros([BLOCK_H], dtype=tl.float32) - 1.0e30
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    if HAS_SINK:
        e_max = (
            tl.load(SINK + cur_head, mask=mask_h, other=0).to(tl.float32)
            * 1.4426950408889634
        )
        e_sum = tl.full([BLOCK_H], 1, tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_DV], dtype=tl.float32)

    for start_indice in range(0, index_topk, BLOCK_N):
        offs_indice = start_indice + tl.arange(0, BLOCK_N)
        mask_indice = offs_indice < index_topk
        if HAS_LENS:
            mask_indice = mask_indice & (offs_indice < tl.load(TOPK_LENS + cur_q))
        indices = tl.load(
            indices_ptr
            + (
                cur_q * stride_indices_token
                + cur_kv_head_id * stride_indices_head
                + offs_indice
            ),
            mask=mask_indice,
            other=-1,
        )

        mask_kv = (indices >= 0) & (indices < seq_kv)
        mask_kv_d = mask_dmodel
        offs_k = (
            indices[None, :] * stride_k_token
            + cur_kv_head_id * stride_k_head
            + offs_d[:, None]
        )

        # q_nope @ k_nope
        k = tl.load(
            k_buffer + offs_k, mask=(mask_kv[None, :]) & (mask_kv_d[:, None]), other=0.0
        )
        qk = tl.dot(q, k.to(q.dtype))

        if BLOCK_DPE > 0:
            # q_rope @ k_rope
            offs_kpe = (
                indices[None, :] * stride_k_token
                + cur_kv_head_id * stride_k_head
                + offs_dpe[:, None]
            )
            mask_k_dpe = offs_dpe < dim_qk
            kpe = tl.load(
                k_buffer + offs_kpe,
                mask=(mask_kv[None, :]) & (mask_k_dpe[:, None]),
                other=0.0,
            )
            qk += tl.dot(qpe, kpe.to(q.dtype))

        # apply scaling
        qk *= sm_scale
        qk = tl.where((mask_h[:, None]) & (mask_kv[None, :]), qk, -1.0e30)

        # load v
        mask_v_d = offs_dv < dim_v
        offs_v = (
            indices[:, None] * stride_v_token
            + cur_kv_head_id * stride_v_head
            + offs_dv[None, :]
        )
        v = tl.load(
            v_buffer + offs_v, mask=(mask_kv[:, None]) & (mask_v_d[None, :]), other=0.0
        )

        # online softmax
        n_e_max = tl.maximum(tl.max(qk, 1), e_max)
        re_scale = tl.exp2(e_max - n_e_max)
        p = tl.exp2(qk - n_e_max[:, None])
        acc *= re_scale[:, None]

        # score @ v
        acc += tl.dot(p.to(v.dtype), v)

        # update global sum and max
        e_sum = e_sum * re_scale + tl.sum(p, 1)
        e_max = n_e_max

    # rescaling
    acc = tl.where(e_sum[:, None] > 0, acc / e_sum[:, None], 0)

    max_logits = e_max * LOGE2
    # calculate lse
    lse = max_logits + tl.log2(e_sum) * LOGE2

    # write output
    offs_o = (
        cur_q * stride_out_token
        + cur_head[:, None] * stride_out_head
        + offs_dv[None, :]
    )
    mask_out_d = offs_dv < dim_v
    tl.store(
        out_ptr + offs_o,
        acc.to(tl.bfloat16),
        mask=(mask_h[:, None]) & (mask_out_d[None, :]),
    )

    offs_lse = cur_q * stride_lse + cur_head
    tl.store(softmax_lse_ptr + offs_lse, lse, mask=mask_h)
    tl.store(max_logits_ptr + offs_lse, max_logits, mask=mask_h)


def prefill(
    q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None, out=None
):
    if q.shape[-1] != 512 or d_v != 512 or kv.shape[1] != 1:
        raise ValueError("DSv4 sparse Triton path expects one 512-dimensional KV head")
    if out is None:
        out = torch.empty_like(q)
    n, h, d = q.shape
    maximum = torch.empty((n, h), device=q.device, dtype=torch.float32)
    lse = torch.empty_like(maximum)
    _sparse_core[(n, triton.cdiv(h, 16))](
        q_buffer=q,
        k_buffer=kv,
        v_buffer=kv,
        indices_ptr=indices,
        out_ptr=out,
        softmax_lse_ptr=lse,
        max_logits_ptr=maximum,
        seq_q=n,
        seq_kv=kv.shape[0],
        h_q=h,
        dim_qk=d,
        dim_v=d_v,
        stride_q_token=q.stride(0),
        stride_q_head=q.stride(1),
        stride_k_token=kv.stride(0),
        stride_k_head=kv.stride(1),
        stride_v_token=kv.stride(0),
        stride_v_head=kv.stride(1),
        stride_out_token=out.stride(0),
        stride_out_head=out.stride(1),
        stride_lse=lse.stride(0),
        stride_indices_token=indices.stride(0),
        stride_indices_head=indices.stride(1),
        sm_scale=sm_scale * LOG2E,
        kv_group_num=h,
        index_topk=indices.shape[-1],
        BLOCK_H=16,
        BLOCK_M=32,
        BLOCK_N=16,
        BLOCK_DV=512,
        BLOCK_DMODEL=512,
        BLOCK_DPE=0,
        LOGE2=LOGE2,
        TOPK_LENS=topk_length,
        SINK=attn_sink,
        HAS_LENS=topk_length is not None,
        HAS_SINK=attn_sink is not None,
        num_warps=4,
    )
    return out, maximum, lse


def decode(
    q,
    k_cache,
    block_table,
    cache_seqlens,
    head_dim_v,
    tile_scheduler_metadata,
    num_splits=None,
    softmax_scale=None,
    causal=False,
    is_fp8_kvcache=False,
    indices=None,
    attn_sink=None,
    extra_k_cache=None,
    extra_indices_in_kvcache=None,
    topk_length=None,
    extra_topk_length=None,
    out=None,
):
    from vllm.models.deepseek_v4.xpu.xpu_sparse_decode_fp8 import dequant_gather_slots

    if not is_fp8_kvcache or indices is None or block_table is not None:
        raise ValueError(
            "DSv4 sparse decode adapter requires FP8 cache and explicit slot indices"
        )
    if k_cache.shape[-1] != 584 or (
        extra_k_cache is not None and extra_k_cache.shape[-1] != 584
    ):
        raise ValueError(
            "This profile preserves the captured 584-byte FP8 cache layout"
        )
    flat = q.view(-1, q.shape[-2], q.shape[-1])
    n = flat.shape[0]
    widths = [indices.shape[-1]]
    if extra_k_cache is not None:
        widths.append(extra_indices_in_kvcache.shape[-1])
    total = sum(widths)
    workspace = torch.empty((n * total, 512), device=q.device, dtype=torch.bfloat16)
    primary = indices.reshape(n, -1)
    dequant_gather_slots(
        workspace[: n * widths[0]],
        k_cache.squeeze(-2),
        primary.reshape(-1),
        k_cache.shape[1],
    )
    pos = torch.arange(total, device=q.device, dtype=torch.int32)[None, :]
    tok = torch.arange(n, device=q.device, dtype=torch.int32)[:, None]
    lens = (
        topk_length.reshape(n, 1)
        if topk_length is not None
        else torch.full((n, 1), widths[0], device=q.device, dtype=torch.int32)
    )
    local = tok * widths[0] + pos
    valid = (pos < lens) & (
        primary.gather(1, pos.expand(n, -1).clamp(max=widths[0] - 1).long()) >= 0
    )
    if len(widths) == 2:
        dequant_gather_slots(
            workspace[n * widths[0] :],
            extra_k_cache.squeeze(-2),
            extra_indices_in_kvcache.reshape(-1),
            extra_k_cache.shape[1],
        )
        extra_lens = (
            extra_topk_length.reshape(n, 1)
            if extra_topk_length is not None
            else torch.full_like(lens, widths[1])
        )
        is_extra = (pos >= lens) & (pos < lens + extra_lens)
        local = torch.where(
            is_extra, n * widths[0] + tok * widths[1] + pos - lens, local
        )
        extra_ids = extra_indices_in_kvcache.reshape(n, -1)
        is_extra = is_extra & (
            extra_ids.gather(1, (pos - lens).clamp(min=0, max=widths[1] - 1).long())
            >= 0
        )
        valid = valid | is_extra
    local = torch.where(valid, local, -1).to(torch.int32).unsqueeze(1)
    if out is None:
        out = torch.empty_like(q)
    result, _, lse = prefill(
        flat,
        workspace.unsqueeze(1),
        local,
        softmax_scale or q.shape[-1] ** -0.5,
        head_dim_v,
        attn_sink,
        out=out.view_as(flat),
    )
    return out, lse.view(q.shape[:-1]).transpose(-1, -2)
