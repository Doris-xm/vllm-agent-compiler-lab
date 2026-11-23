# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch


def prefill(
    q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None, out=None
):
    from vllm.v1.attention.ops.xpu_mla_sparse import triton_bf16_mla_sparse_interface

    if q.shape[-1] != 512 or d_v != 512 or kv.shape[1] != 1:
        raise ValueError("DSv4 sparse Triton path expects one 512-dimensional KV head")
    if topk_length is not None:
        positions = torch.arange(indices.shape[-1], device=indices.device)
        indices = torch.where(positions < topk_length.reshape(-1, 1, 1), indices, -1)
    padding = -indices.shape[-1] % 16
    if padding:
        indices = torch.nn.functional.pad(indices, (0, padding), value=-1)
    result, maximum, lse = triton_bf16_mla_sparse_interface(
        q, kv, indices, sm_scale, d_v=d_v, block_dpe=0
    )
    if attn_sink is not None:
        sink = attn_sink.view(1, -1).float()
        combined_lse = torch.logaddexp(lse, sink)
        result = (result.float() * torch.exp(lse - combined_lse).unsqueeze(-1)).to(
            q.dtype
        )
        maximum = torch.maximum(maximum, sink)
        lse = combined_lse
    if out is not None:
        out.copy_(result)
        result = out
    return result, maximum, lse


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
