# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch


def prepare_decode_workspace(
    q,
    k_cache,
    indices,
    topk_length,
    extra_k_cache,
    extra_indices_in_kvcache,
    extra_topk_length,
):
    from vllm.models.deepseek_v4.xpu.xpu_sparse_decode_fp8 import dequant_gather_slots

    for tensor in (q, k_cache, indices):
        for dim in range(1, tensor.ndim):
            torch._dynamo.mark_static(tensor, dim)
    if extra_k_cache is not None:
        for tensor in (extra_k_cache, extra_indices_in_kvcache):
            for dim in range(1, tensor.ndim):
                torch._dynamo.mark_static(tensor, dim)

    n = q.shape[0]
    widths = [indices.shape[-1]]
    if extra_k_cache is not None:
        widths.append(extra_indices_in_kvcache.shape[-1])
    total = sum(widths)
    workspace = torch.empty((n * widths[0], 512), device=q.device, dtype=torch.bfloat16)
    primary = indices.reshape(n, -1)
    lens = (
        topk_length.reshape(n, 1)
        if topk_length is not None
        else torch.full((n, 1), widths[0], device=q.device, dtype=torch.int32)
    )
    # Native FlashMLA ignores the unspecified indices beyond each query's length.
    # Mask them before gathering, since the unused tail may contain arbitrary IDs.
    primary = torch.where(
        torch.arange(widths[0], device=q.device)[None, :] < lens, primary, -1
    )
    dequant_gather_slots(
        workspace,
        k_cache.squeeze(-2),
        primary.reshape(-1),
        k_cache.shape[1],
    )
    pos = torch.arange(total, device=q.device, dtype=torch.int32)[None, :]
    tok = torch.arange(n, device=q.device, dtype=torch.int32)[:, None]
    local = tok * widths[0] + pos
    valid = (pos < lens) & (
        primary.gather(1, pos.expand(n, -1).clamp(max=widths[0] - 1).long()) >= 0
    )
    if extra_k_cache is not None:
        extra_lens = (
            extra_topk_length.reshape(n, 1)
            if extra_topk_length is not None
            else torch.full_like(lens, widths[1])
        )
        extra_ids = extra_indices_in_kvcache.reshape(n, -1)
        extra_ids = torch.where(
            torch.arange(widths[1], device=q.device)[None, :] < extra_lens,
            extra_ids,
            -1,
        )
        # Separate buffers keep custom-kernel writes free of overlapping views
        # during AOT functionalization. Concatenate only after both gathers.
        extra_workspace = torch.empty(
            (n * widths[1], 512), device=q.device, dtype=torch.bfloat16
        )
        dequant_gather_slots(
            extra_workspace,
            extra_k_cache.squeeze(-2),
            extra_ids.reshape(-1),
            extra_k_cache.shape[1],
        )
        workspace = torch.cat((workspace, extra_workspace), dim=0)
        is_extra = (pos >= lens) & (pos < lens + extra_lens)
        local = torch.where(
            is_extra, n * widths[0] + tok * widths[1] + pos - lens, local
        )
        is_extra = is_extra & (
            extra_ids.gather(1, (pos - lens).clamp(min=0, max=widths[1] - 1).long())
            >= 0
        )
        valid = valid | is_extra
    local = torch.where(valid, local, -1).to(torch.int32).unsqueeze(1)
    padding = -total % 16
    if padding:
        local = torch.nn.functional.pad(local, (0, padding), value=-1)
    return workspace.unsqueeze(1), local


def finish_decode_attention(result, lse, attn_sink, out):
    if attn_sink is not None:
        combined_lse = torch.logaddexp(lse, attn_sink.view(1, -1).float())
        result = (result.float() * torch.exp(lse - combined_lse).unsqueeze(-1)).to(
            result.dtype
        )
    if out is not None:
        out.copy_(result)
        result = out
    return result, lse


# Compile the glue separately to retain the library attention kernel's scalar ABI.
prepare_decode_workspace_compiled = torch.compile(
    prepare_decode_workspace, fullgraph=True, dynamic=True
)
finish_decode_attention_compiled = torch.compile(
    finish_decode_attention, fullgraph=True, dynamic=True
)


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
    from vllm.v1.attention.ops.xpu_mla_sparse import triton_bf16_mla_sparse_interface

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
    if q.shape[-1] != 512 or head_dim_v != 512:
        raise ValueError("DSv4 sparse Triton path expects one 512-dimensional KV head")
    flat = q.view(-1, q.shape[-2], q.shape[-1])
    workspace, local = prepare_decode_workspace_compiled(
        flat,
        k_cache,
        indices,
        topk_length,
        extra_k_cache,
        extra_indices_in_kvcache,
        extra_topk_length,
    )
    result, _, lse = triton_bf16_mla_sparse_interface(
        flat,
        workspace,
        local,
        softmax_scale or q.shape[-1] ** -0.5,
        d_v=head_dim_v,
        block_dpe=0,
    )
    result, lse = finish_decode_attention_compiled(
        result, lse, attn_sink, None if out is None else out.view_as(flat)
    )
    result = result.view_as(q) if out is None else out
    return result, lse.view(q.shape[:-1]).transpose(-1, -2)
