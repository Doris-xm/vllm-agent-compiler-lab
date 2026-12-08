#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Native-CUDA comparisons for full-profile dense, sparse and cache adapters."""

import argparse
import json
import pathlib

import torch

from vllm.agent_compiler_lab import dense_triton, qnorm_cache_triton, sparse_triton
from vllm.models.deepseek_v4.common.ops.cache_utils import quantize_and_insert_k_cache
from vllm.v1.attention.ops.flashmla import (
    flash_mla_sparse_fwd,
    flash_mla_with_kvcache,
    get_mla_metadata,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=pathlib.Path, required=True)
    p.add_argument("--only-decode", action="store_true")
    a = p.parse_args()
    records = []

    def save(name, **data):
        records.append({"test": name, **data})
        a.output.write_text(
            json.dumps({"status": "running", "records": records}, indent=2) + "\n"
        )
        print("PASS", name, data, flush=True)

    for m in [] if a.only_decode else [1, 4, 128, 129, 258, 512, 1024, 1537]:
        for seed in range(3):
            torch.manual_seed(seed)
            x = torch.randn((m, 5120), device="cuda", dtype=torch.bfloat16)
            w = torch.randn((256, 5120), device="cuda", dtype=x.dtype)
            candidate = dense_triton.router(x, w)
            ref = x.float() @ w.float().t()
            torch.testing.assert_close(candidate, ref, atol=0.003, rtol=0.003)
            save("dense_router", m=m, seed=seed)
            q = torch.randn((m, 64, 512), device="cuda", dtype=x.dtype) * 0.1
            kv = torch.randn((256, 1, 512), device="cuda", dtype=x.dtype) * 0.1
            indices = torch.randint(
                0, 256, (m, 1, 128), device="cuda", dtype=torch.int32
            )
            indices[:, 0, 3] = -1
            lens = torch.randint(4, 129, (m,), device="cuda", dtype=torch.int32)
            sink = torch.randn((64,), device="cuda")
            ref, ref_maximum, ref_lse = flash_mla_sparse_fwd(
                q, kv, indices, 0.05, attn_sink=sink, topk_length=lens
            )
            got, got_maximum, got_lse = sparse_triton.prefill(
                q, kv, indices, 0.05, attn_sink=sink, topk_length=lens
            )
            torch.testing.assert_close(got, ref, atol=0.002, rtol=0.02)
            torch.testing.assert_close(got_maximum, ref_maximum, atol=0.005, rtol=0.02)
            torch.testing.assert_close(got_lse, ref_lse, atol=0.005, rtol=0.02)
            save(
                "sparse_prefill",
                m=m,
                seed=seed,
                max_abs=(got.float() - ref.float()).abs().max().item(),
            )
            head = 8
            block = 32
            blocks = max(4, (m + block - 1) // block)
            raw = torch.zeros((blocks, block * 584), device="cuda", dtype=torch.uint8)
            q = torch.randn((m, head, 512), device="cuda", dtype=x.dtype)
            key = torch.randn((m, 512), device="cuda", dtype=x.dtype)
            slot = torch.arange(m, device="cuda", dtype=torch.int64)
            if m > 1:
                slot[-1] = -1
            pos = torch.arange(m, device="cuda", dtype=torch.int64)
            cs = torch.randn((m, 64), device="cuda", dtype=torch.float32)
            candidate_cache = raw.clone()
            native = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
                q, key, raw, slot, pos, cs, 64, 1e-6, block, False, False, True, False
            )
            library = torch.library.Library("_C", "IMPL", "CUDA")
            library.impl(
                "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
                qnorm_cache_triton.qnorm_rope_insert,
            )
            try:
                got = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
                    q,
                    key,
                    candidate_cache,
                    slot,
                    pos,
                    cs,
                    64,
                    1e-6,
                    block,
                    False,
                    False,
                    True,
                    False,
                )
            finally:
                library._destroy()
            torch.testing.assert_close(got, native, atol=0.03, rtol=0.02)
            # Compare encoded data and the seven live scale bytes, excluding padding.
            for bi in range(blocks):
                got_data = candidate_cache[bi, : block * 576].view(block, 576)
                ref_data = raw[bi, : block * 576].view(block, 576)
                torch.testing.assert_close(
                    got_data[:, :448], ref_data[:, :448], atol=0, rtol=0
                )
                torch.testing.assert_close(
                    got_data[:, 448:].contiguous().view(torch.bfloat16),
                    ref_data[:, 448:].contiguous().view(torch.bfloat16),
                    atol=0.01,
                    rtol=0.01,
                )
                torch.testing.assert_close(
                    candidate_cache[bi, block * 576 :].view(block, 8)[:, :7],
                    raw[bi, block * 576 :].view(block, 8)[:, :7],
                    atol=0,
                    rtol=0,
                )
            save(
                "qnorm_rope_cache",
                m=m,
                seed=seed,
                max_abs=(got.float() - native.float()).abs().max().item(),
            )
    # FP8 paged decode: exercise both primary and extra cache, lengths, invalid IDs.
    for m, extra in [(4, False), (4, True), (1024, True)]:
        block = 32
        caches = []
        for _ in range(2):
            cache = torch.zeros((4, block * 584), device="cuda", dtype=torch.uint8)
            k = torch.randn((128, 512), device="cuda", dtype=torch.bfloat16)
            quantize_and_insert_k_cache(
                k, cache, torch.arange(128, device="cuda", dtype=torch.int64), block
            )
            caches.append(cache.view(4, block, 1, 584))
        idx = torch.randint(0, 128, (m, 1, 128), device="cuda", dtype=torch.int32)
        idx[:, 0, 2] = -1
        idx2 = torch.randint(0, 128, (m, 1, 64), device="cuda", dtype=torch.int32)
        lens = torch.tensor([4, 16, 64, 128], device="cuda", dtype=torch.int32).repeat(
            m // 4
        )
        lens2 = torch.tensor([1, 4, 8, 32], device="cuda", dtype=torch.int32).repeat(
            m // 4
        )
        # Unused index tails are unspecified by the native API and can be garbage.
        idx.masked_fill_(
            torch.arange(128, device="cuda")[None, None, :] >= lens[:, None, None],
            1 << 30,
        )
        idx2.masked_fill_(
            torch.arange(64, device="cuda")[None, None, :] >= lens2[:, None, None],
            1 << 30,
        )
        q = torch.randn((m, 1, 64, 512), device="cuda", dtype=torch.bfloat16) * 0.1
        sink = torch.randn((64,), device="cuda")
        args = dict(
            q=q,
            k_cache=caches[0],
            block_table=None,
            cache_seqlens=None,
            head_dim_v=512,
            tile_scheduler_metadata=get_mla_metadata()[0],
            softmax_scale=0.05,
            is_fp8_kvcache=True,
            indices=idx,
            attn_sink=sink,
            topk_length=lens,
            extra_k_cache=caches[1] if extra else None,
            extra_indices_in_kvcache=idx2 if extra else None,
            extra_topk_length=lens2 if extra else None,
        )
        ref, ref_lse = flash_mla_with_kvcache(**args)
        got, got_lse = sparse_triton.decode(**args)
        torch.testing.assert_close(got, ref, atol=0.005, rtol=0.02)
        torch.testing.assert_close(got_lse, ref_lse, atol=0.005, rtol=0.02)
        output = torch.empty_like(q)
        buffered, lse = sparse_triton.decode(**args, out=output)
        assert buffered is output
        assert lse.shape == (m, 64, 1)
        torch.testing.assert_close(buffered, ref, atol=0.005, rtol=0.02)
        torch.testing.assert_close(lse, ref_lse, atol=0.005, rtol=0.02)
        save(
            "sparse_decode",
            extra=extra,
            max_abs=(got.float() - ref.float()).abs().max().item(),
        )
    a.output.write_text(
        json.dumps({"status": "passed", "records": records}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
