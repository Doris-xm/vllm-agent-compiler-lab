#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check packed MXFP8 projection and FP8 indexer scale/layout contracts."""

import argparse
import json
import pathlib
from types import SimpleNamespace

import torch

import vllm.utils.deep_gemm as native
from vllm.agent_compiler_lab import indexer_triton
from vllm.agent_compiler_lab.mxfp8_triton import LabMxfp8TritonLinearKernel
from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
    Mxfp8LinearLayerConfig,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    _mxfp8_e4m3_quantize_torch,
    dequant_mxfp8_to_bf16,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=pathlib.Path, required=True)
    p.add_argument("--only-linear", action="store_true")
    a = p.parse_args()
    rows = []

    def save(name, **info):
        rows.append({"operator": name, **info})
        a.output.write_text(
            json.dumps({"status": "running", "records": rows}, indent=2) + "\n"
        )
        print("PASS", name, info, flush=True)

    for m, k, n in [
        (1, 5120, 1024),
        (4, 5120, 256),
        (128, 1536, 512),
        (512, 4096, 1024),
    ]:
        for seed in range(3):
            torch.manual_seed(seed)
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.02
            val, scale = _mxfp8_e4m3_quantize_torch(w)
            layer = SimpleNamespace(weight=val, weight_scale=scale)
            impl = LabMxfp8TritonLinearKernel(Mxfp8LinearLayerConfig((n, k)))
            impl.process_weights_after_loading(layer)
            got = impl.apply_weights(layer, x)
            ref = (x.float() @ dequant_mxfp8_to_bf16(val, scale).float().t()).to(
                x.dtype
            )
            torch.testing.assert_close(got, ref, rtol=0.02, atol=0.01)
            assert layer.weight.dtype == torch.float8_e4m3fn
            replacement = torch.randn_like(w) * 0.02
            new_val, new_scale = _mxfp8_e4m3_quantize_torch(replacement)
            layer.weight = new_val
            layer.weight_scale = new_scale
            refreshed = impl.apply_weights(layer, x)
            replacement_ref = (
                x.float() @ dequant_mxfp8_to_bf16(new_val, new_scale).float().t()
            ).to(x.dtype)
            torch.testing.assert_close(refreshed, replacement_ref, rtol=0.02, atol=0.01)
            save(
                "mxfp8_w8a16",
                m=m,
                k=k,
                n=n,
                seed=seed,
                max_abs=(got.float() - ref.float()).abs().max().item(),
            )
    for seed in range(0 if a.only_linear else 3):
        torch.manual_seed(seed)
        m = 128
        h = 32
        d = 128
        n = 1024
        q = (torch.randn((m, h, d), device="cuda") * 0.1).to(torch.float8_e4m3fn)
        k = (torch.randn((n, d), device="cuda") * 0.1).to(torch.float8_e4m3fn)
        scale = torch.rand((n,), device="cuda") + 0.1
        weights = torch.rand((m, h), device="cuda") * 0.1
        start = torch.zeros((m,), device="cuda", dtype=torch.int32)
        end = torch.randint(128, n, (m,), device="cuda", dtype=torch.int32)
        args = ((q, None), (k, scale), weights, start, end, True)
        got = indexer_triton.dense(*args)
        ref = native.fp8_fp4_mqa_logits(*args)
        torch.testing.assert_close(got, ref, rtol=0.002, atol=0.002)
        save("dense_indexer_fp8", seed=seed)
    for b in [] if a.only_linear else [1, 4]:
        nb = 8
        bs = 64
        h = 32
        d = 128
        q = (torch.randn((b, 1, h, d), device="cuda") * 0.1).to(torch.float8_e4m3fn)
        cache = torch.zeros((nb, bs, 1, d + 4), device="cuda", dtype=torch.uint8)
        values = (torch.randn((nb, bs, d), device="cuda") * 0.1).to(torch.float8_e4m3fn)
        scales = torch.rand((nb, bs), device="cuda") + 0.1
        flat = cache.view(nb, -1)
        flat[:, : bs * d].copy_(values.view(torch.uint8).reshape(nb, -1))
        flat[:, bs * d :].copy_(scales.view(torch.uint8).reshape(nb, -1))
        weights = torch.rand((b, h), device="cuda") * 0.1
        context = torch.full((b, 1), nb * bs - 3, device="cuda", dtype=torch.int32)
        table = (
            torch.arange(nb, device="cuda", dtype=torch.int32)
            .unsqueeze(0)
            .expand(b, -1)
            .contiguous()
        )
        metadata = native.get_paged_mqa_logits_metadata(context, bs, 78)
        args = ((q, None), cache, weights, context, table, metadata, nb * bs, False)
        got = indexer_triton.paged(*args)
        ref = native.fp8_fp4_paged_mqa_logits(*args)
        valid = torch.arange(nb * bs, device="cuda")[None, :] < context.view(b, 1)
        torch.testing.assert_close(got[valid], ref[valid], rtol=0.002, atol=0.002)
        save("paged_indexer_fp8", b=b)
    a.output.write_text(
        json.dumps({"status": "passed", "records": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
