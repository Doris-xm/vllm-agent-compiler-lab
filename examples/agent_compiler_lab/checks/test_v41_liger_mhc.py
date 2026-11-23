#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Validate DeepSeek V4.1 carried-pre-mix semantics at all captured sizes."""

import argparse
import json
import pathlib

import torch

from vllm.agent_compiler_lab.liger_mhc import delayed_post_pre, delayed_pre
from vllm.model_executor.kernels.mhc.tilelang import (
    mhc_fused_post_pre_delayed_tilelang,
    mhc_pre_delayed_tilelang,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=pathlib.Path, required=True)
    a = p.parse_args()
    rows = []
    for m in [1, 2, 3, 4, 17, 33, 128, 129, 258, 385, 512, 1024, 1537]:
        for seed in range(3):
            torch.manual_seed(seed)
            residual = torch.randn((m, 4, 5120), device="cuda", dtype=torch.bfloat16)
            x = torch.randn((m, 5120), device="cuda", dtype=residual.dtype)
            fn = torch.randn((24, 20480), device="cuda") * 0.01
            fb = torch.randn((24, 5120), device="cuda") * 0.01
            scale = torch.tensor([0.5, 0.5, 0.5], device="cuda")
            bias = torch.randn((24,), device="cuda") * 0.1
            weight = torch.randn((5120,), device="cuda", dtype=residual.dtype)
            hp = torch.sigmoid(torch.randn((m, 4), device="cuda"))
            post = torch.sigmoid(torch.randn((m, 4, 1), device="cuda")) * 2
            comb = torch.softmax(torch.randn((m, 4, 4), device="cuda"), dim=-1)
            common = (scale, bias, 1e-6, 1e-6, 1e-6, 2.0, 20)
            for name, native, candidate, args, kwargs in [
                (
                    "first_pre",
                    mhc_pre_delayed_tilelang,
                    delayed_pre,
                    (residual, fb, *common),
                    {"x": x, "norm_weight": weight},
                ),
                (
                    "carried_pre",
                    mhc_pre_delayed_tilelang,
                    delayed_pre,
                    (residual, fn, *common),
                    {"pre_mix": hp, "norm_weight": weight},
                ),
                (
                    "post_pre",
                    mhc_fused_post_pre_delayed_tilelang,
                    delayed_post_pre,
                    (x, residual, post, comb, fn, *common),
                    {"pre_mix": hp, "norm_weight": weight, "capture_aux": True},
                ),
            ]:
                expected = native(*args, **kwargs)
                got = candidate(*args, **kwargs)
                errors = []
                for lhs, rhs in zip(got, expected):
                    tol = 0.02 if lhs.dtype == torch.bfloat16 else 0.001
                    torch.testing.assert_close(lhs, rhs, rtol=tol, atol=tol)
                    errors.append(
                        (lhs.float() - rhs.float()).abs().max().item()
                        if lhs.numel()
                        else 0
                    )
                rows.append(
                    {"operator": name, "m": m, "seed": seed, "max_abs_errors": errors}
                )
                a.output.write_text(
                    json.dumps({"status": "running", "records": rows}, indent=2) + "\n"
                )
                print("PASS", name, m, seed, errors, flush=True)
    a.output.write_text(
        json.dumps({"status": "passed", "records": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
