#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Native-vs-Triton checks for Torch 2.13 explicit-output-dtype overloads."""

import argparse
import json
import pathlib

import torch

from vllm.agent_compiler_lab import dense_triton


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--specs", type=pathlib.Path, required=True)
    p.add_argument("--output", type=pathlib.Path, required=True)
    a = p.parse_args()
    rows = []
    shapes = {
        tuple(tuple(s) for s in r["input_shapes"][:2])
        for r in json.loads(a.specs.read_text())
    }
    for sa, sb in sorted(shapes):
        for seed in range(3):
            torch.manual_seed(seed)
            x = torch.randn(sa, device="cuda", dtype=torch.bfloat16)
            b = torch.randn((sb[1], sb[0]), device="cuda", dtype=x.dtype).t()
            bias = torch.randn((sb[1],), device="cuda", dtype=torch.float32)
            for dtype in [torch.bfloat16, torch.float32]:
                reference = torch.ops.aten.mm.dtype(x, b, dtype)
                active_bias = bias.to(dtype)
                reference_add = torch.ops.aten.addmm.dtype(
                    active_bias, x, b, dtype, alpha=0.7, beta=0.3
                )
                lib = torch.library.Library("aten", "IMPL", "CUDA")
                for name, fn in [
                    ("mm.dtype", dense_triton.mm_dtype),
                    ("mm.dtype_out", dense_triton.mm_dtype),
                    ("addmm.dtype", dense_triton.addmm_dtype),
                    ("addmm.dtype_out", dense_triton.addmm_dtype),
                ]:
                    lib.impl(name, fn)
                try:
                    actual = torch.ops.aten.mm.dtype(x, b, dtype)
                    out = torch.empty_like(actual)
                    returned = torch.ops.aten.mm.dtype_out(x, b, dtype, out=out)
                    assert returned.data_ptr() == out.data_ptr()
                    actual_add = torch.ops.aten.addmm.dtype(
                        active_bias, x, b, dtype, alpha=0.7, beta=0.3
                    )
                    out_add = torch.empty_like(actual_add)
                    returned = torch.ops.aten.addmm.dtype_out(
                        active_bias, x, b, dtype, alpha=0.7, beta=0.3, out=out_add
                    )
                    assert returned.data_ptr() == out_add.data_ptr()
                finally:
                    lib._destroy()
                tol = 0.01 if dtype == torch.bfloat16 else 0.003
                for result, ref in [
                    (actual, reference),
                    (out, reference),
                    (actual_add, reference_add),
                    (out_add, reference_add),
                ]:
                    torch.testing.assert_close(result, ref, rtol=tol, atol=tol)
                rows.append(
                    {
                        "shapes": [sa, sb],
                        "seed": seed,
                        "dtype": str(dtype),
                        "overloads_checked": 4,
                    }
                )
                a.output.write_text(
                    json.dumps({"status": "running", "rows": rows}, indent=2) + "\n"
                )
                print("PASS", sa, sb, seed, dtype, flush=True)
    a.output.write_text(json.dumps({"status": "passed", "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
