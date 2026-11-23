# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check CUDA dispatch, output ownership and ragged TopK against native vLLM."""

import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path

import flag_gems
import torch

import vllm._custom_ops  # noqa: F401
from vllm.agent_compiler_lab import basic_ops

sys.path.insert(0, str(Path(flag_gems.__file__).resolve().parents[2]))
from tests.accuracy_utils import gems_assert_close, gems_assert_equal  # noqa: E402


def cases(seed):
    torch.manual_seed(seed)
    a = torch.randint(-50, 50, (4, 32), device="cuda", dtype=torch.int32)
    b = torch.randint(1, 20, (4, 32), device="cuda", dtype=torch.int32)
    mask = a > 0
    floats = torch.randn((4, 256), device="cuda")
    features = torch.randn((128, 5120), device="cuda", dtype=torch.bfloat16)
    index = torch.tensor([0, 17, 63], device="cuda")
    gather_index = index[:, None].expand(3, 5120)
    for name, call in [
        ("add", lambda: torch.add(a, b, alpha=2)),
        ("sub", lambda: torch.sub(a, b, alpha=2)),
        ("fill_", lambda: a.clone().fill_(7)),
        ("floor_divide", lambda: torch.floor_divide(a, b)),
        ("ge", lambda: torch.ge(a, 3)),
        ("eq", lambda: torch.eq(a, 3)),
        ("gt", lambda: torch.gt(a, 3)),
        ("ne", lambda: torch.ne(a, 3)),
        ("index", lambda: torch.ops.aten.index.Tensor(features, [index])),
        ("argmax", lambda: torch.argmax(floats, dim=-1)),
        ("gather", lambda: torch.gather(features, 0, gather_index)),
        ("zero_", lambda: floats.clone().zero_()),
        ("max", lambda: a.max()),
        ("min", lambda: a.min()),
        ("diff", lambda: a.diff(dim=-1)),
        ("sum", lambda: a.sum(dim=-1)),
        ("clamp", lambda: a.clamp(-4, 7)),
        ("clamp_", lambda: a.clone().clamp_(min=0)),
        ("div", lambda: torch.div(a, b, rounding_mode="floor")),
        ("index_select", lambda: torch.index_select(features, 0, index)),
        ("index_copy_", lambda: features.clone().index_copy_(0, index, features[:3])),
        ("any", lambda: mask.any()),
        ("all", lambda: mask.all()),
        ("__or__", lambda: torch.ops.aten.__or__.Tensor(mask, ~mask)),
        ("bitwise_or", lambda: torch.bitwise_or(mask, ~mask)),
        ("__and__", lambda: torch.ops.aten.__and__.Tensor(mask, ~mask)),
        ("bitwise_and", lambda: torch.bitwise_and(mask, ~mask)),
        ("bitwise_not", lambda: ~mask),
        ("cumsum", lambda: a.cumsum(dim=-1, dtype=torch.int32)),
        ("arange", lambda: torch.arange(-7, 32, 3, device="cuda")),
        ("topk", lambda: floats.topk(8, dim=-1)),
        ("topk", lambda: floats.topk(2, dim=0, largest=False)),
        ("sum", lambda: features.sum(dim=-1)),
        ("add", lambda: features + features),
    ]:
        yield "aten::" + name, call

    for name, call in [
        ("ge", lambda out: torch.ge(a, 3, out=out)),
        ("gather", lambda out: torch.gather(features, 0, gather_index, out=out)),
        ("sub", lambda out: torch.sub(a, b, out=out)),
        ("diff", lambda out: torch.diff(a, dim=-1, out=out)),
        ("arange", lambda out: torch.arange(3, 35, 2, out=out)),
        ("cumsum", lambda out: torch.cumsum(a, -1, out=out)),
    ]:
        dtype = (
            torch.bool
            if name == "ge"
            else features.dtype
            if name == "gather"
            else a.dtype
        )
        buffer = torch.empty(0, device="cuda", dtype=dtype)

        def invoke(call=call, buffer=buffer):
            result = call(buffer)
            assert result is buffer
            return result.clone()

        yield "aten::" + name, invoke

    for rows, width in [(1, 1024), (4, 2048)]:
        logits = torch.randn((rows, width), device="cuda")
        lengths = torch.linspace(0, width, rows, device="cuda").int()[:, None]
        output = torch.empty((rows, 512), device="cuda", dtype=torch.int32)
        workspace = torch.empty((1048576,), device="cuda", dtype=torch.uint8)

        def decode(
            logits=logits,
            lengths=lengths,
            output=output,
            workspace=workspace,
            width=width,
        ):
            torch.ops._C.cooperative_topk(
                logits, lengths, output, workspace, 512, width
            )
            return output.sort(dim=-1).values

        yield "_C::cooperative_topk", decode

    for rows, width, stride in [(128, 1024, 1280), (384, 1536, 1792)]:
        logits = torch.randn((rows, stride), device="cuda")[:, :width]
        starts = torch.arange(rows, device="cuda", dtype=torch.int32) % 13
        lengths = torch.linspace(0, width - 13, rows, device="cuda").int()
        ends = starts + lengths
        output = torch.empty((rows, 512), device="cuda", dtype=torch.int32)

        def prefill(logits=logits, starts=starts, ends=ends, output=output, rows=rows):
            torch.ops._C.top_k_per_row_prefill(
                logits, starts, ends, output, rows, logits.stride(0), 1, 512
            )
            return output.sort(dim=-1).values

        yield "_C::top_k_per_row_prefill", prefill


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for seed in range(3):
        basic_ops.disable()
        checks = [(op, call, call()) for op, call in cases(seed)]
        basic_ops.install()
        for operator, call, reference in checks:
            try:
                actual = call()
                torch.accelerator.synchronize()
                if isinstance(actual, tuple):
                    for value, expected in zip(actual, reference):
                        gems_assert_equal(value, expected)
                elif actual.is_floating_point():
                    gems_assert_close(actual, reference, actual.dtype)
                else:
                    gems_assert_equal(actual, reference)
                records.append({"seed": seed, "operator": operator, "status": "passed"})
            except Exception:
                records.append(
                    {
                        "seed": seed,
                        "operator": operator,
                        "status": "failed",
                        "error": traceback.format_exc(),
                    }
                )
                print(records[-1], flush=True)
        dispatch = basic_ops.status()
        basic_ops.disable()
        print("BASIC_CHECK_SEED", seed, "completed", flush=True)
    report = {
        "records": records,
        "dispatch": dispatch,
        "passed": sum(r["status"] == "passed" for r in records),
        "failed": sum(r["status"] == "failed" for r in records),
        "operator_families": len({r["operator"] for r in records}),
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(basic_ops.__file__), Path(__file__)]
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("records", "dispatch")}
        ),
        flush=True,
    )
    if report["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
