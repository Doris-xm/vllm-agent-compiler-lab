# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check library BMM buffers and sparse-attention sink/empty-row semantics."""

import argparse
import json
from pathlib import Path

import torch

from vllm.agent_compiler_lab import library_ops, sparse_triton


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for seed in range(3):
        torch.manual_seed(seed)
        for m in [1, 4, 128, 512]:
            a = torch.randn((1, m, 4096), device="cuda", dtype=torch.bfloat16)
            b = torch.randn((1, 1024, 4096), device="cuda", dtype=a.dtype).transpose(
                1, 2
            )
            reference = torch.bmm(a, b)
            out = torch.empty_like(reference)
            returned = library_ops.bmm_out(a, b, out=out)
            assert returned.data_ptr() == out.data_ptr()
            torch.testing.assert_close(out, reference, atol=0.02, rtol=0.02)
            records.append({"operator": "library_bmm", "m": m, "seed": seed})

        q = torch.randn((4, 64, 512), device="cuda", dtype=torch.bfloat16) * 0.1
        kv = torch.randn((40, 1, 512), device="cuda", dtype=q.dtype) * 0.1
        indices = torch.randint(0, 40, (4, 1, 35), device="cuda", dtype=torch.int32)
        indices[2, 0, :16] = -1
        lengths = torch.tensor([0, 1, 17, 31], device="cuda", dtype=torch.int32)
        sink = torch.linspace(-2, 2, 64, device="cuda")
        slots = indices[:, 0]
        valid = (slots >= 0) & (torch.arange(35, device="cuda") < lengths[:, None])
        gathered = kv[slots.clamp(min=0).long(), 0].float()
        scores = torch.einsum("mhd,mkd->mhk", q.float(), gathered) * 0.05
        scores = scores.masked_fill(~valid[:, None], -float("inf"))
        expected_lse = torch.logaddexp(torch.logsumexp(scores, dim=-1), sink)
        probabilities = torch.exp(scores - expected_lse[..., None])
        expected = torch.einsum("mhk,mkd->mhd", probabilities, gathered)
        expected_max = torch.maximum(scores.amax(dim=-1), sink)
        out = torch.empty_like(q)
        actual, maximum, lse = sparse_triton.prefill(
            q, kv, indices, 0.05, attn_sink=sink, topk_length=lengths, out=out
        )
        assert actual.data_ptr() == out.data_ptr()
        torch.testing.assert_close(actual.float(), expected, atol=0.002, rtol=0.02)
        torch.testing.assert_close(lse, expected_lse, atol=0.0001, rtol=0.0001)
        torch.testing.assert_close(maximum, expected_max, atol=0.0001, rtol=0.0001)
        assert torch.count_nonzero(actual[0]).item() == 0
        records.append({"operator": "sparse_sink_empty_and_padded_rows", "seed": seed})
    args.output.write_text(
        json.dumps({"status": "passed", "records": records}, indent=2)
    )
    print("PASS", len(records), "library adapter checks", flush=True)


if __name__ == "__main__":
    main()
