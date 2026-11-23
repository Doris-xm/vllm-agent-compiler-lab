# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Native-vLLM semantic checks for actual library adapters."""

import unittest

import torch

from vllm.agent_compiler_lab import dispatch, liger_ops


class LigerContracts(unittest.TestCase):
    def tearDown(self):
        dispatch.disable()

    def test_rms_zero_epsilon_optional_weight(self):
        for scale in (0, 1e-10, 1):
            x = torch.randn((3, 5120), device="cuda", dtype=torch.bfloat16) * scale
            for w in (None, torch.randn((5120,), device="cuda", dtype=x.dtype)):
                a, b = torch.empty_like(x), torch.empty_like(x)
                torch.ops._C.rms_norm(a, x, w, 1e-20)
                liger_ops.rms_norm(b, x, w, 1e-20)
                torch.testing.assert_close(a, b, atol=0.01, rtol=0.01)

    def test_clamp_rounding_nonfinite(self):
        x = torch.randn((4, 576), device="cuda", dtype=torch.bfloat16) * 20
        x[0, :6] = torch.tensor(
            [float("nan"), float("inf"), -float("inf"), 0, -100, 100], device="cuda"
        )
        x[1, 288:294] = x[0, :6]
        a = torch.empty((4, 288), device="cuda", dtype=x.dtype)
        b = torch.empty_like(a)
        torch.ops._C.silu_and_mul_with_clamp(a, x, 10, 1, 0)
        liger_ops.silu_and_mul_with_clamp(b, x, 10, 1, 0)
        torch.testing.assert_close(a, b, atol=0.01, rtol=0.01, equal_nan=True)

    def test_embedding_shard_added_vocab(self):
        for dtype in (torch.int32, torch.int64):
            ids = torch.tensor(
                [10, 13, 14, 9, 99, 100, 101, 102, 103, -1], device="cuda", dtype=dtype
            )
            w = torch.randn((9, 5120), device="cuda", dtype=torch.bfloat16)
            a = torch.empty((10, 5120), device="cuda", dtype=w.dtype)
            b = torch.empty_like(a)
            torch.ops._C.vocab_parallel_embedding(a, ids, w, 10, 14, 2, 100, 103)
            liger_ops.vocab_parallel_embedding(b, ids, w, 10, 14, 2, 100, 103)
            torch.testing.assert_close(a, b, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
