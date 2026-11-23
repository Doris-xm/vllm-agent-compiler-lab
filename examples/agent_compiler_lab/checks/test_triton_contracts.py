# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Boundary semantics and process-local dispatch tests beyond random shape replay."""

import unittest

import torch

from vllm.agent_compiler_lab import dispatch, triton_ops


class TritonContracts(unittest.TestCase):
    def tearDown(self):
        dispatch.disable()

    def test_silu_clamp_rounding_and_nonfinite(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            x = torch.randn((4, 576), device="cuda", dtype=dtype) * 20
            x[0, :6] = torch.tensor(
                [float("nan"), float("inf"), -float("inf"), 0, -100, 100],
                device="cuda",
                dtype=dtype,
            )
            x[1, 288:294] = x[0, :6]
            for limit, alpha, beta in (
                (10, 1, 0),
                (10, 1.702, 1),
                (0, 1, 0),
                (-2, 1, 0),
            ):
                native = torch.empty((4, 288), device="cuda", dtype=dtype)
                candidate = torch.empty_like(native)
                torch.ops._C.silu_and_mul_with_clamp(native, x, limit, alpha, beta)
                triton_ops.silu_and_mul_with_clamp(candidate, x, limit, alpha, beta)
                torch.testing.assert_close(
                    candidate,
                    native,
                    atol=1e-2 if dtype == torch.bfloat16 else 1e-4,
                    rtol=1e-2 if dtype == torch.bfloat16 else 1e-3,
                    equal_nan=True,
                )

    def test_rms_zero_small_epsilon_optional_weight(self):
        for scale in (0, 1e-10, 1):
            x = torch.randn((3, 5120), device="cuda", dtype=torch.bfloat16) * scale
            for weight in (None, torch.randn((5120,), device="cuda", dtype=x.dtype)):
                native, candidate = torch.empty_like(x), torch.empty_like(x)
                torch.ops._C.rms_norm(native, x, weight, 1e-20)
                triton_ops.rms_norm(candidate, x, weight, 1e-20)
                torch.testing.assert_close(candidate, native, rtol=1e-2, atol=1e-2)

    def test_embedding_added_vocab_padding_and_invalid_ids(self):
        for dtype in (torch.int32, torch.int64):
            ids = torch.tensor(
                [10, 13, 14, 9, 99, 100, 101, 102, 103, -1], device="cuda", dtype=dtype
            )
            weight = torch.randn((9, 5120), device="cuda", dtype=torch.bfloat16)
            native = torch.empty((10, 5120), device="cuda", dtype=weight.dtype)
            candidate = torch.empty_like(native)
            torch.ops._C.vocab_parallel_embedding(
                native, ids, weight, 10, 14, 2, 100, 103
            )
            triton_ops.vocab_parallel_embedding(
                candidate, ids, weight, 10, 14, 2, 100, 103
            )
            torch.testing.assert_close(candidate, native, rtol=0, atol=0)
            expected = torch.zeros_like(native)
            expected[[0, 1, 5, 6, 7]] = weight[[0, 3, 6, 7, 8]]
            torch.testing.assert_close(candidate, expected, rtol=0, atol=0)

    def test_cached_launch_uses_current_pointers_and_stream(self):
        pending = []
        for _ in range(4):
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                x = torch.randn((128, 576), device="cuda", dtype=torch.bfloat16)
                native = torch.empty((128, 288), device="cuda", dtype=x.dtype)
                candidate = torch.empty_like(native)
                torch.ops._C.silu_and_mul_with_clamp(native, x, 10, 1, 0)
                triton_ops.silu_and_mul_with_clamp(candidate, x, 10)
                pending.append((stream, x, candidate, native))
        for stream, x, candidate, native in pending:
            stream.synchronize()
            torch.testing.assert_close(candidate, native, rtol=1e-2, atol=1e-2)

    def test_combined_dispatch_and_restore(self):
        dispatch.enable(list(dispatch.IMPLEMENTATIONS))
        x = torch.randn((1, 576), device="cuda", dtype=torch.bfloat16)
        y = torch.empty((1, 288), device="cuda", dtype=x.dtype)
        torch.ops._C.silu_and_mul_with_clamp(y, x, 10, 1, 0)
        rms_x = torch.randn((1, 5120), device="cuda", dtype=x.dtype)
        rms_y = torch.empty_like(rms_x)
        torch.ops._C.rms_norm(rms_y, rms_x, None, 1e-20)
        ids = torch.tensor([0], device="cuda", dtype=torch.int32)
        torch.ops._C.vocab_parallel_embedding(rms_y, ids, rms_x, 0, 1, 0, 1, 1)
        a = torch.randn((1, 1, 4096), device="cuda", dtype=x.dtype)
        b = torch.randn((1, 1024, 4096), device="cuda", dtype=x.dtype).transpose(1, 2)
        c = torch.empty((1, 1, 1024), device="cuda", dtype=x.dtype)
        returned = torch.bmm(a, b, out=c)
        self.assertEqual(returned.data_ptr(), c.data_ptr())
        self.assertEqual(
            dispatch.status()["calls"], dict.fromkeys(dispatch.IMPLEMENTATIONS, 1)
        )
        dispatch.disable()
        previous = dispatch.status()["calls"].copy()
        torch.ops._C.silu_and_mul_with_clamp(y, x, 10, 1, 0)
        self.assertEqual(previous, dispatch.status()["calls"])
        torch.accelerator.synchronize()


if __name__ == "__main__":
    unittest.main(verbosity=2)
