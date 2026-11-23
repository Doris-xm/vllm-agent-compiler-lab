# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Stride-aware Triton dense projection used by the full replacement profile."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["M"])
def _mm(
    A,
    B,
    C,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    AS0: tl.constexpr,
    AS1: tl.constexpr,
    BS0: tl.constexpr,
    BS1: tl.constexpr,
    CS0: tl.constexpr,
    CS1: tl.constexpr,
    FP32: tl.constexpr,
    BM: tl.constexpr = 32,
    BN: tl.constexpr = 64,
    BK: tl.constexpr = 64,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    r = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(tl.cdiv(K, BK)):
        k = i * BK + r
        a = tl.load(
            A + m[:, None] * AS0 + k[None, :] * AS1,
            (m[:, None] < M) & (k[None, :] < K),
            0,
        )
        b = tl.load(
            B + k[:, None] * BS0 + n[None, :] * BS1,
            (k[:, None] < K) & (n[None, :] < N),
            0,
        )
        acc += tl.dot(a, b, input_precision="tf32x3")
    tl.store(
        C + m[:, None] * CS0 + n[None, :] * CS1,
        acc,
        (m[:, None] < M) & (n[None, :] < N),
    )


def mm(a, b, *, out=None, output_dtype=None):
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("matrix dimensions disagree")
    if a.dtype != b.dtype or a.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        raise ValueError("dense profile expects same floating dtype")
    m, k = a.shape
    n = b.shape[1]
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=output_dtype or a.dtype)
    if out.shape != (m, n):
        raise ValueError("output dimensions disagree")
    if m and n:
        _mm[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
            a,
            b,
            out,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            *out.stride(),
            a.dtype == torch.float32,
            num_warps=4,
            num_stages=3,
        )
    return out


def addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None):
    product = mm(mat1, mat2)
    result = product * alpha if alpha != 1 else product
    if beta != 0:
        result = result + input * beta
    if out is None:
        return result
    out.copy_(result)
    return out


def router(hidden_states, router_weight, output_dtype=torch.float32):
    return mm(hidden_states, router_weight.t(), output_dtype=output_dtype)


def mm_dtype(a, b, out_dtype, *, out=None):
    if out is not None and out.dtype != out_dtype:
        raise ValueError("out buffer dtype disagrees with explicit out_dtype")
    return mm(a, b, out=out, output_dtype=out_dtype)


def addmm_dtype(input, mat1, mat2, out_dtype, *, beta=1, alpha=1, out=None):
    result = mm(mat1, mat2, output_dtype=torch.float32)
    if alpha != 1:
        result = result * alpha
    if beta != 0:
        result = result + input.float() * beta
    result = result.to(out_dtype)
    if out is None:
        return result
    if out.dtype != out_dtype:
        raise ValueError("out buffer dtype disagrees with explicit out_dtype")
    out.copy_(result)
    return out
