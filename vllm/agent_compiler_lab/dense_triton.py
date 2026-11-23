# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""FlagGems GEMM adapters preserving vLLM output buffers and explicit dtypes."""

import torch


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
        from flag_gems import mm_out

        mm_out(a, b, out=out)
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
