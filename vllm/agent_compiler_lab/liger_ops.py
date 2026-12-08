# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""vLLM out adapters calling unmodified Liger-Kernel Triton library code.

Library: https://github.com/linkedin/Liger-Kernel (BSD-2-Clause).
Pinned source and upstream notices are retained under third_party/Liger-Kernel.
Adapters authored in agent-compiler-lab; no upstream kernel is copied here.
"""

from importlib.metadata import version

import torch


def rms_norm(result, input, weight, epsilon):
    from liger_kernel.ops.rms_norm import _rms_norm_forward_kernel
    from liger_kernel.ops.utils import calculate_settings

    # Call the unmodified library Triton kernel with the caller-owned buffer.
    # This preserves the FP32 Gemma-mode multiply with offset=0 and avoids a
    # training forward's output allocation/copy and autograd state.
    rows, cols = input.shape
    block, warps = calculate_settings(cols)
    rstd = torch.empty((rows,), device=input.device, dtype=torch.float32)
    _rms_norm_forward_kernel[(rows,)](
        result,
        result.stride(0),
        input,
        input.stride(0),
        weight,
        weight.stride(0) if weight is not None else 0,
        rstd,
        1,
        cols,
        epsilon,
        0.0,
        1,
        elementwise_affine=weight is not None,
        BLOCK_SIZE=block,
        num_warps=warps,
    )


def provenance():
    import liger_kernel.ops.rms_norm as module

    return {
        "package": "liger_kernel",
        "version": version("liger_kernel"),
        "source_file": module.__file__,
        "backend": "Triton",
        "rms_norm": "liger_kernel.ops.rms_norm._rms_norm_forward_kernel",
        "swiglu": "liger_kernel.ops.swiglu._swiglu_forward_kernel",
        "embedding": "liger_kernel.ops.experimental.embedding.embedding_forward_kernel",
        "mhc_post": "liger_kernel.ops.mhc.mhc_post_res_fwd",
        "casting_mode": "gemma",
        "offset": 0.0,
        "output_contract": (
            "RMSNorm/SwiGLU/Embedding library kernel writes "
            "caller buffer; mHC public forward out parameter"
        ),
    }


def silu_and_mul_with_clamp(result, input, limit, alpha=1.0, beta=0.0):
    from liger_kernel.ops.swiglu import _swiglu_forward_kernel
    from liger_kernel.ops.utils import calculate_settings

    if alpha != 1.0 or beta != 0.0:
        raise ValueError(
            "Liger clamp adapter supports the captured alpha=1, beta=0 contract"
        )
    gate, up = input.chunk(2, dim=-1)
    bound = torch.full((), limit, device=input.device, dtype=input.dtype)
    # fmin/fmax preserve CUDA's nonfinite clamp behavior. These small ATen ops
    # surround the actual library Triton SwiGLU, which retains BF16 rounding.
    gate = torch.fmin(gate, bound)
    up = torch.fmax(torch.fmin(up, bound), -bound)
    rows, cols = result.shape
    block, warps = calculate_settings(cols)
    _swiglu_forward_kernel[(rows,)](
        gate, up, result, cols, 1.0, cols, BLOCK_SIZE=block, num_warps=warps
    )


def vocab_parallel_embedding(
    result, input, weight, org_start, org_end, padding, added_start, added_end
):
    import triton
    from liger_kernel.ops.experimental.embedding import embedding_forward_kernel

    original = (input >= org_start) & (input < org_end)
    added = (input >= added_start) & (input < added_end)
    local = torch.where(
        original,
        input - org_start,
        input - added_start + (org_end - org_start) + padding,
    )
    valid = original | added
    local = torch.where(valid, local, 0).contiguous()
    dim = weight.shape[1]
    block_m, block_n = 128, min(128, triton.next_power_of_2(dim))
    embedding_forward_kernel[
        (triton.cdiv(input.numel(), block_m), triton.cdiv(dim, block_n))
    ](
        weight,
        local,
        result,
        input.numel(),
        embedding_dim=dim,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
    )
    result.masked_fill_(~valid.unsqueeze(-1), 0)


def mhc_post(x, residual, post_layer_mix, comb_res_mix):
    from .liger_mhc import stabilize_row_specialization

    stabilize_row_specialization()
    from liger_kernel.ops.mhc import mhc_post_res_fwd

    out = torch.empty_like(residual)
    # vLLM stores A[input_stream, output_stream]; Liger expects A[output,input].
    matrix = comb_res_mix.transpose(-1, -2).contiguous()
    return mhc_post_res_fwd(
        residual, x, post_layer_mix.squeeze(-1).contiguous(), matrix, out=out
    )
