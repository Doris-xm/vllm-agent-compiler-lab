# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""MXFP8 W8A16 GEMM with in-tile UE8M0 dequantization on Hopper.

Uses vLLM's public linear-kernel registration and its original checkpoint
layout: [N,K] FP8 E4M3 plus [N,K/32] E8M0 scales. No BF16 weight expansion.
"""

import torch
from torch.nn.parameter import Parameter

from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import Mxfp8LinearKernel
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["M"])
def _gemm(
    A,
    W,
    S,
    OUT,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SS: tl.constexpr,
    BM: tl.constexpr = 16,
    BN: tl.constexpr = 64,
    BK: tl.constexpr = 64,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for step in range(tl.cdiv(K, BK)):
        k = step * BK + kk
        a = tl.load(
            A + m[:, None] * K + k[None, :], (m[:, None] < M) & (k[None, :] < K), 0
        )
        w = tl.load(
            W + n[None, :] * K + k[:, None], (n[None, :] < N) & (k[:, None] < K), 0.0
        ).to(tl.float32)
        e = tl.load(
            S + n[None, :] * SS + k[:, None] // 32,
            (n[None, :] < N) & (k[:, None] < K),
            127,
        ).to(tl.int32)
        scale = tl.where(e == 0, 0x00400000, e << 23).to(tl.float32, bitcast=True)
        scale = tl.where(e == 255, float("nan"), scale)
        b = (w * scale).to(a.dtype)
        acc += tl.dot(a, b)
    tl.store(
        OUT + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N)
    )


class LabMxfp8TritonLinearKernel(Mxfp8LinearKernel):
    supports_pre_processed_weights = True

    @classmethod
    def is_supported(cls, compute_capability=None):
        from vllm.platforms import current_platform

        return (
            current_platform.is_cuda() and current_platform.has_device_capability(90),
            None,
        )

    @classmethod
    def can_implement(cls, c):
        return (
            c.bmm_batch_size is None,
            "Grouped projection uses the existing BMM path",
        )

    def process_weights_after_loading(self, layer):
        n, k = layer.weight.shape
        if layer.weight.dtype != torch.float8_e4m3fn:
            raise ValueError("Expected E4M3 checkpoint weight")
        scale = layer.weight_scale.data[:n, : k // 32].contiguous()
        if scale.shape != (n, k // 32):
            raise ValueError(
                f"MXFP8 scale shape {scale.shape}, expected {(n, k // 32)}"
            )
        if scale.dtype not in (torch.uint8, torch.float8_e8m0fnu):
            raise ValueError("Expected UE8M0 checkpoint scale")
        layer.weight = Parameter(layer.weight.data.contiguous(), requires_grad=False)
        layer.weight_scale = Parameter(scale, requires_grad=False)

    def apply_weights(self, layer, x, bias=None):
        from . import full_profile

        full_profile._counts["mxfp8_linear"] += 1
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        n, k = layer.weight.shape
        m = flat.shape[0]
        out = torch.empty((m, n), device=x.device, dtype=x.dtype)
        _gemm[(triton.cdiv(m, 16), triton.cdiv(n, 64))](
            flat,
            layer.weight,
            layer.weight_scale.view(torch.uint8),
            out,
            m,
            n,
            k,
            layer.weight_scale.stride(0),
            num_warps=4,
            num_stages=3,
        )
        if bias is not None:
            out = out + bias
        return out.view(*shape[:-1], n)


def register():
    from vllm.model_executor.kernels import linear
    from vllm.platforms import current_platform

    if LabMxfp8TritonLinearKernel not in linear._LINEAR_BACKEND_KERNEL_MAP["triton"]:
        linear.register_linear_kernel(
            LabMxfp8TritonLinearKernel, current_platform._enum, kernel_type="mxfp8"
        )
        linear._LINEAR_BACKEND_KERNEL_MAP["triton"].add(LabMxfp8TritonLinearKernel)
