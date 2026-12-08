# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""MXFP8 W8A16 adapter for the pinned triton_kernels matmul_ogs library.

Uses vLLM's public linear-kernel registration and its original checkpoint
layout: [N,K] FP8 E4M3 plus [N,K/32] E8M0 scales. No BF16 weight expansion.
"""

import torch
from torch.nn.parameter import Parameter

from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import Mxfp8LinearKernel


class LabMxfp8TritonLinearKernel(Mxfp8LinearKernel):
    supports_pre_processed_weights = True

    @classmethod
    def is_supported(cls, compute_capability=None):
        from vllm.platforms import current_platform
        from vllm.utils.import_utils import has_triton_kernels

        return (
            current_platform.is_cuda()
            and current_platform.has_device_capability(90)
            and has_triton_kernels(),
            None,
        )

    @classmethod
    def can_implement(cls, c):
        return (
            c.bmm_batch_size is None,
            "Grouped projection uses the existing BMM path",
        )

    def process_weights_after_loading(self, layer):
        from vllm.utils.import_utils import has_triton_kernels

        if not has_triton_kernels():
            raise RuntimeError("MXFP8 library profile requires triton_kernels")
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
        layer.__dict__.pop("agent_compiler_mxfp8_cache", None)

    def apply_weights(self, layer, x, bias=None):
        from . import full_profile

        full_profile._counts["mxfp8_linear"] += 1
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        weight, scale = layer.weight, layer.weight_scale
        n, k = weight.shape
        m = flat.shape[0]
        out = torch.empty((m, n), device=x.device, dtype=x.dtype)
        from triton_kernels.matmul_ogs import PrecisionConfig, matmul_ogs
        from triton_kernels.matmul_ogs_details import opt_flags
        from triton_kernels.tensor import wrap_torch_tensor

        key = (
            weight.data_ptr(),
            scale.data_ptr(),
            tuple(weight.shape),
            tuple(scale.shape),
            weight.stride(),
            scale.stride(),
            weight.dtype,
            scale.dtype,
            weight.device,
        )
        cached = layer.__dict__.get("agent_compiler_mxfp8_cache")
        if cached is None or cached["key"] != key:
            cached = {
                "key": key,
                "weight": wrap_torch_tensor(weight.t()),
                "scale": wrap_torch_tensor(scale.view(torch.uint8).t()),
                "precisions": {},
            }
            layer.agent_compiler_mxfp8_cache = cached
        if x.dtype not in cached["precisions"]:
            cached["precisions"][x.dtype] = PrecisionConfig(
                weight_scale=cached["scale"], out_dtype=x.dtype
            )

        # Hopper emulates MXFP and the library requires its non-persistent path.
        previous_constraints = opt_flags._opt_flags_constraints.copy()
        opt_flags.update_opt_flags_constraints({"is_persistent": False})
        try:
            matmul_ogs(
                flat,
                cached["weight"],
                None,
                precision_config=cached["precisions"][x.dtype],
                y=out.unsqueeze(0),
            )
        finally:
            opt_flags.reset_opt_flags_constraints()
            opt_flags.update_opt_flags_constraints(previous_constraints)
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
