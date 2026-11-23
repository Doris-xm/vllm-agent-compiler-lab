# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Select the original engine or the experimental Triton compute profile."""

from typing import Literal


def engine_kwargs(backend: Literal["native", "triton"] = "native") -> dict:
    """Build optional `LLM` arguments for a selected compute backend.

    `native` preserves the caller's original engine configuration. `triton`
    selects the eager worker validated on H20 with DeepSeek V4.1 Flash,
    packed MXFP8 projections and MXFP4 experts. The original checkpoint
    quantization and activation types are preserved.

    Args:
        backend: Compute profile to enable in the new engine.

    Returns:
        Fresh keyword arguments to merge into the `LLM` configuration.

    Raises:
        ValueError: If the backend name is unsupported.

    """
    if backend == "native":
        return {}
    if backend != "triton":
        raise ValueError(f"Unknown agent compiler backend: {backend}")
    return {
        "worker_cls": "vllm.agent_compiler_lab.full_worker.FullTritonWorker",
        "worker_extension_cls": (
            "vllm.agent_compiler_lab.worker_extension.TritonWorkerExtension"
        ),
        "enforce_eager": True,
        "kernel_config": {
            "moe_backend": "triton_unfused",
            "linear_backend": "triton",
            "linear_backend_per_quant": {"mxfp8": "triton"},
            "enable_cutedsl_warmup": False,
            "enable_jit_warmup": False,
        },
    }
