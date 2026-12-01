# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Per-process opt-in CUDA dispatch; never edits the installed vLLM package."""

import collections
import contextlib
import os
import sys
from types import ModuleType
from typing import Any

import torch

from . import triton_ops

IMPLEMENTATIONS = {
    "silu_clamp": ("_C", "silu_and_mul_with_clamp", triton_ops.silu_and_mul_with_clamp),
    "rms_norm": ("_C", "rms_norm", triton_ops.rms_norm),
    "embedding": (
        "_C",
        "vocab_parallel_embedding",
        triton_ops.vocab_parallel_embedding,
    ),
    "bmm": ("aten", "bmm.out", triton_ops.bmm_out),
}
LIBRARY_IMPLEMENTATIONS = {
    "rms_norm": ("vllm.agent_compiler_lab.liger_ops", "rms_norm"),
    "silu_clamp": ("vllm.agent_compiler_lab.liger_ops", "silu_and_mul_with_clamp"),
    "embedding": ("vllm.agent_compiler_lab.liger_ops", "vocab_parallel_embedding"),
    "mhc_post": ("vllm.agent_compiler_lab.liger_ops", "mhc_post"),
}
# Library-only additions keep the prior project implementation set unchanged.
GEMS_IMPLEMENTATIONS = {"bmm": ("vllm.agent_compiler_lab.library_ops", "bmm_out")}
LIBRARY_OPERATORS = {"mhc_post": ("vllm", "mhc_post_tilelang")}
_libraries: list[torch.library.Library] = []
_python_patches: list[tuple[ModuleType, Any]] = []
_providers: dict[str, str] = {}
_enabled: tuple[str, ...] = ()
_counts: collections.Counter[str] = collections.Counter()


def _counted(name, implementation):
    def invoke(*args, **kwargs):
        _counts[name] += 1
        return implementation(*args, **kwargs)

    return invoke


def disable():
    """Destroy only this module's registrations, restoring previous CUDA kernels."""
    global _enabled
    while _python_patches:
        module, original = _python_patches.pop()
        vars(module)["mhc_post_tilelang"] = original
    while _libraries:
        _libraries.pop()._destroy()
    _enabled = ()


def enable(names, provider=None):
    global _enabled, _providers
    provider = provider or os.environ.get("AGENT_COMPILER_PROVIDER", "preferred")
    if provider not in ("preferred", "project", "liger"):
        raise ValueError(f"Unknown implementation provider: {provider}")
    names = tuple(names)
    unknown = set(names) - (IMPLEMENTATIONS.keys() | LIBRARY_OPERATORS.keys())
    if unknown:
        raise ValueError(f"Unknown replacement operators: {sorted(unknown)}")
    disable()
    _counts.clear()
    _providers = {}
    if provider == "liger" and set(names) - LIBRARY_IMPLEMENTATIONS.keys():
        raise ValueError(
            "Liger has no compatible adapter for: "
            + str(sorted(set(names) - LIBRARY_IMPLEMENTATIONS.keys()))
        )
    try:
        for name in names:
            if name in LIBRARY_OPERATORS:
                if provider == "project":
                    raise ValueError(f"No project implementation for {name}")
                namespace, operator = LIBRARY_OPERATORS[name]
                implementation = None
            else:
                namespace, operator, implementation = IMPLEMENTATIONS[name]
            if provider == "preferred" and name in GEMS_IMPLEMENTATIONS:
                import importlib

                module_path, attribute = GEMS_IMPLEMENTATIONS[name]
                implementation = getattr(
                    importlib.import_module(module_path), attribute
                )
                _providers[name] = "flag_gems"
            elif provider != "project" and name in LIBRARY_IMPLEMENTATIONS:
                import importlib

                module_path, attribute = LIBRARY_IMPLEMENTATIONS[name]
                implementation = getattr(
                    importlib.import_module(module_path), attribute
                )
                _providers[name] = "liger"
            else:
                _providers[name] = "project"
            library = torch.library.Library(namespace, "IMPL", "CUDA")
            library.impl(operator, _counted(name, implementation))
            _libraries.append(library)
            if name == "mhc_post":
                from vllm.model_executor.kernels.mhc.tilelang import mhc_post_tilelang

                # DeepSeek imports this Python function directly. Route those
                # process-local references through the registered torch op.
                for module_name, module in tuple(sys.modules.items()):
                    if (
                        module_name.startswith("vllm.")
                        and module is not None
                        and module.__dict__.get("mhc_post_tilelang")
                        is mhc_post_tilelang
                    ):
                        _python_patches.append((module, mhc_post_tilelang))
                        vars(module)["mhc_post_tilelang"] = (
                            torch.ops.vllm.mhc_post_tilelang.default
                        )
        _enabled = names
    except Exception:
        disable()
        raise
    return status()


def status():
    return {
        "enabled": list(_enabled),
        "calls": dict(_counts),
        "providers": {name: _providers[name] for name in _enabled},
    }


def reset_counts():
    _counts.clear()


@contextlib.contextmanager
def replacements(names):
    enable(names)
    try:
        yield
    finally:
        disable()


def configure_worker(worker, names):
    return {"rank": worker.rank, **enable(names)}


def worker_status(worker):
    return {"rank": worker.rank, **status()}
