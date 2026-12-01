# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Process-local full compute profile; all original registrations are reversible."""

import collections
import importlib
import sys

import torch

from . import dense_triton, indexer_triton, liger_mhc, qnorm_cache_triton, sparse_triton

_libraries = []
_patches = []
_counts: collections.Counter[str] = collections.Counter()
_active = False
_source_group: str | None = None


def counted(name, fn):
    def invoke(*a, **kw):
        _counts[name] += 1
        return fn(*a, **kw)

    return invoke


def patch_refs(module_name, name, fn):
    module = importlib.import_module(module_name)
    original = getattr(module, name)
    replacement = counted(name, fn)
    for key, mod in tuple(sys.modules.items()):
        if (
            key.startswith("vllm.")
            and mod is not None
            and mod.__dict__.get(name) is original
        ):
            _patches.append((mod, name, original))
            setattr(mod, name, replacement)


def register(namespace, op, name, fn):
    lib = torch.library.Library(namespace, "IMPL", "CUDA")
    lib.impl(op, counted(name, fn))
    _libraries.append(lib)


def disable():
    global _active, _source_group
    while _patches:
        module, name, original = _patches.pop()
        setattr(module, name, original)
    while _libraries:
        _libraries.pop()._destroy()
    _active = False
    _source_group = None


def install(source_group="full"):
    global _active, _source_group
    if source_group not in ("full", "liger", "flaggems", "vllm", "liger_vllm"):
        raise ValueError(f"Unknown library source group: {source_group}")
    if _active:
        if _source_group != source_group:
            raise ValueError(
                "Disable the active profile before changing its source group"
            )
        return status()
    _counts.clear()
    try:
        if source_group in ("full", "flaggems"):
            register("aten", "mm", "dense_mm", dense_triton.mm)
            register("aten", "mm.out", "dense_mm_out", dense_triton.mm)
            register("aten", "mm.dtype", "dense_mm_dtype", dense_triton.mm_dtype)
            register(
                "aten", "mm.dtype_out", "dense_mm_dtype_out", dense_triton.mm_dtype
            )
            register(
                "aten", "addmm.dtype", "dense_addmm_dtype", dense_triton.addmm_dtype
            )
            register(
                "aten",
                "addmm.dtype_out",
                "dense_addmm_dtype_out",
                dense_triton.addmm_dtype,
            )
            register("aten", "addmm", "dense_addmm", dense_triton.addmm)
            register("aten", "addmm.out", "dense_addmm_out", dense_triton.addmm)
            register(
                "_C",
                "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
                "qnorm_rope_cache",
                qnorm_cache_triton.qnorm_rope_insert,
            )
            patch_refs(
                "vllm.model_executor.kernels.linear.cute_dsl.ll_bf16",
                "ll_bf16_gemm",
                dense_triton.router,
            )
            patch_refs(
                "vllm.utils.deep_gemm", "fp8_fp4_mqa_logits", indexer_triton.dense
            )
        mhc_replacements = (
            [
                ("mhc_pre_delayed_tilelang", liger_mhc.delayed_pre),
                ("mhc_fused_post_pre_delayed_tilelang", liger_mhc.delayed_post_pre),
                ("mhc_pre_tilelang", liger_mhc.pre),
                ("mhc_pre_broadcast_tilelang", liger_mhc.broadcast_pre),
                ("mhc_fused_post_pre_tilelang", liger_mhc.fused_post_pre),
            ]
            if source_group in ("full", "liger", "liger_vllm")
            else []
        )
        for name, fn in mhc_replacements:
            patch_refs("vllm.model_executor.kernels.mhc.tilelang", name, fn)
        if source_group == "full":
            patch_refs(
                "vllm.v1.attention.ops.flashmla",
                "flash_mla_sparse_fwd",
                sparse_triton.prefill,
            )
            patch_refs(
                "vllm.v1.attention.ops.flashmla",
                "flash_mla_with_kvcache",
                sparse_triton.decode,
            )
        if source_group in ("full", "vllm", "liger_vllm"):
            patch_refs(
                "vllm.utils.deep_gemm", "fp8_fp4_paged_mqa_logits", indexer_triton.paged
            )
        indexer_replacements = (
            [
                (
                    "vllm.models.deepseek_v41.common.ops.cache_utils",
                    "dequantize_and_gather_k_cache",
                ),
                (
                    "vllm.models.deepseek_v4.common.ops.cache_utils",
                    "dequantize_and_gather_k_cache",
                ),
                (
                    "vllm.models.deepseek_v4.common.ops.fused_indexer_q",
                    "fused_indexer_q_rope_quant",
                ),
            ]
            if source_group in ("full", "vllm", "liger_vllm")
            else []
        )
        for module_name, fn_name in indexer_replacements:
            module = importlib.import_module(module_name)
            _patches.append((module, "has_cutedsl", module.has_cutedsl))
            vars(module)["has_cutedsl"] = lambda: False
            patch_refs(module_name, fn_name, getattr(module, fn_name))
        _active = True
        _source_group = source_group
    except Exception:
        disable()
        raise
    return status()


def reset_counts():
    _counts.clear()


def status():
    backends = {
        "vllm": {
            "paged_indexer": "vLLM original Triton paged FP8 logits",
            "dequantize_and_gather_k_cache": "vLLM original Triton FP8 cache gather",
            "fused_indexer_q_rope_quant": "vLLM original Triton fused RoPE and quant",
        },
        "vllm_additional": {
            "mxfp4_moe": "vLLM OAI Triton unfused W4A16 (engine selection)",
            "mxfp8_linear": "triton_kernels.matmul_ogs packed MXFP8 W8A16",
            "sparse_mla": "vLLM original Triton sparse attention + FP8 gather",
        },
        "liger": {"mhc": "Liger Triton components + native rounding adapter"},
        "flaggems": {
            "dense_gemm": "FlagGems mm_out, preserving output dtype",
            "bmm": "FlagGems bmm_out",
            "dense_indexer": "FlagGems fp8_fp4_mqa_logits",
            "query_rope_cache": "FlagGems RoPE + vLLM cache, original QNorm flags",
        },
    }
    selected_groups: tuple[str, ...]
    if _source_group is None:
        selected_groups = ()
    elif _source_group == "full":
        selected_groups = tuple(backends)
    elif _source_group == "liger_vllm":
        selected_groups = ("liger", "vllm")
    else:
        selected_groups = (_source_group,)
    selected = {
        name: backend
        for group in selected_groups
        for name, backend in backends[group].items()
    }
    return {
        "active": _active,
        "source_group": _source_group,
        "calls": dict(_counts),
        "torch_registrations": len(_libraries),
        "patched_references": len(_patches),
        "core_backends": selected,
    }
