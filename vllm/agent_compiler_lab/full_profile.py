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
    global _active
    while _patches:
        module, name, original = _patches.pop()
        setattr(module, name, original)
    while _libraries:
        _libraries.pop()._destroy()
    _active = False


def install():
    global _active
    if _active:
        return status()
    _counts.clear()
    try:
        register("aten", "mm", "dense_mm", dense_triton.mm)
        register("aten", "mm.out", "dense_mm_out", dense_triton.mm)
        register("aten", "mm.dtype", "dense_mm_dtype", dense_triton.mm_dtype)
        register("aten", "mm.dtype_out", "dense_mm_dtype_out", dense_triton.mm_dtype)
        register("aten", "addmm.dtype", "dense_addmm_dtype", dense_triton.addmm_dtype)
        register(
            "aten", "addmm.dtype_out", "dense_addmm_dtype_out", dense_triton.addmm_dtype
        )
        register("aten", "addmm", "dense_addmm", dense_triton.addmm)
        register("aten", "addmm.out", "dense_addmm_out", dense_triton.addmm)
        register(
            "_C",
            "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
            "qnorm_rope_cache",
            qnorm_cache_triton.qnorm_rope_insert,
        )
        for name, fn in [
            ("mhc_pre_delayed_tilelang", liger_mhc.delayed_pre),
            ("mhc_fused_post_pre_delayed_tilelang", liger_mhc.delayed_post_pre),
            ("mhc_pre_tilelang", liger_mhc.pre),
            ("mhc_pre_broadcast_tilelang", liger_mhc.broadcast_pre),
            ("mhc_fused_post_pre_tilelang", liger_mhc.fused_post_pre),
        ]:
            patch_refs("vllm.model_executor.kernels.mhc.tilelang", name, fn)
        patch_refs(
            "vllm.model_executor.kernels.linear.cute_dsl.ll_bf16",
            "ll_bf16_gemm",
            dense_triton.router,
        )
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
        patch_refs("vllm.utils.deep_gemm", "fp8_fp4_mqa_logits", indexer_triton.dense)
        patch_refs(
            "vllm.utils.deep_gemm", "fp8_fp4_paged_mqa_logits", indexer_triton.paged
        )
        for module_name, fn_name in [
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
        ]:
            module = importlib.import_module(module_name)
            _patches.append((module, "has_cutedsl", module.has_cutedsl))
            vars(module)["has_cutedsl"] = lambda: False
            patch_refs(module_name, fn_name, getattr(module, fn_name))
        _active = True
    except Exception:
        disable()
        raise
    return status()


def reset_counts():
    _counts.clear()


def status():
    return {
        "active": _active,
        "calls": dict(_counts),
        "torch_registrations": len(_libraries),
        "patched_references": len(_patches),
        "core_backends": {
            "mxfp4_moe": "vLLM OAI Triton unfused W4A16 (engine selection)",
            "mxfp8_linear": "triton_kernels.matmul_ogs packed MXFP8 W8A16",
            "mhc": "Liger Triton components + native rounding adapter",
            "dense_gemm": "FlagGems mm_out, preserving output dtype",
            "bmm": "FlagGems bmm_out",
            "dense_indexer": "FlagGems fp8_fp4_mqa_logits",
            "sparse_mla": (
                "vLLM original Triton sparse attention + sink adapter and FP8 gather"
            ),
            "query_rope_cache": (
                "FlagGems RoPE and vLLM cache; optional Liger RMSNorm "
                "follows the original op flags"
            ),
            "indexer_rope_gather": "vLLM original Triton implementations",
        },
    }
