# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in CUDA registrations for the 33 audited basic/TopK operator families."""

import collections
from functools import partial

import torch

# Function names refer to the pinned FlagGems public exports. Out variants use
# the same library calculation and preserve the caller's output allocation.
ATEN_IMPLEMENTATIONS = {
    "add.Tensor": "add",
    "add.Scalar": "add",
    "add.out": "add",
    "add.Scalar_out": "add",
    "sub.Tensor": "sub",
    "sub.Scalar": "sub",
    "sub.out": "sub",
    "sub.Scalar_out": "sub",
    "fill_.Scalar": "fill_scalar_",
    "fill_.Tensor": "fill_tensor_",
    "floor_divide": "floor_divide",
    "floor_divide.Scalar": "floor_divide",
    "floor_divide.out": "floor_divide",
    "ge.Tensor": "ge",
    "ge.Scalar": "ge_scalar",
    "ge.Tensor_out": "ge",
    "ge.Scalar_out": "ge_scalar",
    "eq.Tensor": "eq",
    "eq.Scalar": "eq_scalar",
    "eq.Tensor_out": "eq",
    "eq.Scalar_out": "eq_scalar",
    "gt.Tensor": "gt",
    "gt.Scalar": "gt_scalar",
    "gt.Tensor_out": "gt",
    "gt.Scalar_out": "gt_scalar",
    "ne.Tensor": "ne",
    "ne.Scalar": "ne_scalar",
    "ne.Tensor_out": "ne",
    "ne.Scalar_out": "ne_scalar",
    "index.Tensor": "index",
    "index.Tensor_out": "index",
    "argmax": "argmax",
    "argmax.out": "argmax",
    "gather": "gather",
    "gather.out": "gather",
    "zero_": "zero_",
    "max": "max",
    "max.dim": "max_dim",
    "min": "min",
    "min.dim": "min_dim",
    "diff": "diff",
    "diff.out": "diff",
    "sum": "sum",
    "sum.dim_IntList": "sum_dim",
    "sum.out": "sum",
    "sum.IntList_out": "sum_dim",
    "clamp": "clamp",
    "clamp.Tensor": "clamp_tensor",
    "clamp.out": "clamp",
    "clamp.Tensor_out": "clamp_tensor",
    "clamp_": "clamp_",
    "clamp_.Tensor": "clamp_tensor_",
    "div.Tensor": "true_divide",
    "div.Scalar": "true_divide",
    "div.Tensor_mode": "div_mode",
    "div.Scalar_mode": "div_mode",
    "div.out": "true_divide",
    "div.Scalar_out": "true_divide",
    "div.out_mode": "div_mode",
    "div.Scalar_mode_out": "div_mode",
    "index_select": "index_select",
    "index_select.out": "index_select",
    "index_copy_": "index_copy_",
    "any": "any",
    "any.dim": "any_dim",
    "any.dims": "any_dims",
    "all": "all",
    "all.dim": "all_dim",
    "all.dims": "all_dims",
    "__or__.Tensor": "or_tensor",
    "__or__.Scalar": "or_scalar",
    "bitwise_or.Tensor": "bitwise_or_tensor",
    "bitwise_or.Scalar": "bitwise_or_scalar",
    "bitwise_or.Scalar_Tensor": "bitwise_or_scalar_tensor",
    "__and__.Tensor": "and_tensor",
    "__and__.Scalar": "and_scalar",
    "bitwise_and.Tensor": "bitwise_and_tensor",
    "bitwise_and.Scalar": "bitwise_and_scalar",
    "bitwise_and.Scalar_Tensor": "bitwise_and_scalar_tensor",
    "bitwise_not": "bitwise_not",
    "cumsum": "cumsum",
    "cumsum.out": "cumsum",
    "arange": "arange",
    "arange.start": "arange_start",
    "arange.start_step": "arange_start",
    "arange.out": "arange",
    "arange.start_out": "arange_start",
}

_libraries: list[torch.library.Library] = []
_counts: collections.Counter[str] = collections.Counter()
_overloads: collections.Counter[str] = collections.Counter()


def copy_result(value: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    from flag_gems import copy_

    if out.shape != value.shape:
        out.resize_(value.shape)
    copy_(out, value)
    return out


def library_call(function_name: str, *args, out=None, **kwargs):
    import flag_gems

    function = getattr(flag_gems, function_name)
    if function_name in ("add", "sub") and len(args) == 3:
        first, second, alpha = args
        args = (first, second)
        kwargs["alpha"] = alpha
    if function_name.startswith("clamp"):
        kwargs = {
            ({"min": "mini", "max": "maxi"}.get(k, k)): v for k, v in kwargs.items()
        }
    if function_name == "gather":
        return function(*args, out=out, **kwargs)
    if function_name in ("arange", "arange_start") and out is not None:
        kwargs.update(dtype=out.dtype, device=out.device)
    if function_name in ("sum", "sum_dim", "cumsum"):
        input = args[0]
        if (
            not input.is_floating_point()
            and not input.is_complex()
            and kwargs.get("dtype") is None
        ):
            kwargs["dtype"] = torch.int64 if out is None else out.dtype
    result = function(*args, **kwargs)
    return result if out is None else copy_result(result, out)


def topk(input, k, dim=-1, largest=True, sorted=True, *, values=None, indices=None):
    from flag_gems import topk as library_topk

    dim %= input.ndim
    moved = input.movedim(dim, -1).contiguous()
    result, positions = library_topk(moved, k, -1, largest, sorted)
    result = result.movedim(-1, dim)
    positions = positions.movedim(-1, dim)
    if values is not None:
        result = copy_result(result, values)
        positions = copy_result(positions, indices)
    return result, positions


def register(namespace: str, overload: str, function):
    operator = f"{namespace}::{overload.split('.')[0]}"

    def counted(*args, **kwargs):
        _counts[operator] += 1
        _overloads[f"{namespace}::{overload}"] += 1
        return function(*args, **kwargs)

    library = torch.library.Library(namespace, "IMPL", "CUDA")
    library.impl(overload, counted)
    _libraries.append(library)


def install():
    if _libraries:
        return status()
    import flaggems_vllm

    _counts.clear()
    _overloads.clear()
    try:
        for overload, name in ATEN_IMPLEMENTATIONS.items():
            register("aten", overload, partial(library_call, name))
        register("aten", "topk", topk)
        register("aten", "topk.values", topk)
        register("_C", "cooperative_topk", flaggems_vllm.cooperative_topk)
        register("_C", "top_k_per_row_prefill", flaggems_vllm.top_k_per_row_prefill)
    except Exception:
        disable()
        raise
    return status()


def disable():
    while _libraries:
        _libraries.pop()._destroy()


def reset_counts():
    _counts.clear()
    _overloads.clear()


def status():
    return {
        "active": bool(_libraries),
        "operator_families": 33,
        "cuda_registrations": len(_libraries),
        "calls": dict(_counts),
        "overload_calls": dict(_overloads),
        "providers": {"aten": "FlagGems", "_C": "FlagGems-vllm"},
    }
