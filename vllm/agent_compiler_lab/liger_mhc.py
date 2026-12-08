# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""DeepSeek V4 mHC blocks assembled from unmodified Liger Triton components.

Upstream library: linkedin/Liger-Kernel, BSD-2-Clause; original source retained.
Normalization adapter preserves vLLM's FP32 variance / BF16 activation boundary.
"""

import functools
import types

import torch

from vllm.triton_utils import tl, triton


@functools.cache
def stabilize_row_specialization():
    """Keep Liger's mHC kernel bodies while making scheduler row counts runtime."""
    import liger_kernel.ops.mhc as library

    for name in (
        "_mhc_split_sinkhorn_fwd_kernel",
        "_mhc_pre_fwd_kernel",
        "_mhc_post_res_fwd_kernel",
    ):
        kernel = getattr(library, name)
        function = kernel.fn
        runtime_function = types.FunctionType(
            function.__code__,
            function.__globals__,
            function.__name__,
            function.__defaults__,
            function.__closure__,
        )
        runtime_function.__module__ = function.__module__
        runtime_function.__qualname__ = function.__qualname__
        runtime_function.__kwdefaults__ = function.__kwdefaults__
        runtime_function.__annotations__ = dict(function.__annotations__)
        runtime_function.__annotations__["N"] = int
        runtime_kernel = triton.jit(runtime_function, do_not_specialize=["N"])
        assert not next(p for p in runtime_kernel.params if p.name == "N").is_constexpr
        setattr(library, name, runtime_kernel)


@triton.jit
def _native_collapse_norm(
    X, W, Y, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * D + col, col < D, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    # vLLM computes variance before the collapse is rounded to BF16, then
    # normalizes the rounded activation (tilelang_kernels.py, pass 1/pass 2).
    rounded = x.to(tl.bfloat16).to(tl.float32)
    w = tl.load(W + col, col < D, 0).to(tl.float32)
    tl.store(Y + row * D + col, rounded * inv * w, col < D)


def _coefficients(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    pre_eps,
    sinkhorn_eps,
    post_mult,
    repeat,
    projection_input=None,
):
    stabilize_row_specialization()
    from liger_kernel.ops.mhc import _mhc_mm_norm_fwd_kernel, mhc_split_sinkhorn_fwd

    n, hc, hidden = residual.shape
    x = residual.view(n, hc * hidden) if projection_input is None else projection_input
    real_rows = n
    # The upstream kernel specializes N. Scheduler-generated sizes such as
    # 131/515 otherwise compile the unrolled projection during measurements.
    # Bucket the independent rows; zero padding never changes a real row.
    bucket = max(16, triton.next_power_of_2(n))
    if bucket != n:
        padded = torch.zeros((bucket, x.shape[1]), device=x.device, dtype=x.dtype)
        padded[:n].copy_(x)
        x = padded
    n = bucket
    phi = fn.t()
    mix = torch.empty((n, fn.shape[0]), device=x.device, dtype=torch.float32)
    inv = torch.empty((n,), device=x.device, dtype=torch.float32)
    bn, bk, bm = 16, 256, 32
    _mhc_mm_norm_fwd_kernel[(triton.cdiv(n, bn), triton.cdiv(fn.shape[0], bm))](
        x,
        phi,
        mix,
        inv,
        N=n,
        K=x.shape[1],
        M=fn.shape[0],
        stride_xn=x.stride(0),
        stride_xk=x.stride(1),
        stride_phik=phi.stride(0),
        stride_phim=phi.stride(1),
        stride_mn=mix.stride(0),
        stride_mm=1,
        eps=rms_eps,
        BLOCK_N=bn,
        BLOCK_K=bk,
        BLOCK_M=bm,
        CAST_FP32=True,
        num_warps=4,
        default_dot_input_precision="tf32x3",
    )
    return mhc_split_sinkhorn_fwd(
        mix[:real_rows],
        hc_base,
        hc_scale[0:1],
        hc_scale[1:2],
        hc_scale[2:3],
        tmax=repeat,
        pre_eps=pre_eps,
        sinkhorn_eps=sinkhorn_eps,
        post_mult=post_mult,
    )


def pre(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    n_splits=1,
    norm_weight=None,
    norm_eps=1e-6,
):
    from liger_kernel.ops.mhc import mhc_pre_fwd

    shape = residual.shape[:-2]
    hc, hidden = residual.shape[-2:]
    flat = residual.view(-1, hc, hidden)
    hp, hpost, hres = _coefficients(
        flat,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    # Keep the unrounded FP32 collapse for the native variance calculation.
    collapse = mhc_pre_fwd(flat, hp)
    out = torch.empty(
        (flat.shape[0], hidden), device=residual.device, dtype=residual.dtype
    )
    if norm_weight is None:
        out.copy_(collapse)
    else:
        _native_collapse_norm[(flat.shape[0],)](
            collapse,
            norm_weight,
            out,
            hidden,
            norm_eps,
            triton.next_power_of_2(hidden),
            num_warps=8,
            enable_fp_fusion=False,
        )
    # Liger stores the coefficients in the same row-major order as vLLM's
    # comb_mix; the post adapter handles Liger's post-mixing orientation.
    return (
        hpost.view(*shape, hc, 1),
        hres.view(*shape, hc, hc),
        out.view(*shape, hidden),
    )


def fused_post_pre(
    x,
    residual,
    post_layer_mix,
    comb_res_mix,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    n_splits=1,
    tile_n=1,
    norm_weight=None,
    norm_eps=1e-6,
):
    from .liger_ops import mhc_post

    shape = residual.shape
    flat = residual.view(-1, *shape[-2:])
    cur = mhc_post(
        x.view(-1, shape[-1]),
        flat,
        post_layer_mix.view(flat.shape[0], shape[-2], 1),
        comb_res_mix.view(flat.shape[0], shape[-2], shape[-2]),
    ).view(shape)
    return (
        cur,
        *pre(
            cur,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            n_splits,
            norm_weight,
            norm_eps,
        ),
    )


def broadcast_pre(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    n_splits=1,
    norm_weight=None,
    norm_eps=1e-6,
    fn_broadcast=None,
):
    hc = fn.shape[1] // residual.shape[-1]
    expanded = (
        residual.unsqueeze(-2)
        .expand(*residual.shape[:-1], hc, residual.shape[-1])
        .contiguous()
    )
    return (
        expanded,
        *pre(
            expanded,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            n_splits,
            norm_weight,
            norm_eps,
        ),
    )


def delayed_pre(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    pre_mix=None,
    x=None,
    norm_weight=None,
    norm_eps=1e-6,
):
    """V4.1 carries the previous pre-mix while computing the next coefficients."""
    from liger_kernel.ops.mhc import mhc_pre_fwd

    from .liger_ops import rms_norm

    n, hc, hidden = residual.shape
    next_pre, post, comb = _coefficients(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        projection_input=x,
    )
    if pre_mix is None:
        collapsed = residual[:, 0, :].contiguous()
    else:
        collapsed = torch.empty(
            (n, hidden), device=residual.device, dtype=residual.dtype
        )
        mhc_pre_fwd(residual, pre_mix, out=collapsed)
    # The delayed path rounds the collapse to BF16 before computing variance.
    if norm_weight is not None:
        normalized = torch.empty_like(collapsed)
        rms_norm(normalized, collapsed, norm_weight, norm_eps)
    else:
        normalized = collapsed
    return post.unsqueeze(-1), comb, normalized, next_pre


def delayed_post_pre(
    x,
    residual,
    post_layer_mix,
    comb_res_mix,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    pre_mix=None,
    norm_weight=None,
    norm_eps=1e-6,
    capture_aux=False,
):
    from liger_kernel.ops.mhc import mhc_pre_fwd

    from .liger_ops import mhc_post

    cur = mhc_post(x, residual, post_layer_mix, comb_res_mix)
    outputs = delayed_pre(
        cur,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        pre_mix=pre_mix,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )
    if capture_aux:
        weights = torch.full(
            cur.shape[:2], 1 / cur.shape[1], device=cur.device, dtype=torch.float32
        )
        aux = torch.empty_like(x)
        mhc_pre_fwd(cur, weights, out=aux)
    else:
        aux = x.new_empty((0, x.shape[-1]))
    return cur, *outputs, aux
