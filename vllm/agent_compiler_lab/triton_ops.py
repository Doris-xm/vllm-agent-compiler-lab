# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2026 FlagOS Contributors
# Copyright 2026 Agent Compiler Lab contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Forward kernels for the contracts observed in DeepSeek V4.1 Flash traces.

RMS reduction and embedding row-copy follow the Apache-2.0 FlagGems kernels;
the packed activation follows FlagGems-vllm's clamped SiLU decomposition.
vLLM-specific rounding, out arguments and shard mapping are preserved here.
Provenance and measured source hashes are recorded with experiment results.
"""

from typing import Any

import torch

from vllm.triton_utils import tl, triton

_launch_cache: dict[tuple, Any] = {}


def _launch(kernel, grid, args, tensor_count, **options):
    """Reuse compiled launchers, following FlagGems libentry's warm path.

    The cache includes device, dtype, pointer alignment and every constexpr.
    Current tensors and the current CUDA stream are supplied on every call.
    """
    tensors = args[:tensor_count]
    key = (
        kernel,
        tensors[0].device.index,
        tuple((x.dtype, x.data_ptr() % 16) for x in tensors),
        args[tensor_count:],
        tuple(options.items()),
    )
    compiled = _launch_cache.get(key)
    if compiled is None:
        _launch_cache[key] = kernel[grid](*args, **options)
    else:
        compiled[(grid + (1, 1))[:3]](*args)


@triton.jit
def _silu_clamp(
    Out,
    X,
    SIZE: tl.constexpr,
    D: tl.constexpr,
    LIMIT: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = offsets // D, offsets % D
    gate = tl.load(X + row * (2 * D) + col, offsets < SIZE, 0).to(tl.float32)
    up = tl.load(X + row * (2 * D) + D + col, offsets < SIZE, 0).to(tl.float32)
    gate = tl.minimum(gate, LIMIT, propagate_nan=tl.PropagateNan.NONE)
    up = tl.maximum(
        tl.minimum(up, LIMIT, propagate_nan=tl.PropagateNan.NONE),
        -LIMIT,
        propagate_nan=tl.PropagateNan.NONE,
    )
    gate = gate.to(X.dtype.element_ty).to(tl.float32)
    activated = gate / (1.0 + tl.exp(-gate * ALPHA))
    # The native CUDA kernel rounds activation before multiplying the up branch.
    activated = activated.to(X.dtype.element_ty).to(tl.float32)
    result = activated * (up + BETA)
    tl.store(Out + offsets, result, offsets < SIZE)


def silu_and_mul_with_clamp(result, input, limit, alpha=1.0, beta=0.0):
    if input.ndim != 2 or not input.is_contiguous() or not result.is_contiguous():
        raise ValueError(
            "clamped SiLU requires contiguous [M, 2D] input and [M, D] output"
        )
    if input.shape != (result.shape[0], 2 * result.shape[1]):
        raise ValueError("clamped SiLU packed input/output shapes disagree")
    if input.dtype != result.dtype or input.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        raise ValueError("clamped SiLU requires matching floating dtypes")
    size = result.numel()
    if size:
        _launch(
            _silu_clamp,
            (triton.cdiv(size, 256),),
            (
                result,
                input,
                size,
                result.shape[1],
                float(limit),
                float(alpha),
                float(beta),
                256,
            ),
            2,
            enable_fp_fusion=False,
        )


@triton.jit
def _rms(
    Out,
    X,
    W,
    D: tl.constexpr,
    EPS: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * D + col, col < D, 0).to(tl.float32)
    variance = tl.sum(x * x, 0) / D
    normalized = x * tl.rsqrt(variance + EPS)
    if HAS_WEIGHT:
        weight = tl.load(W + col, col < D, 0).to(tl.float32)
        normalized = normalized * weight
    tl.store(Out + row * D + col, normalized, col < D)


def rms_norm(result, input, weight, epsilon):
    if input.ndim != 2 or result.shape != input.shape:
        raise ValueError("RMSNorm replacement requires matching [M, D] tensors")
    if not input.is_contiguous() or not result.is_contiguous():
        raise ValueError("RMSNorm replacement requires contiguous tensors")
    if weight is not None and (
        weight.shape != (input.shape[-1],) or not weight.is_contiguous()
    ):
        raise ValueError("RMSNorm replacement requires a contiguous shared [D] weight")
    if result.dtype != input.dtype or (
        weight is not None and weight.dtype != input.dtype
    ):
        raise ValueError("RMSNorm requires matching input, output and weight dtypes")
    if input.shape[0]:
        d = input.shape[-1]
        _launch(
            _rms,
            (input.shape[0],),
            (
                result,
                input,
                input if weight is None else weight,
                d,
                float(epsilon),
                weight is not None,
                triton.next_power_of_2(d),
            ),
            3,
            num_warps=4,
            enable_fp_fusion=False,
        )


@triton.jit
def _embedding(
    Out,
    Ids,
    W,
    D: tl.constexpr,
    START: tl.constexpr,
    END: tl.constexpr,
    PADDING: tl.constexpr,
    ADDED_START: tl.constexpr,
    ADDED_END: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(Ids + row).to(tl.int64)
    original = (token >= START) & (token < END)
    added = (token >= ADDED_START) & (token < ADDED_END)
    local = tl.where(
        original, token - START, token - ADDED_START + END - START + PADDING
    )
    # Mask before dereferencing nonlocal or invalid token IDs.
    value = tl.load(W + local * D + col, (col < D) & (original | added), 0)
    tl.store(Out + row * D + col, value, col < D)


def vocab_parallel_embedding(
    out,
    input_ids,
    weight,
    org_vocab_start_index,
    org_vocab_end_index,
    num_org_vocab_padding,
    added_vocab_start_index,
    added_vocab_end_index,
):
    if (
        input_ids.ndim != 1
        or weight.ndim != 2
        or out.shape != (input_ids.numel(), weight.shape[1])
    ):
        raise ValueError(
            "vocab embedding replacement requires IDs [M], weight [V,D], output [M,D]"
        )
    if (
        not input_ids.is_contiguous()
        or not weight.is_contiguous()
        or not out.is_contiguous()
    ):
        raise ValueError("vocab embedding replacement requires contiguous tensors")
    if input_ids.dtype not in (torch.int32, torch.int64) or out.dtype != weight.dtype:
        raise ValueError(
            "vocab embedding requires integer IDs and matching weight/output dtypes"
        )
    if input_ids.numel():
        _launch(
            _embedding,
            (input_ids.numel(), triton.cdiv(weight.shape[1], 1024)),
            (
                out,
                input_ids,
                weight,
                weight.shape[1],
                org_vocab_start_index,
                org_vocab_end_index,
                num_org_vocab_padding,
                added_vocab_start_index,
                added_vocab_end_index,
                1024,
            ),
            3,
            num_warps=4,
        )


@triton.jit
def _gemv(
    Out,
    A,
    B,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    ns = tile * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    weights = tl.load(
        B + ns[:, None] * K + ks[None, :], (ns[:, None] < N) & (ks[None, :] < K), 0
    ).to(tl.float32)
    x = tl.load(A + row * K + ks, ks < K, 0).to(tl.float32)
    value = tl.sum(weights * x[None, :], 1)
    tl.store(Out + row * N + ns, value, ns < N)


@triton.jit
def _gemv_rows(
    Out,
    A,
    B,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    ns = tl.program_id(0) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    weights = tl.load(
        B + ns[:, None] * K + ks[None, :], (ns[:, None] < N) & (ks[None, :] < K), 0
    ).to(tl.float32)
    for row in tl.static_range(M):
        x = tl.load(A + row * K + ks, ks < K, 0).to(tl.float32)
        value = tl.sum(weights * x[None, :], 1)
        tl.store(Out + row * N + ns, value, ns < N)


@triton.jit
def _gemm(
    Out,
    A,
    B,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    ms = tl.program_id(0) * BM + tl.arange(0, BM)
    ns = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    accumulator = tl.full((BM, BN), 0, tl.float32)
    for start in range(triton.cdiv(K, BK)):
        k = start * BK + ks
        a = tl.load(
            A + ms[:, None] * K + k[None, :], (ms[:, None] < M) & (k[None, :] < K), 0
        )
        b = tl.load(
            B + ns[None, :] * K + k[:, None], (ns[None, :] < N) & (k[:, None] < K), 0
        )
        accumulator = tl.dot(a, b, accumulator)
    tl.store(
        Out + ms[:, None] * N + ns[None, :],
        accumulator,
        (ms[:, None] < M) & (ns[None, :] < N),
    )


@triton.jit
def _split_gemm(
    Partial,
    A,
    B,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT: tl.constexpr,
):
    ms = tl.program_id(0) * BM + tl.arange(0, BM)
    ns = tl.program_id(1) * BN + tl.arange(0, BN)
    partition = tl.program_id(2)
    ks = tl.arange(0, BK)
    chunk = triton.cdiv(K, SPLIT * BK) * BK
    accumulator = tl.full((BM, BN), 0, tl.float32)
    for step in range(triton.cdiv(K, SPLIT * BK)):
        k = partition * chunk + step * BK + ks
        a = tl.load(
            A + ms[:, None] * K + k[None, :], (ms[:, None] < M) & (k[None, :] < K), 0
        )
        b = tl.load(
            B + ns[None, :] * K + k[:, None], (ns[None, :] < N) & (k[:, None] < K), 0
        )
        accumulator = tl.dot(a, b, accumulator)
    tl.store(
        Partial + partition * M * N + ms[:, None] * N + ns[None, :],
        accumulator,
        (ms[:, None] < M) & (ns[None, :] < N),
    )


@triton.jit
def _split_reduce(
    Out, Partial, SIZE: tl.constexpr, SPLIT: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    partitions = tl.arange(0, SPLIT)
    values = tl.load(
        Partial + partitions[:, None] * SIZE + offsets[None, :],
        offsets[None, :] < SIZE,
        0,
    )
    tl.store(Out + offsets, tl.sum(values, 0), offsets < SIZE)


def bmm_out(input, mat2, *, out):
    if input.ndim != 3 or mat2.ndim != 3 or input.shape[0] != 1 or mat2.shape[0] != 1:
        raise ValueError("BMM replacement targets a single batch")
    m, k, n = input.shape[1], input.shape[2], mat2.shape[2]
    if mat2.shape[1] != k or out.shape != (1, m, n):
        raise ValueError("BMM dimensions disagree")
    if (
        not input.is_contiguous()
        or not out.is_contiguous()
        or mat2.stride() != (k * n, 1, k)
    ):
        raise ValueError(
            "BMM replacement requires contiguous A/out and physically transposed B"
        )
    if (
        input.dtype != torch.bfloat16
        or mat2.dtype != input.dtype
        or out.dtype != input.dtype
    ):
        raise ValueError("BMM replacement targets the recorded BF16 contract")
    if m:
        if m <= 2:
            _launch(
                _gemv,
                (m, triton.cdiv(n, 2)),
                (out, input, mat2, m, n, k, 2, triton.next_power_of_2(k)),
                3,
                num_warps=4,
                enable_fp_fusion=False,
            )
        elif m <= 4 or 128 < m <= 192:
            split, bm, bn, bk = (8, 16, 64, 128) if m <= 4 else (4, 64, 32, 128)
            partial = torch.empty(
                (split, m, n), device=input.device, dtype=torch.float32
            )
            _launch(
                _split_gemm,
                (triton.cdiv(m, bm), triton.cdiv(n, bn), split),
                (partial, input, mat2, m, n, k, bm, bn, bk, split),
                3,
                num_warps=4,
                num_stages=3,
            )
            _launch(
                _split_reduce,
                (triton.cdiv(m * n, 256),),
                (out, partial, m * n, split, 256),
                2,
                num_warps=4,
            )
        else:
            bm, bn, bk = (64, 64, 64) if m == 512 else (64, 32, 128)
            _launch(
                _gemm,
                (triton.cdiv(m, bm), triton.cdiv(n, bn)),
                (out, input, mat2, m, n, k, bm, bn, bk),
                3,
                num_warps=4,
                num_stages=4 if m == 1024 else 3,
            )
    return out
