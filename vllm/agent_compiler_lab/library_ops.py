# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Caller-owned output adapters for original FlagGems kernels."""


def bmm_out(a, b, *, out):
    from flag_gems import bmm_out as library_bmm_out

    return library_bmm_out(a, b, out)
