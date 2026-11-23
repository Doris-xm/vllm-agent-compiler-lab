# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Dedicated opt-in worker for the full Triton compute profile."""

from .basic_worker import BasicTritonWorker


class FullTritonWorker(BasicTritonWorker):
    def init_device(self):
        result = super().init_device()
        from .mxfp8_triton import register

        register()
        return result

    def load_model(self, *args, **kwargs):
        result = super().load_model(*args, **kwargs)
        from . import basic_ops, dispatch, full_profile

        dispatch.enable(
            ["rms_norm", "silu_clamp", "embedding", "bmm", "mhc_post"],
            provider="preferred",
        )
        full_profile.install()
        basic_ops.install()
        return result

    def full_triton_status(self, reset=False):
        from . import basic_ops, dispatch, full_profile

        result = {
            "rank": self.rank,
            "base": dispatch.status(),
            "full": full_profile.status(),
            "basic": basic_ops.status(),
        }
        if reset:
            full_profile.reset_counts()
            basic_ops.reset_counts()
        return result
