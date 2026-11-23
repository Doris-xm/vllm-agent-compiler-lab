# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Dedicated opt-in worker for the full Triton compute profile."""

from vllm.v1.worker.gpu_worker import Worker


class FullTritonWorker(Worker):
    def init_device(self):
        result = super().init_device()
        from .mxfp8_triton import register

        register()
        return result

    def load_model(self, *args, **kwargs):
        result = super().load_model(*args, **kwargs)
        from . import dispatch, full_profile

        dispatch.enable(
            ["rms_norm", "silu_clamp", "embedding", "bmm", "mhc_post"],
            provider="preferred",
        )
        full_profile.install()
        return result

    def full_triton_status(self, reset=False):
        from . import dispatch, full_profile

        result = {
            "rank": self.rank,
            "base": dispatch.status(),
            "full": full_profile.status(),
        }
        if reset:
            full_profile.reset_counts()
        return result
