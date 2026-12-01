# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Isolated library groups with reversible RPC and fixed weight backends."""

from vllm.v1.worker.gpu_worker import Worker


class LibraryGroupWorker(Worker):
    source_group = "liger"

    def init_device(self):
        result = super().init_device()
        if self.source_group == "full":
            from .mxfp8_triton import register

            register()
        return result

    def load_model(self, *args, **kwargs):
        result = super().load_model(*args, **kwargs)
        self.basic_configure(self.source_group in ("vllm", "full", "liger_vllm"))
        return result

    def basic_configure(self, enabled: bool):
        from . import basic_ops, dispatch, full_profile

        if self.source_group == "full" and not enabled:
            raise ValueError(
                "The vLLM weight backends require a separate native engine"
            )
        basic_ops.disable()
        dispatch.disable()
        full_profile.disable()
        basic_ops.reset_counts()
        dispatch.reset_counts()
        full_profile.reset_counts()
        if enabled:
            if self.source_group in ("liger", "liger_vllm"):
                dispatch.enable(
                    ["rms_norm", "silu_clamp", "embedding", "mhc_post"],
                    provider="liger",
                )
            elif self.source_group == "flaggems":
                dispatch.enable(["bmm"], provider="preferred")
                basic_ops.install()
            elif self.source_group == "full":
                dispatch.enable(
                    ["rms_norm", "silu_clamp", "embedding", "bmm", "mhc_post"],
                    provider="preferred",
                )
                basic_ops.install()
            full_profile.install(self.source_group)
        self.group_enabled = enabled
        return self.basic_status()

    def basic_status(self, reset: bool = False):
        from . import basic_ops, dispatch, full_profile

        base = dispatch.status()
        full = full_profile.status()
        basic = basic_ops.status()
        calls = {
            **{"base." + name: count for name, count in base["calls"].items()},
            **{"compute." + name: count for name, count in full["calls"].items()},
            **basic["calls"],
        }
        result = {
            "rank": self.rank,
            "active": self.group_enabled,
            "source_group": self.source_group,
            "calls": calls,
            "base": base,
            "full": full,
            "basic": basic,
        }
        if reset:
            basic_ops.reset_counts()
            dispatch.reset_counts()
            full_profile.reset_counts()
        return result


class FlagGemsGroupWorker(LibraryGroupWorker):
    source_group = "flaggems"


class VllmGroupWorker(LibraryGroupWorker):
    source_group = "vllm"


class FullGroupWorker(LibraryGroupWorker):
    source_group = "full"


class LigerVllmGroupWorker(LibraryGroupWorker):
    source_group = "liger_vllm"
