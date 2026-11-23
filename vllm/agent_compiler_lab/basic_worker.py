# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Worker RPC for alternating original and library basic CUDA operators."""

from vllm.v1.worker.gpu_worker import Worker


class BasicTritonWorker(Worker):
    def basic_configure(self, enabled: bool):
        from . import basic_ops

        if enabled:
            basic_ops.install()
        else:
            basic_ops.disable()
        basic_ops.reset_counts()
        return {"rank": self.rank, **basic_ops.status()}

    def basic_status(self, reset: bool = False):
        from . import basic_ops

        result = {"rank": self.rank, **basic_ops.status()}
        if reset:
            basic_ops.reset_counts()
        return result
