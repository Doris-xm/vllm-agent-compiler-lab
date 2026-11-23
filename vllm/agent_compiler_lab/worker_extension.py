# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Named worker RPC methods supported by vLLM's default serializer."""

from .dispatch import configure_worker, worker_status


class TritonWorkerExtension:
    def triton_lab_configure(self, names):
        return configure_worker(self, names)

    def triton_lab_status(self):
        return worker_status(self)
