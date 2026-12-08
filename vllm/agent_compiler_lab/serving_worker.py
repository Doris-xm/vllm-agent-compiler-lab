# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Enable selected library replacements when an API server loads its model."""

from .library_group_worker import LibraryGroupWorker


class LigerServingWorker(LibraryGroupWorker):
    def load_model(self, *args, **kwargs):
        result = super().load_model(*args, **kwargs)
        self.basic_configure(True)
        return result


class FlagGemsServingWorker(LigerServingWorker):
    source_group = "flaggems"
