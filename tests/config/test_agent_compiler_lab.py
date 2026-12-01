# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check engine selection without importing CUDA or creating an engine."""

import importlib.util
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "vllm/agent_compiler_lab/profile.py"
_SPEC = importlib.util.spec_from_file_location("lab_profile", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
engine_kwargs = _MODULE.engine_kwargs
library_group_engine_kwargs = _MODULE.library_group_engine_kwargs


class ProfileSelectionTests(unittest.TestCase):
    def test_selective_library_groups_keep_native_weight_backends(self):
        for group in ["liger", "flaggems", "vllm", "liger_vllm"]:
            with self.subTest(group=group):
                options = library_group_engine_kwargs(group)
                self.assertNotIn("kernel_config", options)
                self.assertTrue(options["enforce_eager"])
                self.assertIn("library_group_worker", options["worker_cls"])
        self.assertTrue(
            library_group_engine_kwargs("vllm")["worker_cls"].endswith(
                ".VllmGroupWorker"
            )
        )
        self.assertTrue(
            library_group_engine_kwargs("liger_vllm")["worker_cls"].endswith(
                ".LigerVllmGroupWorker"
            )
        )

    def test_full_group_selects_its_worker_and_quantized_backends(self):
        for group, worker in [
            ("full", "FullGroupWorker"),
        ]:
            with self.subTest(group=group):
                options = library_group_engine_kwargs(group)
                self.assertTrue(options["worker_cls"].endswith("." + worker))
                self.assertEqual(
                    options["kernel_config"]["moe_backend"], "triton_unfused"
                )
                self.assertEqual(
                    options["kernel_config"]["linear_backend_per_quant"],
                    {"mxfp8": "triton"},
                )

    def test_native_preserves_engine_defaults(self):
        self.assertEqual(engine_kwargs(), {})
        self.assertEqual(engine_kwargs("native"), {})

    def test_triton_selects_packed_quantized_backends_and_isolation(self):
        options = engine_kwargs("triton")
        self.assertTrue(options["enforce_eager"])
        self.assertEqual(options["kernel_config"]["moe_backend"], "triton_unfused")
        self.assertEqual(
            options["kernel_config"]["linear_backend_per_quant"], {"mxfp8": "triton"}
        )
        self.assertTrue(options["worker_cls"].startswith("vllm.agent_compiler_lab."))
        options["kernel_config"]["linear_backend_per_quant"].clear()
        self.assertEqual(
            engine_kwargs("triton")["kernel_config"]["linear_backend_per_quant"],
            {"mxfp8": "triton"},
        )
        self.assertEqual(engine_kwargs("native"), {})

    def test_unknown_backend_reports_a_configuration_error(self):
        with self.assertRaisesRegex(ValueError, "Unknown agent compiler backend"):
            engine_kwargs("other")


if __name__ == "__main__":
    unittest.main()
