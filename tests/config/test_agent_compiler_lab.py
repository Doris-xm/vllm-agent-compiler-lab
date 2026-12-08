# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check engine selection without importing CUDA or creating an engine."""

import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_PATH = Path(__file__).resolve().parents[2] / "vllm/agent_compiler_lab/profile.py"
_SPEC = importlib.util.spec_from_file_location("lab_profile", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
engine_kwargs = _MODULE.engine_kwargs
library_group_engine_kwargs = _MODULE.library_group_engine_kwargs


class ProfileSelectionTests(unittest.TestCase):
    def test_serving_workers_enable_their_group_after_model_loading(self):
        path = _PATH.with_name("serving_worker.py")
        spec = importlib.util.spec_from_file_location(
            "vllm.agent_compiler_lab.serving_worker", path
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        loaded = object()

        class FakeWorker:
            source_group = "liger"

            def load_model(self):
                self.loaded = True
                return loaded

            def basic_configure(self, enabled):
                self.configuration = (self.loaded, self.source_group, enabled)

        with patch.dict(
            "sys.modules",
            {
                "vllm.agent_compiler_lab.library_group_worker": SimpleNamespace(
                    LibraryGroupWorker=FakeWorker
                )
            },
        ):
            spec.loader.exec_module(module)
        for worker_class, group in [
            (module.LigerServingWorker, "liger"),
            (module.FlagGemsServingWorker, "flaggems"),
        ]:
            with self.subTest(group=group):
                worker = worker_class()
                self.assertIs(worker.load_model(), loaded)
                self.assertEqual(worker.configuration, (True, group, True))

    def test_benchmark_keeps_native_defaults_and_selective_group_inventory(self):
        runner_path = (
            _PATH.parents[2] / "examples/agent_compiler_lab/scripts/run_basic_ab.py"
        )
        spec = importlib.util.spec_from_file_location("lab_benchmark", runner_path)
        assert spec is not None and spec.loader is not None
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        engines = []

        class NativeEngine:
            def __init__(self, **options):
                self.options = options
                self.enabled = False
                self.group = (
                    "liger_vllm"
                    if options.get("worker_cls", "").endswith(".LigerVllmGroupWorker")
                    else "vllm"
                )
                self.llm_engine = SimpleNamespace(
                    engine_core=SimpleNamespace(shutdown=lambda: None)
                )
                engines.append(self)

            def get_tokenizer(self):
                return SimpleNamespace(encode=lambda *a, **kw: [1, 2, 3])

            def generate(self, inputs, params, **kwargs):
                return [
                    SimpleNamespace(
                        outputs=[SimpleNamespace(token_ids=[7] * params.max_tokens)]
                    )
                    for _ in inputs
                ]

            def collective_rpc(self, method, **kwargs):
                if "worker_cls" not in self.options:
                    raise AssertionError(
                        "The native baseline must not configure replacements"
                    )
                if method == "basic_configure":
                    self.enabled = kwargs["kwargs"]["enabled"]
                    return []
                if method != "basic_status":
                    raise AssertionError(method)
                return [
                    {
                        "active": self.enabled,
                        "calls": {"selected_kernel": 1} if self.enabled else {},
                        "source_group": self.group,
                        "full": {"source_group": self.group},
                    }
                ]

        modules = {
            "vllm": SimpleNamespace(LLM=NativeEngine, SamplingParams=SimpleNamespace),
            "vllm.agent_compiler_lab": SimpleNamespace(engine_kwargs=engine_kwargs),
            "vllm.agent_compiler_lab.profile": _MODULE,
            "vllm.config": SimpleNamespace(ProfilerConfig=SimpleNamespace),
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(
                json.dumps(
                    {
                        "engine": {"model": "native", "worker_cls": "an_old_worker"},
                        "cases": [
                            {
                                "name": "one",
                                "input_tokens": 4,
                                "output_tokens": 2,
                                "batch": 1,
                            }
                        ],
                        "weights_revision": "fixed",
                    }
                )
            )
            for group, count in [(None, 0), ("vllm", 3), ("liger_vllm", 10)]:
                with self.subTest(group=group):
                    run = root / (group or "native")
                    argv = [
                        str(runner_path),
                        "--source-run",
                        str(root),
                        "--run-dir",
                        str(run),
                        "--profile",
                        "native",
                    ]
                    argv += ["--library-group", group] if group else ["--native-only"]
                    with (
                        patch.dict("sys.modules", modules),
                        patch("sys.argv", argv),
                        patch("sys.stdout", io.StringIO()),
                    ):
                        runner.main()
                    summary = json.loads((run / "summary.json").read_text())
                    rows = (run / "measurements.jsonl").read_text().splitlines()
                    self.assertTrue(summary["token_ids_match"])
                    self.assertEqual(summary["configured_inventory"]["count"], count)
                    self.assertNotIn("kernel_config", engines[-1].options)
                    if group:
                        self.assertEqual(len(rows), 6)
                        inventory = summary["configured_inventory"]["inventory_entries"]
                        self.assertEqual(len(inventory), count)
                        self.assertNotIn("humming::launch_kernel", inventory)
                        self.assertFalse(summary["native_only"])
                    else:
                        self.assertNotIn("worker_cls", engines[-1].options)
                        self.assertEqual(len(rows), 3)
                        self.assertTrue(summary["native_only"])
                        self.assertEqual(len(summary["cases"][0]["samples_seconds"]), 3)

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
