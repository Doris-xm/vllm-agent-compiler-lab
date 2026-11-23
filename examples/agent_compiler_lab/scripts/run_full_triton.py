#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Full-model Triton compute coverage run with timing and GPU-kernel verification."""

import argparse
import collections
import datetime
import gzip
import hashlib
import json
import pathlib
import statistics
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=pathlib.Path, required=True)
    p.add_argument("--source-run", type=pathlib.Path, required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--native-reference", type=pathlib.Path, required=True)
    args = p.parse_args()
    out = args.run_dir
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    llm = None

    def event(stage, **kw):
        d = {
            "stage": stage,
            "updated_at": datetime.datetime.now().astimezone().isoformat(),
            "elapsed_seconds": round(time.monotonic() - start, 1),
            **kw,
        }
        tmp = out / "status.json.tmp"
        tmp.write_text(json.dumps(d, indent=2) + "\n")
        tmp.replace(out / "status.json")
        with (out / "events.jsonl").open("a") as f:
            f.write(json.dumps(d) + "\n")
        print("FULL_TRITON_PROGRESS", json.dumps(d), flush=True)

    try:
        config = json.loads((args.source_run / "config.json").read_text())
        engine = config["engine"]
        from vllm.agent_compiler_lab import engine_kwargs

        engine.update(engine_kwargs("triton"))
        config.update(
            kind="full_triton_compute_coverage",
            measurement_repeats=args.repeats,
            native_reference=str(args.native_reference),
            comparison=(
                "separate-engine runs; same checkpoint, TP8 and workload; "
                "native timings reused from recorded reference"
            ),
        )
        (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (out / "source-hashes.json").write_text(
            json.dumps(
                {
                    str(p.relative_to(ROOT.parents[1])): hashlib.sha256(
                        p.read_bytes()
                    ).hexdigest()
                    for p in [
                        *ROOT.rglob("*.py"),
                        *(ROOT.parents[1] / "vllm/agent_compiler_lab").glob("*.py"),
                    ]
                },
                indent=2,
            )
            + "\n"
        )
        native_rows = [
            json.loads(s)
            for s in (args.native_reference / "measurements.jsonl")
            .read_text()
            .splitlines()
            if json.loads(s)["variant"] == "native"
        ]
        event("importing_vllm")
        from vllm import LLM, SamplingParams
        from vllm.config import ProfilerConfig

        profiler = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir=str(out / "traces"),
            torch_profiler_with_stack=False,
            torch_profiler_record_shapes=True,
            torch_profiler_with_memory=False,
            torch_profiler_with_flops=False,
            torch_profiler_use_gzip=True,
        )
        event(
            "loading_model",
            message=(
                "MXFP4 Triton experts, packed MXFP8 Triton projections, "
                "Liger mHC and Triton sparse MLA"
            ),
        )
        llm = LLM(**engine, profiler_config=profiler)
        event("model_ready")
        source = llm.get_tokenizer().encode(
            (
                "Explain the relationship between computation and memory access "
                "in a language model. "
            ),
            add_special_tokens=False,
        )
        rows = []
        summary = []
        for ci, case in enumerate(config["cases"], 1):
            ids = (source * (case["input_tokens"] // len(source) + 1))[
                : case["input_tokens"]
            ]
            inputs = [{"prompt_token_ids": list(ids)} for _ in range(case["batch"])]

            def params(n):
                return SamplingParams(
                    temperature=0, max_tokens=n, min_tokens=n, ignore_eos=True
                )

            event(
                "warmup",
                case=case["name"],
                case_index=ci,
                total_cases=len(config["cases"]),
            )
            llm.generate(inputs, params(case["output_tokens"]), use_tqdm=False)
            for repeat in range(1, args.repeats + 1):
                llm.collective_rpc("full_triton_status", kwargs={"reset": True})
                event(
                    "measuring",
                    case=case["name"],
                    case_index=ci,
                    total_cases=len(config["cases"]),
                    repeat=repeat,
                    total_repeats=args.repeats,
                )
                begin = time.perf_counter()
                outputs = llm.generate(
                    inputs, params(case["output_tokens"]), use_tqdm=False
                )
                elapsed = time.perf_counter() - begin
                tokens = [list(x.outputs[0].token_ids) for x in outputs]
                assert all(len(x) == case["output_tokens"] for x in tokens)
                workers = llm.collective_rpc("full_triton_status")
                required = [
                    "mxfp8_linear",
                    "mhc_pre_delayed_tilelang",
                    "mhc_fused_post_pre_delayed_tilelang",
                    "flash_mla_sparse_fwd",
                    "flash_mla_with_kvcache",
                    "qnorm_rope_cache",
                    "dense_mm_dtype",
                ]
                for w in workers:
                    assert w["full"]["active"], w
                    for name in required:
                        assert w["full"]["calls"].get(name, 0) > 0, (name, w)
                baseline = next(
                    x
                    for x in native_rows
                    if x["case"] == case["name"] and x["repeat"] == repeat
                )
                row = {
                    "case": case["name"],
                    "repeat": repeat,
                    "wall_seconds": elapsed,
                    "token_ids": tokens,
                    "tokens_match_recorded_native": tokens == baseline["token_ids"],
                    "worker_dispatch": workers,
                }
                rows.append(row)
                with (out / "measurements.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
            native = statistics.median(
                x["wall_seconds"] for x in native_rows if x["case"] == case["name"]
            )
            chosen = [x for x in rows if x["case"] == case["name"]]
            median = statistics.median(x["wall_seconds"] for x in chosen)
            summary.append(
                {
                    **case,
                    "median_wall_seconds": median,
                    "native_reference_median_seconds": native,
                    "reference_speedup": native / median,
                    "tokens_match_recorded_native": all(
                        x["tokens_match_recorded_native"] for x in chosen
                    ),
                    "samples": [x["wall_seconds"] for x in chosen],
                }
            )
            (out / "latency-summary.json").write_text(
                json.dumps(summary, indent=2) + "\n"
            )
            if ci in (1, len(config["cases"])):
                event(
                    "profiling",
                    case=case["name"],
                    case_index=ci,
                    total_cases=len(config["cases"]),
                )
                llm.start_profile(profile_prefix=case["name"])
                try:
                    llm.generate(inputs, params(8), use_tqdm=False)
                finally:
                    llm.stop_profile()
            event(
                "case_complete",
                case=case["name"],
                completed_cases=ci,
                total_cases=len(config["cases"]),
            )
        event("auditing_gpu_kernels")
        kernels = collections.Counter()
        duration = collections.Counter()
        traces = []
        for path in sorted((out / "traces").rglob("*.gz")):
            with gzip.open(path, "rt") as f:
                events = json.load(f)["traceEvents"]
            traces.append(str(path.relative_to(out)))
            for e in events:
                if e.get("cat") == "kernel":
                    kernels[e["name"]] += 1
                    duration[e["name"]] += e.get("dur", 0)
        assert traces, "No profiler traces produced"
        deny = json.loads(
            (ROOT / "configs/full-triton-required-kernels.json").read_text()
        )["forbidden_native_compute_kernels"]
        remaining = [
            {
                "kernel": k,
                "calls": n,
                "original_operator": deny.get(
                    k, "aten matrix multiplication (library kernel signature)"
                ),
            }
            for k, n in kernels.items()
            if k in deny or "cublas" in k.lower() or k.startswith("nvjet_")
        ]
        (out / "kernel-summary.json").write_text(
            json.dumps(
                [
                    {"kernel": k, "calls": n, "total_duration_us": duration[k]}
                    for k, n in kernels.most_common()
                ],
                indent=2,
            )
            + "\n"
        )
        audit = {
            "trace_files": traces,
            "native_heavy_kernels_remaining": remaining,
            "unique_kernels": len(kernels),
            "policy": (
                "communication, allocation/copy/fill, small TopK/index/cache "
                "helpers may remain native"
            ),
        }
        (out / "backend-coverage.json").write_text(json.dumps(audit, indent=2) + "\n")
        result = {
            "status": "complete"
            if not remaining
            else "complete_with_native_compute_remaining",
            "cases": summary,
            "measurements": len(rows),
            "backend_coverage": audit,
            "output_mismatches": sum(
                not x["tokens_match_recorded_native"] for x in rows
            ),
            "comparison": config["comparison"],
        }
        (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        event(
            result["status"],
            completed_cases=len(summary),
            total_cases=len(summary),
            measurements=len(rows),
            output_mismatches=result["output_mismatches"],
            native_heavy_kernels_remaining=len(remaining),
        )
    except BaseException as e:
        event("failed", error=repr(e), traceback=traceback.format_exc())
        raise
    finally:
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
