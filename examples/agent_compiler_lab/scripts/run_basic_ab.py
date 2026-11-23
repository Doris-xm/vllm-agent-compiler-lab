# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Alternate original and library basic operators in one TP8 inference engine."""

import argparse
import collections
import datetime
import hashlib
import json
import statistics
import time
import traceback
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--profile", choices=["native", "full"], required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--disable-thp", action="store_true")
    args = parser.parse_args()
    out = args.run_dir
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    llm = None

    def event(stage, **fields):
        state = {
            "stage": stage,
            "updated_at": datetime.datetime.now().astimezone().isoformat(),
            "elapsed_seconds": round(time.monotonic() - start, 2),
            **fields,
        }
        temporary = out / "status.json.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(out / "status.json")
        with (out / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(state) + "\n")
        print("BASIC_AB_PROGRESS", json.dumps(state), flush=True)

    try:
        from vllm import LLM, SamplingParams
        from vllm.agent_compiler_lab import engine_kwargs
        from vllm.config import ProfilerConfig

        config = json.loads((args.source_run / "config.json").read_text())
        engine = config["engine"]
        if args.disable_thp:
            engine["engram_config"] = {**engine["engram_config"], "use_thp": False}
        if args.profile == "full":
            engine.update(engine_kwargs("triton"))
        else:
            engine["worker_cls"] = (
                "vllm.agent_compiler_lab.basic_worker.BasicTritonWorker"
            )
        config.update(
            profile=args.profile,
            comparison="same loaded engine; alternating original/library basic ops",
            measurement_repeats=args.repeats,
        )
        (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        root = Path(__file__).resolve().parents[3]
        source_files = [*root.glob("vllm/agent_compiler_lab/*.py"), Path(__file__)]
        (out / "source-hashes.json").write_text(
            json.dumps(
                {
                    str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in source_files
                },
                indent=2,
            )
            + "\n"
        )
        if args.trace:
            engine["profiler_config"] = ProfilerConfig(
                profiler="torch",
                torch_profiler_dir=str(out / "traces"),
                torch_profiler_record_shapes=True,
                torch_profiler_with_stack=False,
                torch_profiler_with_memory=False,
                torch_profiler_with_flops=False,
                torch_profiler_use_gzip=True,
            )
        event("loading_model", profile=args.profile)
        llm = LLM(**engine)
        event("model_ready")
        source = llm.get_tokenizer().encode(
            "Explain the relationship between computation and memory access "
            "in a language model. ",
            add_special_tokens=False,
        )
        summary = []
        coverage = collections.Counter()
        for ci, case in enumerate(config["cases"], 1):
            ids = (source * (case["input_tokens"] // len(source) + 1))[
                : case["input_tokens"]
            ]
            inputs = [{"prompt_token_ids": list(ids)} for _ in range(case["batch"])]
            params = SamplingParams(
                temperature=0,
                max_tokens=case["output_tokens"],
                min_tokens=case["output_tokens"],
                ignore_eos=True,
            )
            for enabled in [False, True]:
                event("warmup", case=case["name"], basic_enabled=enabled)
                llm.collective_rpc("basic_configure", kwargs={"enabled": enabled})
                llm.generate(inputs, params, use_tqdm=False)
            rows = []
            for repeat in range(1, args.repeats + 1):
                order = [False, True] if repeat % 2 else [True, False]
                for enabled in order:
                    llm.collective_rpc("basic_configure", kwargs={"enabled": enabled})
                    event(
                        "measuring",
                        case=case["name"],
                        case_index=ci,
                        total_cases=len(config["cases"]),
                        repeat=repeat,
                        basic_enabled=enabled,
                    )
                    begin = time.perf_counter()
                    outputs = llm.generate(inputs, params, use_tqdm=False)
                    elapsed = time.perf_counter() - begin
                    workers = llm.collective_rpc("basic_status")
                    if enabled:
                        assert all(w["active"] and w["calls"] for w in workers)
                        for worker in workers:
                            coverage.update(worker["calls"])
                    tokens = [list(item.outputs[0].token_ids) for item in outputs]
                    assert all(len(t) == case["output_tokens"] for t in tokens)
                    row = {
                        "case": case["name"],
                        "repeat": repeat,
                        "basic_enabled": enabled,
                        "wall_seconds": elapsed,
                        "token_ids": tokens,
                        "workers": workers,
                    }
                    rows.append(row)
                    with (out / "measurements.jsonl").open("a") as stream:
                        stream.write(json.dumps(row) + "\n")
            baseline = [r for r in rows if not r["basic_enabled"]]
            candidate = [r for r in rows if r["basic_enabled"]]
            native_median = statistics.median(r["wall_seconds"] for r in baseline)
            library_median = statistics.median(r["wall_seconds"] for r in candidate)
            matches = all(
                next(b for b in baseline if b["repeat"] == r["repeat"])["token_ids"]
                == r["token_ids"]
                for r in candidate
            )
            summary.append(
                {
                    **case,
                    "baseline_median_seconds": native_median,
                    "library_median_seconds": library_median,
                    "speedup": native_median / library_median,
                    "token_ids_match": matches,
                    "baseline_samples": [r["wall_seconds"] for r in baseline],
                    "library_samples": [r["wall_seconds"] for r in candidate],
                }
            )
            (out / "latency-summary.json").write_text(
                json.dumps(summary, indent=2) + "\n"
            )
            event(
                "case_complete",
                completed_cases=ci,
                total_cases=len(config["cases"]),
                result=summary[-1],
            )
        if args.trace:
            case = config["cases"][0]
            ids = (source * (case["input_tokens"] // len(source) + 1))[
                : case["input_tokens"]
            ]
            llm.collective_rpc("basic_configure", kwargs={"enabled": True})
            event("profiling")
            llm.start_profile(profile_prefix="basic_libraries")
            try:
                llm.generate(
                    [{"prompt_token_ids": ids}],
                    SamplingParams(
                        temperature=0, max_tokens=8, min_tokens=8, ignore_eos=True
                    ),
                    use_tqdm=False,
                )
            finally:
                llm.stop_profile()
        result = {
            "profile": args.profile,
            "cases": summary,
            "operator_calls": dict(coverage),
            "observed_operator_families": len(coverage),
            "token_ids_match": all(r["token_ids_match"] for r in summary),
        }
        (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        event(
            "complete",
            completed_cases=len(summary),
            token_ids_match=result["token_ids_match"],
        )
        if not result["token_ids_match"]:
            raise RuntimeError(
                "Library/native output token IDs differ; see summary.json"
            )
    except BaseException as error:
        event("failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
