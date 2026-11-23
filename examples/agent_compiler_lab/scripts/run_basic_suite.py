# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Run both TP8 ablations after the single-GPU basic-operator checks pass."""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--disable-thp", action="store_true")
    args = parser.parse_args()
    out = args.run_dir
    out.mkdir(parents=True, exist_ok=True)
    state = {"supervisor_pid": os.getpid(), "status": "running"}

    def save(**fields):
        state.update(
            fields, updated_at=datetime.datetime.now().astimezone().isoformat()
        )
        temporary = out / "job.json.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(out / "job.json")

    save(stage="checking_preflight")
    preflight = json.loads((out / "preflight.json").read_text())
    if preflight["failed"] or preflight["operator_families"] != 33:
        save(status="failed", error="Single-GPU correctness checks did not pass")
        raise SystemExit(1)
    runner = Path(__file__).with_name("run_basic_ab.py")
    for profile in ["native", "full"]:
        while True:
            devices = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            usage = [
                [int(v.strip()) for v in row.split(",")] for row in devices.splitlines()
            ]
            if len(usage) == 8 and all(
                memory < 100 and load == 0 for _, memory, load in usage
            ):
                break
            save(stage="waiting_for_gpus", next_profile=profile, gpu_usage=usage)
            time.sleep(15)
        run = out / profile
        command = [
            sys.executable,
            str(runner),
            "--run-dir",
            str(run),
            "--source-run",
            str(args.source_run),
            "--profile",
            profile,
            "--trace",
        ]
        if args.disable_thp:
            command.append("--disable-thp")
        with (out / f"{profile}.log").open("w") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            save(stage=profile, child_pid=child.pid, command=command)
            while True:
                try:
                    code = child.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    progress = run / "status.json"
                    if progress.exists():
                        save(progress=json.loads(progress.read_text()))
        if code:
            save(status="failed", exit_code=code, log=str(out / f"{profile}.log"))
            raise SystemExit(code)
        print("PROFILE_COMPLETE", profile, flush=True)
    save(status="completed", stage="complete", exit_code=0)


if __name__ == "__main__":
    main()
