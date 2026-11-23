# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Install and verify the pinned, unmodified Liger source in this environment."""

import argparse
import hashlib
import json
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "third_party/Liger-Kernel",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    lock = json.loads((root / "configs/liger-library-provenance.json").read_text())
    source = args.source_dir.resolve()
    if not source.exists():
        if args.check:
            raise SystemExit(f"Missing Liger source: {source}")
        source.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--no-checkout", lock["repository"], str(source)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(source), "checkout", "--detach", lock["commit"]],
            check=True,
        )
    commit = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != lock["commit"]:
        raise SystemExit(f"Liger HEAD {commit}; expected {lock['commit']}")
    for name, expected in lock["source_sha256"].items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Liger file differs from the pinned source: {name}")
    if not args.check:
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                sys.executable,
                "--no-deps",
                "--no-build-isolation",
                "-e",
                str(source),
            ],
            check=True,
        )
    installed = distribution("liger_kernel")
    if installed.version != lock["version"]:
        raise SystemExit(
            f"Installed Liger {installed.version}; expected {lock['version']}"
        )
    direct = json.loads(installed.read_text("direct_url.json") or "{}")
    if direct.get("url") != source.as_uri() or not direct.get("dir_info", {}).get(
        "editable"
    ):
        raise SystemExit(
            f"Install Liger editable from {source} before using the profile"
        )
    print(f"Verified Liger {installed.version}, commit {commit}, source {source}")


if __name__ == "__main__":
    main()
