# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Freeze ShareGPT requests using the installed vLLM benchmark sampler."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path


def prepare(source: Path, destination: Path) -> dict:
    from vllm.benchmarks.datasets.datasets import ShareGPTDataset
    from vllm.tokenizers import get_tokenizer

    expected_sha = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected_sha
    tokenizer = get_tokenizer(
        "/models/DeepSeek-V4.1-Flash", tokenizer_mode="deepseek_v41"
    )
    dataset = ShareGPTDataset(dataset_path=str(source), random_seed=0)
    samples = dataset.sample(tokenizer, num_requests=1000, no_oversample=True)
    assert len(samples) == 1000
    selected = []
    index = 0
    for entry in dataset.data:
        wanted = samples[index]
        prompt, answer = [turn["value"] for turn in entry["conversations"][:2]]
        if prompt != wanted.prompt:
            continue
        if len(tokenizer(answer).input_ids) != wanted.expected_output_len:
            continue
        selected.append(
            {
                "id": entry.get("id", str(index)),
                "conversations": entry["conversations"][:2],
            }
        )
        index += 1
        if index == 1000:
            break
    assert len(selected) == 1000
    destination.mkdir(parents=True, exist_ok=True)
    frozen = destination / "sharegpt-1000-seed0.json"
    frozen.write_text(json.dumps(selected, ensure_ascii=False) + "\n")
    replay = ShareGPTDataset(dataset_path=str(frozen), random_seed=0).sample(
        tokenizer, num_requests=1000, no_oversample=True
    )
    assert len(replay) == 1000
    requests = [
        {
            "index": i,
            "prompt_sha256": hashlib.sha256(sample.prompt.encode()).hexdigest(),
            "input_tokens": sample.prompt_len,
            "output_tokens": sample.expected_output_len,
        }
        for i, sample in enumerate(replay)
    ]
    assert all(
        r["input_tokens"] <= 1024 and r["input_tokens"] + r["output_tokens"] <= 2048
        for r in requests
    )
    lengths = {}
    for field in ["input_tokens", "output_tokens"]:
        values = [r[field] for r in requests]
        lengths[field] = {
            "min": min(values),
            "max": max(values),
            "mean": statistics.mean(values),
            "median": statistics.median(values),
        }
    manifest = {
        "dataset": "ShareGPT_V3_unfiltered_cleaned_split.json",
        "repository": "anon8231489123/ShareGPT_Vicuna_unfiltered",
        "revision": "192ab2185289094fc556ec8ce5ce1e8e587154ca",
        "source_sha256": expected_sha,
        "frozen_file": str(frozen),
        "frozen_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
        "seed": 0,
        "num_requests": 1000,
        "output_length_policy": (
            "ShareGPT reference answer token length; ignore_eos=true"
        ),
        "filter": "vLLM ShareGPTDataset: input<=1024, input+output<=2048, both>=4",
        "lengths": lengths,
        "requests": requests,
    }
    (destination / "sample-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps({"prepared_requests": 1000, "lengths": lengths}), flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    arguments = parser.parse_args()
    prepare(arguments.source, arguments.destination)
