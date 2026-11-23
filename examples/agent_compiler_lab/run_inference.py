# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Run the same model configuration with native or Triton operator dispatch."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["native", "triton"], default="native")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent / "configs/deepseek-v41-h20-tp8.json",
    )
    parser.add_argument("--model", help="Override the model path in the configuration")
    parser.add_argument("--prompt", default="Explain computation and memory access.")
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.agent_compiler_lab import engine_kwargs

    engine = json.loads(args.config.read_text())["engine"]
    if args.model:
        engine["model"] = args.model
    engine.update(engine_kwargs(args.backend))
    llm = LLM(**engine)
    try:
        outputs = llm.generate(
            [args.prompt], SamplingParams(temperature=0, max_tokens=args.max_tokens)
        )
        for output in outputs:
            print(output.outputs[0].text)
        if args.backend == "triton":
            print(json.dumps(llm.collective_rpc("full_triton_status"), indent=2))
    finally:
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
