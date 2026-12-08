#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Exercise named RPC through a real one-GPU vLLM engine with tiny random weights."""

import argparse
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=pathlib.Path, required=True)
    p.add_argument("--full-profile", action="store_true")
    p.add_argument("--library-group", choices=["liger", "flaggems"])
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = args.output_dir / "temporary-tiny-model"
    llm = None
    try:
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import LlamaConfig, LlamaForCausalLM, TokenizersBackend

        from vllm import LLM, SamplingParams
        from vllm.agent_compiler_lab.profile import library_group_engine_kwargs
        from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

        encoder = MsgpackEncoder()
        payload = ("triton_lab_configure", None, (["rms_norm"],), {})
        restored = MsgpackDecoder().decode(encoder.encode(payload))
        assert restored[0] == payload[0] and restored[2][0] == ["rms_norm"]
        print("SERIALIZATION_PASS", flush=True)
        torch.manual_seed(0)
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=128,
                hidden_size=256,
                intermediate_size=512,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=64,
                bos_token_id=1,
                eos_token_id=2,
                pad_token_id=0,
            )
        ).to(dtype=torch.bfloat16)
        model.save_pretrained(model_dir)
        del model
        vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, **{f"t{i}": i for i in range(3, 128)}}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        tokenizer.pre_tokenizer = Whitespace()
        TokenizersBackend(
            tokenizer_object=tokenizer,
            unk_token="<unk>",
            bos_token="<s>",
            eos_token="</s>",
            pad_token="<unk>",
        ).save_pretrained(model_dir)
        extra = (
            library_group_engine_kwargs(args.library_group)
            if args.library_group
            else {}
        )
        worker_cls = extra.pop("worker_cls", "auto")
        llm = LLM(
            model=str(model_dir),
            tensor_parallel_size=1,
            dtype="bfloat16",
            max_model_len=64,
            max_num_batched_tokens=64,
            max_num_seqs=1,
            enforce_eager=True,
            enable_prefix_caching=False,
            seed=0,
            gpu_memory_utilization=0.05,
            kv_cache_memory_bytes=64 * 1024 * 1024,
            worker_extension_cls="vllm.agent_compiler_lab.worker_extension.TritonWorkerExtension",
            worker_cls=(
                "vllm.agent_compiler_lab.full_worker.FullTritonWorker"
                if args.full_profile
                else worker_cls
            ),
        )
        params = SamplingParams(
            temperature=0, max_tokens=4, min_tokens=4, ignore_eos=True
        )
        inputs = [{"prompt_token_ids": [1, 3, 4, 5]}]
        native = llm.generate(inputs, params, use_tqdm=False)[0].outputs[0].token_ids
        if args.library_group:
            enabled = llm.collective_rpc("basic_configure", kwargs={"enabled": True})
            assert all(row["source_group"] == args.library_group for row in enabled)
        else:
            enabled = llm.collective_rpc("triton_lab_configure", args=(["rms_norm"],))
            assert all(row["enabled"] == ["rms_norm"] for row in enabled)
        candidate = llm.generate(inputs, params, use_tqdm=False)[0].outputs[0].token_ids
        if args.library_group:
            hits = llm.collective_rpc("basic_status")
            assert all(row["active"] and row["calls"] for row in hits), hits
            assert all(
                row["basic"]["active"] == (args.library_group == "flaggems")
                for row in hits
            ), hits
            disabled = llm.collective_rpc("basic_configure", kwargs={"enabled": False})
            assert all(not row["active"] and not row["calls"] for row in disabled), (
                disabled
            )
        else:
            hits = llm.collective_rpc("triton_lab_status")
            assert all(row["calls"].get("rms_norm", 0) > 0 for row in hits), hits
            disabled = llm.collective_rpc("triton_lab_configure", args=([],))
            assert all(row["enabled"] == [] for row in disabled)
        restored_tokens = (
            llm.generate(inputs, params, use_tqdm=False)[0].outputs[0].token_ids
        )
        assert native == candidate == restored_tokens, (
            native,
            candidate,
            restored_tokens,
        )
        full_status = (
            llm.collective_rpc("full_triton_status") if args.full_profile else None
        )
        if full_status:
            assert all(row["full"]["active"] for row in full_status), full_status
            assert all(
                row["full"]["calls"].get("dense_mm", 0) > 0 for row in full_status
            ), full_status
        result = dict(
            full_profile=full_status,
            library_group=args.library_group,
            status="passed",
            serialization="default_msgpack",
            worker_dispatch=hits,
            native_tokens=list(native),
            triton_tokens=list(candidate),
            restored_tokens=list(restored_tokens),
        )
        (args.output_dir / "result.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print("WORKER_RPC_PASS " + json.dumps(result), flush=True)
    finally:
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()
        shutil.rmtree(model_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
