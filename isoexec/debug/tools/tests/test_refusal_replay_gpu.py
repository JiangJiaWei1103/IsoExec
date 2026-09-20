#!/usr/bin/env python
"""Tiny-model integration: actual IsoExec trainer, vLLM forced decode, gate, export, and replay.

Run with a private JIT build environment and explicit CUDA_VISIBLE_DEVICES after releasing the GPUs.
The injection exists only in this validation executable.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

import torch


class GraphReplayCounter:
    """Test-only observation of actual vLLM graph replay branches."""

    def __enter__(self):
        from vllm.compilation.cuda_graph import CUDAGraphWrapper
        from vllm.forward_context import get_forward_context, is_forward_context_available

        self.original, self.count = CUDAGraphWrapper.__call__, 0

        def counted(wrapper, *args, **kwargs):
            replaying = False
            if is_forward_context_available():
                context = get_forward_context()
                entry = wrapper.concrete_cudagraph_entries.get(context.batch_descriptor)
                replaying = (
                    context.cudagraph_runtime_mode == wrapper.runtime_mode
                    and entry is not None
                    and entry.cudagraph is not None
                )
            result = self.original(wrapper, *args, **kwargs)
            self.count += int(replaying)
            return result

        CUDAGraphWrapper.__call__ = counted
        return self

    def __exit__(self, *args):
        from vllm.compilation.cuda_graph import CUDAGraphWrapper

        CUDAGraphWrapper.__call__ = self.original


def perturb(worker):
    layer = worker.model_runner.model.core_model.lm.layers[1]
    if not hasattr(layer, "_refusal_test_hook"):
        layer._refusal_test_hook = layer.mlp.register_forward_hook(lambda module, inputs, output: output + 0.125)


def bitflip(worker):
    value = dict(worker.model_runner.model.core_model.named_parameters())["lm.head.weight"][100]
    column = int(value.abs().argmax())
    if not bool(torch.isfinite(value[column])) or float(value[column]) == 0:
        raise AssertionError("bit flip control needs a normal nonzero weight")
    word_type, exponent_bit = {torch.bfloat16: (torch.int16, 7), torch.float32: (torch.int32, 23)}[value.dtype]
    with torch.no_grad():
        value.view(word_type)[column].bitwise_xor_(1 << exponent_bit)


def constant_bitflip(worker):
    from isoexec.debug.refusal.weights import resident_constants

    constants = resident_constants(worker.model_runner.model.core_model)
    if len(constants) != 1:
        raise AssertionError(f"tiny fixture must hold one RoPE table, got {list(constants)}")
    name, table = next(iter(constants.items()))
    # Position 31 is the last prompt query and predicts the first forced response.
    # Column zero is cos(position), not a zero-centered trainable norm parameter.
    if table.dtype != torch.float32 or table.ndim != 2 or table.shape[0] <= 31:
        raise AssertionError(f"unexpected RoPE table {name}: {table.shape}/{table.dtype}")
    before = table[31, 0].clone()
    if not bool(torch.isfinite(before)) or float(before) == 0:
        raise AssertionError("RoPE bit flip needs a normal finite cosine")
    with torch.no_grad():
        table.view(torch.int32)[31, 0].bitwise_xor_(1 << 23)
    assert bool(torch.isfinite(table[31, 0])) and not torch.equal(before, table[31, 0])


def begin_capture(worker, root):
    from isoexec.debug.refusal.capture import EngineCapture
    from isoexec.debug.refusal.weights import hash_tensors, resident_weights

    tensors, aliases = resident_weights(worker.model_runner.model.core_model)
    expected = hash_tensors((name, value) for name, value in tensors.items() if name not in aliases)
    worker._refusal_test_capture = EngineCapture(worker.model_runner, root, 1, {}, expected, {})


def end_capture(worker):
    return worker._refusal_test_capture.end()


def prepare(args):
    from isoexec import api
    from isoexec.checks import Refusal
    from isoexec.checks.handshake import _PROCESS_MODEL
    from isoexec.integrations.skyrl.audit import check_difference
    from isoexec.debug.refusal.replay import _finish_forcing, _install_forcing, _trainer_scores
    from isoexec.runtimes.eager.host import apply_trainer_env, install_trainer_kernels
    from isoexec.runtimes.megatron.hf_export import save_hf_weights
    from isoexec.runtimes.parallel import trivial_placement

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["ISOEXEC_REFUSAL_ROOT"] = str(Path(args.out) / "bundles")
    apply_trainer_env(args.model)
    install_trainer_kernels(args.model)
    from isoexec.runtimes.vllm.wrapper import model_config_for

    cfg = model_config_for(args.model)
    trainer = api.build(
        cfg, host="eager", placement=trivial_placement(side="trainer"), checkpoint=args.model, device="cuda"
    )
    prompt = list(range(10, 42))
    response = list(range(100, 112))
    lp, _ = _trainer_scores(trainer, prompt + response)
    trainer_lp = lp[len(prompt) - 1 :].unsqueeze(0)
    exported = Path(args.out) / args.case / "trainer-at-gate"
    exported.mkdir(parents=True)
    save_hf_weights(trainer, exported, args.model)
    shutil.copy2(Path(args.model) / "config.json", exported / "config.json")
    weight_bytes = sum(p.numel() * p.element_size() for p in trainer.parameters())
    del trainer
    _PROCESS_MODEL.clear()
    gc.collect()
    torch.cuda.empty_cache()

    from vllm import LLM, SamplingParams

    kwargs = {
        "model": args.model,
        "tokenizer": args.model,
        "skip_tokenizer_init": True,
        "tensor_parallel_size": 1,
        "dtype": "bfloat16",
        "max_model_len": 128,
        "max_num_batched_tokens": 128,
        "max_num_seqs": 1,
        "kv_cache_memory_bytes": 128 << 20,
        "disable_log_stats": True,
    }
    kwargs.update(
        api.register(
            "vllm",
            cfg=cfg,
            model=args.model,
            engine_kwargs=kwargs,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            cudagraph_mode=args.cudagraph,
        )
    )
    llm = LLM(**kwargs)
    llm.collective_rpc(partial(begin_capture, root=args.case))
    if args.case == "deterministic":
        llm.collective_rpc(perturb)
    elif args.case == "engine-weights":
        llm.collective_rpc(bitflip)
    elif args.case == "rope-constant":
        llm.collective_rpc(constant_bitflip)
    llm.collective_rpc(partial(_install_forcing, response=response, onset=0, bisect=False))
    try:
        with GraphReplayCounter() as graph_counter:
            output = llm.generate(
                [{"prompt_token_ids": prompt}],
                SamplingParams(
                    max_tokens=len(response), min_tokens=len(response), ignore_eos=True, temperature=0.0, logprobs=1
                ),
                use_tqdm=False,
            )[0].outputs[0]
    finally:
        llm.collective_rpc(_finish_forcing)
    assert list(output.token_ids) == response
    if args.cudagraph != "NONE":
        assert graph_counter.count >= len(response) - 1, graph_counter.count
        print(f"actual_cuda_graph_replays={graph_counter.count}", flush=True)
    engine_lp = torch.tensor([[entry[token].logprob for token, entry in zip(response, output.logprobs, strict=True)]])
    receipts = llm.collective_rpc(end_capture)
    for receipt in receipts:
        artifact = Path(receipt["artifact_dir"])
        first_step = json.loads((artifact / "trace.jsonl").read_text().splitlines()[0])
        request_id = first_step["request_ids"][0]
        (artifact / "request-outputs.jsonl").write_text(
            json.dumps(
                {
                    "request_id": request_id,
                    "session_id": "tiny",
                    "prompt_token_ids": prompt,
                    "output_token_ids": list(output.token_ids),
                }
            )
            + "\n"
        )
    if args.case == "transient":
        assert torch.equal(engine_lp, trainer_lp), "clean engine/trainer baseline failed"
        engine_lp[0, 3] += 0.125
    elif torch.equal(engine_lp, trainer_lp):
        raise AssertionError("test perturbation failed to create a real engine/trainer divergence")
    if args.case in ("engine-weights", "rope-constant"):
        assert receipts[0]["verdict"] == "corrupted-during-generation"
    else:
        assert receipts[0]["verdict"] == "clean"
    batch = {
        "sequences": torch.tensor([prompt + response]),
        "attention_mask": torch.ones(1, len(prompt + response)),
        "response_mask": torch.ones(1, len(response)),
        "loss_mask": torch.ones(1, len(response)),
        "rollout_logprobs": engine_lp,
        "uids": ["tiny"],
        "request_sessions": ["tiny"],
        "prompt_lengths": [len(prompt)],
        "response_lengths": [len(response)],
        "logprob_sequence_offset": len(prompt),
    }

    def save(path):
        shutil.copytree(exported, path, dirs_exist_ok=True)
        return {"format": "huggingface", "exact_gate_time": True}

    try:
        check_difference(
            (engine_lp - trainer_lp).abs().flatten(),
            batch=batch,
            trainer_logprobs=trainer_lp,
            context={
                "run_name": args.case,
                "step": 1,
                "model_path": args.model,
                "weight_bytes": weight_bytes,
                "engine_artifacts": [r["artifact_dir"] for r in receipts],
                "process_receipts": [r["process_receipt"] for r in receipts],
                "weight_hashes": [r["weight_hashes"] for r in receipts],
            },
            save_trainer_weights=save,
        )
    except Refusal as exc:
        print(str(exc), flush=True)
    else:
        raise AssertionError("gate did not refuse")
    bundles = list((Path(os.environ["ISOEXEC_REFUSAL_ROOT"]) / args.case).glob("step1-*"))
    assert len(bundles) == 1
    (Path(args.out) / args.case / "bundle-path.txt").write_text(str(bundles[0]))
    llm.llm_engine.engine_core.shutdown()


def replay(args):
    from isoexec.debug.refusal import replay as module

    if args.case == "deterministic":
        original = module._install_forcing

        def inject(worker, response, onset, bisect):
            perturb(worker)
            return original(worker, response, onset, bisect)

        module._install_forcing = inject
    bundle = (Path(args.out) / args.case / "bundle-path.txt").read_text()
    with GraphReplayCounter() as graph_counter:
        result = module.run(
            bundle,
            repeat=args.repeat,
            engine_weights=args.case in ("engine-weights", "rope-constant"),
            bisect=args.case != "transient",
            kv_cache_mib=128,
            with_trace=args.trace,
        )
    expected = "transient" if args.case == "transient" else "deterministic"
    assert result["counts"] == {expected: args.repeat}, result
    if args.case == "transient":
        assert result["cudagraph_mode"] == args.cudagraph, result
        if args.cudagraph != "NONE":
            assert graph_counter.count >= 11 * args.repeat, graph_counter.count
            print(f"actual_cuda_graph_replays={graph_counter.count}", flush=True)
    if args.case == "deterministic":
        assert result["sequences"][0]["bisect"]["stage"].startswith("layer1."), result
    elif args.case == "engine-weights":
        assert result["sequences"][0]["bisect"]["stage"] == "logits", result
    elif args.case == "rope-constant":
        assert result["sequences"][0]["bisect"]["stage"].startswith("layer0.attn."), result
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/local_storage/isoexec-bringup/models/tiny-qwen35-attn")
    parser.add_argument("--out", required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--case", choices=["deterministic", "transient", "engine-weights", "rope-constant"])
    parser.add_argument("--phase", choices=["prepare", "replay"])
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--cudagraph", choices=["NONE", "FULL_DECODE_ONLY"], default="NONE")
    args = parser.parse_args()
    if args.phase:
        (prepare if args.phase == "prepare" else replay)(args)
        return
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for case in ("deterministic", "transient", "engine-weights", "rope-constant"):
        for phase in ("prepare", "replay"):
            command = [
                sys.executable,
                __file__,
                "--model",
                args.model,
                "--out",
                args.out,
                "--repeat",
                str(args.repeat),
                "--case",
                case,
                "--phase",
                phase,
                "--cudagraph",
                args.cudagraph,
            ]
            with (Path(args.out) / f"{case}-{phase}.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    command = [
        sys.executable,
        __file__,
        "--model",
        args.model,
        "--out",
        args.out,
        "--repeat",
        str(args.repeat),
        "--case",
        "transient",
        "--phase",
        "replay",
        "--trace",
        "--cudagraph",
        args.cudagraph,
    ]
    with (Path(args.out) / "transient-trace-replay.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    print("PASS: deterministic, transient, weight/RoPE bit flips, real layer bisection, recorded schedule", flush=True)


if __name__ == "__main__":
    main()
