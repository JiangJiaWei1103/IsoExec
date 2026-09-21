#!/usr/bin/env python3
"""Stress the real verl/IsoExec Megatron trainer at TP4/EP8, without rollout.

Use the production Python environment and external build-cache environment first.
Run on eight otherwise idle GPUs, writing receipts outside the source workspace::

    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --standalone --nproc-per-node=8 \
        examples/validation/verl_megatron_memory_gpu.py --config resolved-config.yaml \
        --out /mnt/local_store/memory-check --microbatches 16 --steps 2 \
        --warm-lengths 256,1024,4096,8192 --ballast-gib 6.5

The defaults exercise 2,048 prompt plus 8,192 response tokens. The ballast represents
retained rollout-engine memory; it does not reproduce that engine's fragmentation
or weight-transfer allocations. A CPU configuration/PPO-boundary check is available
with CUDA_VISIBLE_DEVICES='' and --cpu-check (without torchrun).
"""

from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import timedelta
from functools import partial
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpu-check", action="store_true")
    p.add_argument("--ballast-gib", type=float, default=6.5)
    p.add_argument("--warm-lengths", default="", help="Optional increasing total lengths, e.g. 256,1024,4096,8192")
    p.add_argument("--prompt-tokens", type=int, default=2048)
    p.add_argument("--response-tokens", type=int, default=8192)
    p.add_argument(
        "--microbatches",
        type=int,
        default=1,
        help="Microbatch size stays1; production PPO minibatch32/DP2 means16 here",
    )
    p.add_argument("--steps", type=int, default=2, help="Includes first Adam allocation and a repeated warm update")
    p.add_argument(
        "--optimizer-total-steps", type=int, default=1350, help="Actual production driver-derived scheduler length"
    )
    return p


def configs(args):
    from omegaconf import OmegaConf, open_dict
    from verl.utils.config import omega_conf_to_dataclass

    cfg = OmegaConf.load(args.config)
    from isoexec.integrations.verl.training import prepare

    prepare(cfg)
    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.actor_rollout_ref.model, resolve=True))
    with open_dict(model_cfg):
        model_cfg.load_tokenizer = False
    model = omega_conf_to_dataclass(model_cfg)
    actor = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)
    actor.model_config = model
    engine = actor.engine
    engine.use_dynamic_bsz = actor.use_dynamic_bsz
    engine.micro_batch_size_per_gpu = actor.ppo_micro_batch_size_per_gpu
    engine.infer_micro_batch_size_per_gpu = cfg.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu
    engine.max_token_len_per_gpu = actor.ppo_max_token_len_per_gpu
    engine.infer_max_token_len_per_gpu = cfg.actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu
    engine.use_remove_padding = model.use_remove_padding
    engine.use_fused_kernels = model.use_fused_kernels
    actor.optim.total_training_steps = args.optimizer_total_steps
    require(
        (
            engine.tensor_model_parallel_size,
            engine.expert_model_parallel_size,
            engine.expert_tensor_parallel_size,
            engine.pipeline_model_parallel_size,
            engine.context_parallel_size,
        )
        == (4, 8, 1, 1, 1),
        "expected exact TP4/EP8/ETP1/PP1/CP1",
    )
    require(
        engine.micro_batch_size_per_gpu == engine.infer_micro_batch_size_per_gpu == 1,
        "expected training and scoring microbatch1",
    )
    require(engine.param_offload and engine.optimizer_offload, "expected parameter and optimizer offload")
    require(actor.optim.override_optimizer_config["optimizer_cpu_offload"], "expected native full CPU optimizer")
    require(
        actor.optim.override_optimizer_config["optimizer_offload_fraction"] == 1.0,
        "expected full optimizer CPU offload",
    )
    return cfg, model, actor


def batch(args, prompt, response, dp_rank=0, microbatches=1):
    import torch
    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu

    gen = torch.Generator(device="cpu").manual_seed(42 + dp_rank * 100003 + prompt + response)
    sequences = [torch.randint(32, 100000, (prompt + response,), generator=gen) for _ in range(microbatches)]
    nested = lambda values: torch.nested.as_nested_tensor(values, layout=torch.jagged)
    data = TensorDict(
        {
            "input_ids": nested(sequences),
            "prompts": nested([seq[:prompt] for seq in sequences]),
            "responses": nested([seq[prompt:] for seq in sequences]),
            "position_ids": nested([torch.arange(prompt + response) for _ in sequences]),
            "response_mask": nested([torch.ones(response, dtype=torch.bool) for _ in sequences]),
            "loss_mask": nested([torch.ones(response, dtype=torch.bool) for _ in sequences]),
            "advantages": nested([torch.ones(response) for _ in sequences]),
            "old_log_probs": nested([torch.full((response,), -1.0) for _ in sequences]),
        },
        batch_size=[microbatches],
    )
    tu.assign_non_tensor(
        data,
        temperature=1.0,
        use_dynamic_bsz=False,
        micro_batch_size_per_gpu=1,
        use_remove_padding=True,
        use_fused_kernels=False,
        max_response_len=response,
        global_batch_size=2 * microbatches,
        global_token_num=[prompt + response] * microbatches,
        calculate_entropy=False,
        calculate_sum_pi_squared=False,
    )
    return data


def cpu_check(args):
    import torch
    from verl.utils import tensordict_utils as tu
    from verl.workers.utils.losses import ppo_loss
    from isoexec.integrations.verl.scoring import packed_batch

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU check requires GPUs hidden")
    cfg, model, actor = configs(args)
    data = batch(args, args.prompt_tokens, args.response_tokens, microbatches=args.microbatches)
    ids, offsets, targets, temperature = packed_batch(data)
    require(ids.numel() == args.microbatches * (args.prompt_tokens + args.response_tokens), "wrong packed token count")
    tu.assign_non_tensor(data, dp_size=2, batch_num_tokens=2 * args.microbatches * args.response_tokens)
    values = torch.full((ids.numel(),), -1.0, requires_grad=True)
    output = {"log_probs": torch.nested.nested_tensor_from_jagged(values, offsets)}
    loss, _ = ppo_loss(actor, output, data)
    loss.backward()
    require(
        torch.isfinite(loss) and values.grad is not None and torch.isfinite(values.grad).all(),
        "invalid native PPO boundary gradient",
    )
    require(not torch.cuda.is_initialized(), "CPU check initialized CUDA")
    return {
        "status": "PASS",
        "cuda_initialized": False,
        "packed_tokens": ids.numel(),
        "response_tokens": args.response_tokens * args.microbatches,
        "ppo_loss": float(loss.detach()),
        "gradient_nonzero_count": int(values.grad.count_nonzero()),
        "model": model.local_path,
        "trainer_tp": 4,
        "trainer_ep": 8,
        "microbatch_size": 1,
        "microbatches": args.microbatches,
        "optimizer_total_steps": args.optimizer_total_steps,
    }


def gpu_run(args):
    # Set numerical environment before any CUDA context or NCCL communicator.
    from omegaconf import OmegaConf
    from isoexec.runtimes.environment import resolved_environment

    raw_config = OmegaConf.load(args.config)
    for key, value in resolved_environment(raw_config.actor_rollout_ref.model.path).items():
        os.environ[key] = str(value)
    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    require(int(os.environ["WORLD_SIZE"]) == 8, "GPU harness requires exactly eight ranks")
    torch.cuda.set_device(local_rank)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "rank": rank,
        "local_rank": local_rank,
        "status": "RUNNING",
        "phases": [],
        "ballast_gib": args.ballast_gib,
        "prompt_tokens": args.prompt_tokens,
        "response_tokens": args.response_tokens,
        "microbatch_size": 1,
        "microbatches_per_step": args.microbatches,
        "steps": args.steps,
        "warm_lengths": args.warm_lengths,
        "config_sha256": sha(args.config),
        "limitations": [
            "No rollout engine; ballast models retained footprint but not its allocator fragmentation.",
            "Synthetic tokens cover maximum sequence length, not every routing distribution.",
            f"Configured production PPO minibatch is32; this stress minibatch is{2 * args.microbatches}.",
        ],
    }

    def write():
        (out / f"rank{rank}.json").write_text(json.dumps(report, indent=2, default=str) + "\n")

    def tensor_bytes(collection):
        seen = {}

        def visit(value):
            if isinstance(value, torch.Tensor):
                store = value.untyped_storage()
                seen[(str(value.device), store.data_ptr())] = store.nbytes()
            elif isinstance(value, dict):
                for value in value.values():
                    visit(value)
            elif isinstance(value, (tuple, list, set)):
                for value in value:
                    visit(value)

        visit(collection)
        return sum(seen.values())

    def snapshot(name):
        torch.cuda.synchronize()
        from isoexec.ops.collectives.pik import gemm

        free, total = torch.cuda.mem_get_info()
        return {
            "name": name,
            "allocated": torch.cuda.memory_allocated(),
            "reserved": torch.cuda.memory_reserved(),
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "peak_reserved": torch.cuda.max_memory_reserved(),
            "device_free": free,
            "device_total": total,
            "gemm_workspace_active_bytes": tensor_bytes(getattr(gemm, "_WORKSPACE", {})),
            "gemm_workspace_retired_bytes": tensor_bytes(getattr(gemm, "_WORKSPACE_RETIRED", [])),
            "gemm_workspace_retired_collection_present": hasattr(gemm, "_WORKSPACE_RETIRED"),
        }

    @contextmanager
    def phase(name):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        entry = snapshot(name)
        start = time.monotonic()
        report["active_phase"] = name
        write()
        try:
            yield
        finally:
            entry["seconds"] = time.monotonic() - start
            try:
                entry["after"] = snapshot(name)
            except Exception as error:
                entry["memory_read_error"] = str(error)
            report["phases"].append(entry)
            write()

    try:
        from isoexec.runtimes.megatron.communicators import prepare_environment

        prepare_environment()
        dist.init_process_group(
            "cpu:gloo,cuda:nccl", timeout=timedelta(seconds=900), device_id=torch.device("cuda", local_rank)
        )
        cfg, model, actor = configs(args)
        from isoexec.integrations.verl.megatron import IsoExecMegatronEngine
        from isoexec.ops.collectives.pik import gemm
        from isoexec.integrations.verl import scoring

        report["sources"] = {
            name: {"path": str(module.__file__), "sha256": sha(module.__file__)}
            for name, module in [
                ("gemm", gemm),
                ("scoring", scoring),
                ("verl_megatron", sys.modules[IsoExecMegatronEngine.__module__]),
            ]
        }
        with phase("initialize"):
            engine = IsoExecMegatronEngine(model, actor.engine, actor.optim, actor.checkpoint)
            engine.initialize()
        from megatron.core import parallel_state as mpu

        require(
            (
                mpu.get_tensor_model_parallel_world_size(),
                mpu.get_expert_model_parallel_world_size(),
                mpu.get_data_parallel_world_size(),
            )
            == (4, 8, 2),
            "unexpected actual MCore topology",
        )
        report["actual_topology"] = {"tp": 4, "ep": 8, "dp": 2, "dp_rank": engine.get_data_parallel_rank()}
        with phase("reserve_sleeping_engine_ballast"):
            ballast = torch.empty(int(args.ballast_gib * (1 << 30)), dtype=torch.uint8, device="cuda")
            ballast.zero_()
        from verl.utils import tensordict_utils as tu
        from verl.workers.utils.padding import no_padding_2_padding
        from verl.workers.utils.losses import ppo_loss

        dp_rank = engine.get_data_parallel_rank()
        for length in [int(x) for x in args.warm_lengths.split(",") if x]:
            prompt = min(args.prompt_tokens, max(1, length // 2))
            response = length - prompt
            data = batch(args, prompt, response, dp_rank)
            tu.assign_non_tensor(data, calculate_entropy=True)
            with phase(f"warm_score_{length}"), engine.eval_mode():
                warm_output = engine.infer_batch(data, loss_function=None)
                require(
                    torch.isfinite(warm_output["model_output"]["log_probs"].values()).all(), "nonfinite warm scores"
                )
            del warm_output, data
            gc.collect()
        reports = []
        for step in range(args.steps):
            data = batch(args, args.prompt_tokens, args.response_tokens, dp_rank, microbatches=args.microbatches)
            tu.assign_non_tensor(data, calculate_entropy=True)
            with phase(f"step{step}_score_max"), engine.eval_mode():
                scores = engine.infer_batch(data, loss_function=None)
                prior = no_padding_2_padding(scores["model_output"]["log_probs"], data.to("cuda")).detach().cpu()
                require(torch.isfinite(prior).all(), "nonfinite old logprobs")
                entropy = scores["model_output"].get("entropy")
                require(
                    entropy is not None and torch.isfinite(entropy.values()).all(), "missing/nonfinite scoring entropy"
                )
            data["old_log_probs"] = torch.nested.as_nested_tensor(list(prior.unbind()), layout=torch.jagged)
            del scores
            tu.assign_non_tensor(data, calculate_entropy=False)
            with phase(f"step{step}_train_backward_optimizer"), engine.train_mode():
                trained = engine.train_batch(data, loss_function=partial(ppo_loss, config=actor))
                training_scores = (
                    no_padding_2_padding(trained["model_output"]["log_probs"], data.to("cuda")).detach().cpu()
                )
                require(torch.equal(prior, training_scores), "training forward logprobs differ from pre-update scores")
                grad = trained["metrics"].get("grad_norm")
                if grad is not None:
                    require(
                        float(grad) > 0 and torch.isfinite(torch.as_tensor(grad)), f"invalid optimizer gradnorm {grad}"
                    )
                report_step = {
                    "step": step,
                    "score_exact": True,
                    "verified_tokens": prior.numel(),
                    "grad_norm": None if grad is None else float(grad),
                    "loss": trained["loss"],
                }
                engine.lr_scheduler_step()
            reports.append(report_step)
            report["updates"] = reports
            del trained, data, prior, training_scores
            gc.collect()
            write()
        dist.barrier()
        report["final_memory"] = snapshot("completed")
        report["status"] = "PASS"
        report.pop("active_phase", None)
        write()
        if rank == 0:
            print(
                json.dumps(
                    {
                        "status": "PASS",
                        "ranks": 8,
                        "updates": args.steps,
                        "tokens_per_microbatch": args.prompt_tokens + args.response_tokens,
                        "ballast_gib": args.ballast_gib,
                        "out": str(out),
                    }
                ),
                flush=True,
            )
        del ballast
        dist.destroy_process_group()
        return 0
    except Exception as error:
        report["status"] = "FAIL"
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        report["traceback"] = traceback.format_exc()
        write()
        print(
            f"RANK{rank} FAILED in {report.get('active_phase')}: {type(error).__name__}: {error}",
            file=sys.stderr,
            flush=True,
        )
        raise


def main():
    args = parser().parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    require(
        args.prompt_tokens >= 1 and args.response_tokens >= 1 and args.microbatches >= 1 and args.steps >= 1,
        "positive lengths/counts required",
    )
    require(args.ballast_gib >= 0, "negative ballast not allowed")
    if args.cpu_check:
        receipt = cpu_check(args)
        (args.out / "cpu-check.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt, indent=2))
        return 0
    return gpu_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
