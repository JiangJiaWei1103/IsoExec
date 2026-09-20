"""Actual SkyRL worker PPO timing with representative recorded tokens and synthetic controls."""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

from performance_common import (
    digest,
    external,
    positive,
    validate_import_origins,
    write_json,
)
from ppo_common import validate_fixture, validate_ppo_manifest


def native_counters(optimizer, *, initialized=False):
    """Untimed complete CPU-Adam ownership and advancement verification."""
    values = {}
    for group, opt in enumerate(getattr(optimizer, "chained_optimizers", [optimizer])):
        hdo = opt.optimizer
        parameters = [p for item in hdo.param_groups for p in item["params"]]
        if len(set(parameters)) != len(parameters) or not parameters:
            raise ValueError("empty or duplicate native optimizer ownership")
        expected = set(parameters)
        if set(hdo.gpu_params_map_cpu_copy) != expected or set(hdo.state) - expected:
            raise ValueError("native CPU master/HDO state ownership is incomplete or extraneous")
        masters = [p for sub in hdo.cpu_optimizers for item in sub.param_groups for p in item["params"]]
        if len(set(masters)) != len(masters) or set(masters) != set(hdo.gpu_params_map_cpu_copy.values()):
            raise ValueError("native CPU Adam parameter coverage differs from HDO ownership")
        for sub in hdo.cpu_optimizers:
            for item in sub.param_groups:
                for master in item["params"]:
                    parameter = hdo.cpu_copys_map_gpu_param[master]
                    if hdo.gpu_params_map_cpu_copy.get(parameter) is not master:
                        raise ValueError("native CPU master ownership is not bijective")
                    state = hdo.state.get(parameter, {})
                    substate = sub.state.get(master, {})
                    if initialized and ("step" not in state or substate is not state):
                        raise ValueError("native Adam state/counter missing or HDO state alias differs")
                    if "step" not in state and state:
                        raise ValueError("native optimizer state lacks step counter")
                    step = state.get("step", 0)
                    if hasattr(step, "item"):
                        step = step.item()
                    if not isinstance(step, (float, int)) or not math.isfinite(step) or int(step) != step:
                        raise ValueError("invalid native Adam step counter")
                    values[(group, id(parameter))] = int(step)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "config", "inputs", "out", "reference"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--create-reference", action="store_true")
    parser.add_argument("--warmup-updates", type=positive, default=1)
    parser.add_argument("--measured-updates", type=positive, default=2)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    manifest = validate_ppo_manifest(args.manifest)
    inputs, production = validate_fixture(args.inputs, args.config)
    out, reference = external(args.out), external(args.reference)
    if args.validate_only:
        print("CPU fixture/source validation passed; no runtime imported")
        return
    if os.environ.get("PERFORMANCE_GPU_EXECUTION") != "explicit-launcher-request":
        raise ValueError("GPU execution requires reviewed launcher and explicit allocation")

    import ray
    import torch
    import torch.distributed as dist
    from examples.train.algorithms.dapo.main_dapo import DAPOConfig
    from isoexec.integrations.skyrl.config import resolve
    from isoexec.integrations.skyrl.scoring import _find_isoexec_stage
    from isoexec.debug.refusal.weights import record_trainer_sync
    from megatron.core import parallel_state as mpu
    from omegaconf import OmegaConf
    from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch
    from skyrl.backends.skyrl_train.utils.ppo_utils import (
        apply_loss_reduction_to_advantages_minibatch,
    )
    from skyrl.backends.skyrl_train.workers.megatron.megatron_worker import (
        MegatronPolicyWorkerBase,
    )
    from skyrl.train.dataset.preprocess import (
        convert_prompts_responses_to_batch_tensors,
    )

    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 8 or ray.is_initialized():
        raise ValueError("requires fresh eight-rank torchrun processes, with no Ray runtime connection")
    torch.set_num_threads(24)
    cfg = DAPOConfig.from_dict_config(OmegaConf.create(production))
    resolve(cfg)
    # Use the real constructor. Only its Ray per-actor device-mask assumption
    # needs translation to torchrun; no class method or numerical call is patched.
    unset = {key: os.environ.pop(key) for key in list(os.environ) if key.startswith("RAY_EXPERIMENTAL_NOSET_")}
    try:
        worker = MegatronPolicyWorkerBase(cfg=cfg.trainer, world_size=8, rank=rank, local_rank=local_rank,
            master_addr=os.environ["MASTER_ADDR"], master_port=int(os.environ["MASTER_PORT"]),
            sequence_parallel_size=cfg.trainer.policy.sequence_parallel_size, record_memory=False)
    finally:
        os.environ.update(unset)
        os.environ["LOCAL_RANK"] = str(local_rank)
    if ray.is_initialized():
        raise RuntimeError("native worker construction unexpectedly connected Ray")
    worker.init_worker_process_group()
    control = dist.new_group(backend="gloo", timeout=timedelta(minutes=30))
    dp_rank, tp_rank = mpu.get_data_parallel_rank(), mpu.get_tensor_model_parallel_rank()
    horizon = cfg.trainer.max_training_steps * (cfg.trainer.train_batch_size // cfg.trainer.policy_mini_batch_size) * cfg.trainer.update_epochs_per_batch
    worker.init_model(cfg.trainer.policy.model.path, num_training_steps=horizon)
    stage = _find_isoexec_stage(worker.actor_module)
    if stage is None or worker.empty_cuda_cache is not True or not worker.cfg.use_expandable_segments:
        raise ValueError("native worker policies disagree with the reviewed production configuration")
    record_trainer_sync(stage, "ppo-performance:0", run_name="ppo-timing")
    rank_dir = out / f"rank{rank}"
    rank_dir.mkdir(parents=True, exist_ok=False)

    rows = inputs["requests"]
    prompts = [row["prompt_token_ids"] for row in rows]
    responses = [row["output_token_ids"] for row in rows]
    if worker.tokenizer.pad_token_id is None:
        raise ValueError("production tokenizer has no pad token")
    sequences, attention, response_mask, rewards, loss_mask, _, _ = convert_prompts_responses_to_batch_tensors(
        worker.tokenizer.pad_token_id, prompts, responses,
        [[0.0] * len(row) for row in responses], [[1] * len(row) for row in responses])
    signs = torch.tensor([1.0 if int(row["session_id"].rsplit("_", 1)[1]) % 2 else -1.0 for row in rows], device="cpu")
    advantages = apply_loss_reduction_to_advantages_minibatch(
        signs[:, None] * response_mask, loss_mask, cfg.trainer.algorithm.loss_reduction,
        cfg.trainer.micro_train_batch_size_per_gpu, cfg.trainer.algorithm.max_seq_len)
    batch = TrainingInputBatch({"sequences": sequences, "attention_mask": attention,
        "response_mask": response_mask, "loss_mask": loss_mask, "advantages": advantages,
        "rewards": rewards, "action_log_probs": torch.zeros_like(advantages),
        "rollout_logprobs": torch.zeros_like(advantages), "base_action_log_probs": None,
        "returns": None, "values": None, "rollout_expert_indices": None, "router_padding_mask": None})
    batch.metadata = {"response_length": response_mask.shape[1]}
    data = batch.chunk(len(batch) // 2)[dp_rank]
    input_sha = digest(args.inputs)
    if args.create_reference:
        # This private native scoring method has no production weight-sync gate.
        # It is a new fixture reference, not an engine/trainer equality check;
        # no transport receipt is fabricated to satisfy public scoring guards.
        scores = worker._forward_logprobs(data)
        if scores.shape != data["response_mask"].shape or not torch.isfinite(scores).all():
            raise ValueError("reference score shape/nonfinite mismatch")
        raw_sha = hashlib.sha256(scores.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        signatures = [None] * 8
        dist.all_gather_object(signatures, {"dp": dp_rank, "sha256": raw_sha}, group=control)
        if len({row["sha256"] for row in signatures if row["dp"] == dp_rank}) != 1:
            raise ValueError("TP peers produced different fixture reference bytes")
        if tp_rank == 0:
            reference.mkdir(parents=True, exist_ok=True)
            target = reference / f"dp{dp_rank}.pt"
            if target.exists():
                raise ValueError("refusing existing reference scores")
            torch.save({"scores": scores, "input_sha256": input_sha, "dp_rank": dp_rank,
                        "source_manifest_sha256": digest(args.manifest), "raw_scores_sha256": raw_sha}, target)
        dist.barrier(group=control)
    payload = torch.load(reference / f"dp{dp_rank}.pt", map_location="cpu", weights_only=True)
    scores = payload["scores"]
    if payload["input_sha256"] != input_sha or payload["dp_rank"] != dp_rank or scores.shape != data["response_mask"].shape:
        raise ValueError("reference scores do not match the exact fixture/DP layout")
    if not torch.isfinite(scores).all() or hashlib.sha256(scores.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() != payload["raw_scores_sha256"]:
        raise ValueError("reference score bytes changed or are nonfinite")
    data["action_log_probs"] = scores
    data["rollout_logprobs"] = scores.clone()
    del batch, sequences, attention, response_mask, rewards, loss_mask, advantages, prompts, responses
    for chunk in worker.actor_module:
        chunk.zero_grad_buffer()
    worker.optimizer.zero_grad()
    workspace = [torch.backends.cuda.cublas_workspace_size(), torch.backends.cuda.cublaslt_workspace_size()]
    expected_workspace = [32 << 20, 1 << 20] if manifest["variant"] == "old-recorded" else [128 << 10, 1 << 10]
    if workspace != expected_workspace:
        raise ValueError(f"unexpected effective workspace: {workspace}")
    setup = {"rank": rank, "tp_rank": tp_rank, "dp_rank": dp_rank, "variant": manifest["variant"],
        "input_sha256": input_sha, "manifest_sha256": digest(args.manifest), "config_sha256": digest(args.config),
        "reference_sha256": digest(reference / f"dp{dp_rank}.pt"), "reference_source": payload["source_manifest_sha256"],
        "workspace_bytes": workspace, "threads": torch.get_num_threads(), "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "native_worker_constructor": True, "native_worker_init_process_groups": True, "native_worker_init_model": True,
        "native_forward_backward_and_optim_step": True, "empty_cuda_cache": worker.empty_cuda_cache,
        "expandable_segments": worker.cfg.use_expandable_segments, "scheduler_horizon": horizon,
        "sample_count_per_dp": len(data), "global_response_tokens": sum(len(row["output_token_ids"]) for row in rows),
        "diagnostics": manifest["updates"], "warmup_updates": args.warmup_updates, "measured_updates": args.measured_updates,
        "scope": "actual PPO runtime with recorded tokens and synthetic controls; no historical numerical replay or full production throughput claim",
        "origins": validate_import_origins(manifest, sys.modules)}
    write_json(rank_dir / "setup.json", setup)
    before = native_counters(worker.optimizer)
    results = []
    for update in range(args.warmup_updates + args.measured_updates):
        dist.barrier(group=control)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        output = worker.forward_backward(data, loss_fn="dual_clip")
        backward_finished = time.perf_counter()
        grad_norm = worker.optim_step()
        optimizer_finished = time.perf_counter()
        torch.cuda.synchronize()
        finished = time.perf_counter()
        elapsed = finished - started
        after = native_counters(worker.optimizer, initialized=True)
        if not after or any(value != before.get(key, 0) + 1 for key, value in after.items()) or before.keys() - after.keys():
            raise ValueError("native Adam did not advance every observed parameter exactly once")
        before = after
        if grad_norm is None or not math.isfinite(float(grad_norm)) or grad_norm <= 0:
            raise ValueError("PPO control produced skipped/nonfinite/zero-gradient update")
        if any(not math.isfinite(float(value)) for value in output.metrics.values()):
            raise ValueError("nonfinite PPO metric")
        row = {"rank": rank, "update": update + 1, "warmup": update < args.warmup_updates,
               "seconds": elapsed, "forward_backward_host_seconds": backward_finished - started,
               "optim_step_host_seconds": optimizer_finished - backward_finished,
               "final_sync_seconds": finished - optimizer_finished,
               "grad_norm": float(grad_norm), "metrics": output.metrics,
               "native_counter_count": len(after), "peak_gpu_bytes": torch.cuda.max_memory_allocated()}
        peers = [None] * 8
        dist.all_gather_object(peers, row, group=control)
        results.append(row)
        write_json(rank_dir / "updates.json", results)
        if rank == 0:
            write_json(out / f"update{update + 1}.json", peers)
            print(json.dumps({"update": update + 1, "warmup": row["warmup"], "max_rank_seconds": max(p["seconds"] for p in peers),
                              "phase_scope": "per-rank host method intervals; no added boundary CUDA sync; do not sum cross-rank phase maxima"}), flush=True)
    write_json(rank_dir / "summary.json", {"status": "completed", "setup": setup, "updates": results,
                                           "final_origins": validate_import_origins(manifest, sys.modules)})
    dist.barrier(group=control)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
