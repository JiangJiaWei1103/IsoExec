#!/usr/bin/env python3
"""Prepare or run verl DAPO with IsoExec or native Megatron/vLLM.

Source the validated environment first. Preparation resolves Hydra on CPU;
training requires its unchanged preparation receipt. Ray remains externally managed.
"""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
from run_verl_qwen35_compare import (  # noqa: E402
    INHERITED, digest, extract_resolved_config, literal, prewarm_cuda_utils,
    source_receipt, write_json,
)


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--build-cache", type=Path,
                        help="Explicitly reuse a completed external cache with unchanged numerical source/ABI")
    parser.add_argument("--rollout-memory-fraction", type=float, default=0.45)
    parser.add_argument("--steps", type=int, default=None,
                        help="Native training-step cap; omitted keeps the full ten-epoch run")
    parser.add_argument("--implementation", choices=("isoexec", "native"), default="isoexec")
    parser.add_argument("--native-sequence-parallel", action="store_true",
                        help="Explicit native-only exception: enable sequence parallelism required by native TP4 MoE")
    return parser


def parse_arguments(argv=None):
    parser = argument_parser()
    args = parser.parse_args(argv)
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.native_sequence_parallel and args.implementation != "native":
        parser.error("--native-sequence-parallel requires --implementation native")
    return parser, args


def isolate_implementation_environment(env: dict[str, str], implementation: str) -> None:
    """Select the plugin explicitly and keep the native arm free of IsoExec flags."""
    if implementation == "native":
        for key in list(env):
            if key.startswith("ISOEXEC_") or key in {"ISOEXEC", "PIK_CACHE"}:
                del env[key]
    env["VLLM_PLUGINS"] = "isoexec" if implementation == "isoexec" else ""


def main() -> int:
    parser, args = parse_arguments()
    isoexec_enabled = args.implementation == "isoexec"
    mounted = Path("/mnt/local_store").resolve(strict=True)
    out = args.out_root.resolve()
    if not out.is_relative_to(mounted):
        parser.error("--out-root must be beneath /mnt/local_store")
    if not 0 < args.rollout_memory_fraction < 1:
        parser.error("--rollout-memory-fraction must be between zero and one")
    cache = args.build_cache.resolve(strict=True) if args.build_cache else out / "build"
    if not cache.is_relative_to(mounted) or (args.build_cache and not cache.is_dir()):
        parser.error("--build-cache must be an existing directory beneath /mnt/local_store")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run.log").exists() or (out / "exit.json").exists():
        parser.error("run already launched; use a fresh --out-root")
    repo = Path(__file__).resolve().parents[2]
    verl = Path("/home/ray/default/verl")
    model = mounted / "isoexec-bringup/models/Qwen3.5-35B-A3B-Base"
    data = mounted / "skyrl-mtp/production/data"
    train, val = data / "dapo-math-17k-cleaned.parquet", data / "aime-2024-cleaned.parquet"
    example = verl / "verl/experimental/one_step_off_policy/shell/dapo_7b_math_megatron_colocate.sh"
    netrc = mounted / "secrets/verl-compare.netrc"
    for path in (model / "config.json", train, val, example, netrc):
        if not path.is_file():
            parser.error(f"required input missing: {path}")
    identity_path = out / "identity.json"
    if identity_path.exists():
        identity = json.loads(identity_path.read_text())
    else:
        token = uuid.uuid4().hex[:12]
        identity = {"run_id": token, "namespace": f"verl-dapo35-{token}",
                    "experiment_name": f"qwen35-35b-{args.implementation}-dapo-{token}",
                    "implementation": args.implementation}
        write_json(identity_path, identity)
    if identity.get("implementation", "isoexec") != args.implementation:
        parser.error("prepared run belongs to another implementation; use a fresh --out-root")
    env = {key: os.environ[key] for key in INHERITED if key in os.environ}
    env.pop("NVTE_FLASH_ATTN", None)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", os.defpath)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(
        [str(verl), str(repo), *filter(None, env.get("PYTHONPATH", "").split(os.pathsep))]))
    directories = {
        **{f"ISOEXEC_{family.upper()}_SM90_BUILD_DIR": cache / family
           for family in ("moe", "gdn", "norms", "conv", "logprobs", "rope")},
        "TRITON_CACHE_DIR": cache / "triton", "TORCH_EXTENSIONS_DIR": cache / "torch",
        "TORCHINDUCTOR_CACHE_DIR": cache / "inductor", "PIK_CACHE": cache / "pik",
        "FLASHINFER_WORKSPACE_BASE": cache / "flashinfer", "ISOEXEC_MM_CUBLASLT_CACHE": cache / "cublaslt",
        "CUDA_CACHE_PATH": cache / "cuda", "XDG_CACHE_HOME": cache / "xdg",
        "TORCH_HOME": cache / "torch-home", "PYTHONPYCACHEPREFIX": cache / "pycache",
        "WANDB_DIR": out / "wandb", "WANDB_CACHE_DIR": out / "wandb-cache",
        "WANDB_CONFIG_DIR": out / "wandb-config", "WANDB_DATA_DIR": out / "wandb-data",
        "TMPDIR": mounted / "vp-tmp" / identity["run_id"],
        "ISOEXEC_SCORE_FAILURE_DIR": out / "score-failure",
    }
    if not isoexec_enabled:
        directories = {key: path for key, path in directories.items()
                       if not key.startswith("ISOEXEC_") and key != "PIK_CACHE"}
    for key, path in directories.items():
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "CUDA_VISIBLE_DEVICES": "" if args.prepare_only else "0,1,2,3,4,5,6,7",
        "RAY_ADDRESS": "auto", "RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0",
        "TRANSFER_QUEUE_RAY_NAMESPACE": identity["namespace"], "NETRC": str(netrc),
        "WANDB_ENTITY": "zander-jiang", "WANDB_PROJECT": "isoexec-verl-qwen35-35b-dapo",
        "WANDB_RUN_ID": identity["run_id"], "WANDB_NAME": identity["experiment_name"],
        "WANDB_MODE": "online", "VERL_FILE_LOGGER_PATH": str(out / "metrics.jsonl"),
    })
    isolate_implementation_environment(env, args.implementation)
    runtime_env = {key: value for key, value in env.items()
                   if key not in {"RAY_ADDRESS", "CUDA_VISIBLE_DEVICES"}}
    settings = {
        "data.train_files": [str(train)], "data.val_files": [str(val)],
        "data.prompt_key": "prompt", "data.train_batch_size": 128,
        "data.max_prompt_length": 2048, "data.max_response_length": 8192,
        "data.truncation": "left", "data.filter_overlong_prompts": True, "data.seed": 42,
        "actor_rollout_ref.model.path": str(model), "actor_rollout_ref.model.enable_isoexec": isoexec_enabled,
        "actor_rollout_ref.model.use_remove_padding": True, "actor_rollout_ref.model.use_fused_kernels": False,
        "actor_rollout_ref.actor.ppo_mini_batch_size": 32,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.actor.use_dynamic_bsz": False,
        "actor_rollout_ref.actor.use_kl_loss": False, "actor_rollout_ref.actor.kl_loss_coef": 0.0,
        "actor_rollout_ref.actor.clip_ratio_low": 0.2, "actor_rollout_ref.actor.clip_ratio_high": 0.28,
        "actor_rollout_ref.actor.clip_ratio_c": 10.0, "actor_rollout_ref.actor.entropy_coeff": 0.0,
        "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
        "actor_rollout_ref.actor.optim.lr": 1e-6, "actor_rollout_ref.actor.optim.lr_warmup_steps": 10,
        "actor_rollout_ref.actor.optim.weight_decay": 0.1, "actor_rollout_ref.actor.optim.clip_grad": 1.0,
        "actor_rollout_ref.actor.optim.use_precision_aware_optimizer": True,
        "actor_rollout_ref.actor.megatron.tensor_model_parallel_size": 4,
        "actor_rollout_ref.actor.megatron.expert_model_parallel_size": 8,
        "actor_rollout_ref.actor.megatron.expert_tensor_parallel_size": 1,
        "actor_rollout_ref.actor.megatron.pipeline_model_parallel_size": 1,
        "actor_rollout_ref.actor.megatron.context_parallel_size": 1,
        "actor_rollout_ref.actor.megatron.sequence_parallel": args.native_sequence_parallel,
        "actor_rollout_ref.actor.megatron.param_offload": True,
        "actor_rollout_ref.actor.megatron.optimizer_offload": True,
        "actor_rollout_ref.actor.megatron.use_mbridge": True,
        "actor_rollout_ref.actor.megatron.vanilla_mbridge": False,
        "actor_rollout_ref.actor.megatron.use_remove_padding": True,
        "actor_rollout_ref.actor.megatron.dtype": "bfloat16", "actor_rollout_ref.actor.megatron.seed": 42,
        "actor_rollout_ref.actor.megatron.override_transformer_config": {
            "recompute_granularity": "full", "recompute_method": "uniform", "recompute_num_layers": 1},
        "actor_rollout_ref.rollout.name": "vllm", "actor_rollout_ref.rollout.tensor_model_parallel_size": 8,
        "actor_rollout_ref.rollout.n": 16, "actor_rollout_ref.rollout.dtype": "bfloat16",
        "actor_rollout_ref.rollout.gpu_memory_utilization": args.rollout_memory_fraction,
        "actor_rollout_ref.rollout.max_model_len": 10240, "actor_rollout_ref.rollout.max_num_seqs": 512,
        "actor_rollout_ref.rollout.max_num_batched_tokens": 10240,
        "actor_rollout_ref.rollout.enable_chunked_prefill": False,
        "actor_rollout_ref.rollout.enable_prefix_caching": False,
        "actor_rollout_ref.rollout.free_cache_engine": True, "actor_rollout_ref.rollout.enforce_eager": False,
        "actor_rollout_ref.rollout.calculate_log_probs": True, "actor_rollout_ref.rollout.logprobs_mode": "raw_logprobs",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz": False,
        "actor_rollout_ref.rollout.temperature": 1.0, "actor_rollout_ref.rollout.top_p": 1.0,
        "actor_rollout_ref.rollout.top_k": -1, "actor_rollout_ref.rollout.seed": 42,
        "actor_rollout_ref.rollout.full_determinism": False,
        "actor_rollout_ref.rollout.val_kwargs": {"temperature": 1.0, "top_p": 0.7, "top_k": -1,
                                                "do_sample": True, "n": 1},
        "algorithm.adv_estimator": "grpo", "algorithm.use_kl_in_reward": False,
        "algorithm.kl_ctrl.kl_coef": 0.0,
        "algorithm.rollout_correction.bypass_mode": False,
        "reward.reward_manager.name": "dapo",
        "trainer.logger": ["console", "file", "wandb"], "trainer.project_name": env["WANDB_PROJECT"],
        "trainer.experiment_name": identity["experiment_name"], "trainer.n_gpus_per_node": 8,
        "trainer.nnodes": 1, "trainer.total_epochs": 10, "trainer.total_training_steps": args.steps,
        "trainer.use_v1": True,
        "trainer.save_freq": -1, "trainer.test_freq": 10, "trainer.val_before_train": False,
        "trainer.resume_mode": "disable", "trainer.default_local_dir": str(out / "checkpoints"),
        "trainer.log_val_generations": 10,
        "ray_kwargs.ray_init.runtime_env.py_executable": sys.executable,
    }
    if args.steps is not None:
        # The native driver replaces optim.total_training_steps with the run cap.
        # Keep this recipe's production decay horizon, including ten warmup steps;
        # MCore requires lr_warmup_steps < lr_decay_steps even for constant decay.
        settings["actor_rollout_ref.actor.optim.lr_decay_steps"] = 1350
    additions = {
        "actor_rollout_ref.actor.optim.override_optimizer_config": {
            "optimizer_cpu_offload": True, "optimizer_offload_fraction": 1.0,
            "overlap_cpu_optimizer_d2h_h2d": True},
        "algorithm.filter_groups": {"enable": True, "metric": "acc", "max_inflight_gen_batches": 1},
        "reward.reward_kwargs": {"overlong_buffer_cfg": {"enable": True, "len": 4096,
                                "penalty_factor": 1.0, "log": False}, "max_resp_len": 8192},
        "actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config": {
            "mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_num_of_warmups": 1},
        "actor_rollout_ref.rollout.engine_kwargs.vllm.mamba_ssm_cache_dtype": "float32",
        "ray_kwargs.ray_init.address": "auto", "ray_kwargs.ray_init.namespace": identity["namespace"],
        "ray_kwargs.ray_init.runtime_env.env_vars": runtime_env,
    }
    command = [sys.executable, "-m", "verl.trainer.main_ppo", "--config-name=ppo_megatron_trainer",
               *(f"{key}={literal(value)}" for key, value in settings.items()),
               *(f"++{key}={literal(value)}" for key, value in additions.items())]
    sources = {"isoexec": source_receipt(repo), "verl": source_receipt(verl)}
    recipe = {"command": command, "launcher_sha256": digest(Path(__file__)),
              "example_sha256": digest(example), "sources": sources,
              "model_config_sha256": digest(model / "config.json"),
              "data_sha256": {"train": digest(train), "val": digest(val)}}
    recipe_sha = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    if not args.prepare_only:
        proof_path, resolved = out / "prepare-exit.json", out / "resolved-config.yaml"
        if not proof_path.is_file() or not resolved.is_file():
            parser.error("run --prepare-only before training")
        proof = json.loads(proof_path.read_text())
        if (proof.get("exit_code") != 0 or proof.get("recipe_sha256") != recipe_sha
                or proof.get("resolved_config_sha256") != digest(resolved)):
            parser.error("preparation/source/config changed; repeat --prepare-only")
    write_json(out / "source-receipts.json", sources)
    write_json(out / "environment.json", {"driver": env, "ray_workers": runtime_env})
    write_json(out / "manifest.json", {**identity, **recipe, "created_utc": datetime.now(UTC).isoformat(),
               "implementation": args.implementation, "step_cap": args.steps,
               "comparison_exceptions": ([{
                   "setting": "actor_rollout_ref.actor.megatron.sequence_parallel",
                   "isoexec_value": False, "native_value": True,
                   "reason": "Explicit native-only option; installed Megatron requires sequence parallelism for TP4 MoE training."
               }] if args.native_sequence_parallel else []),
               "scheduler": {"lr_warmup_steps": 10,
                             "explicit_lr_decay_steps": 1350 if args.steps is not None else None,
                             "note": "Capped runs retain the production decay horizon; native total_training_steps follows the cap. "
                                     "The resolved constant LR and weight-decay schedules match production through the first ten steps."},
               "cwd": str(out), "build_cache": str(cache), "cache_reuse_requested": bool(args.build_cache),
               "recipe_source": str(example), "deployment_changes": [
                   "35B-A3B-Base checkpoint and existing cleaned DAPO/AIME data",
                   "8 H100; TP4 EP8 ETP1 PP1 CP1;128 prompts instead of512;micro1 instead of2",
                   ("IsoExec trainer/engine and strict raw sampled-logprob equality gate" if isoexec_enabled
                    else "Native Megatron/vLLM; IsoExec disabled and no vLLM plugin"),
                   "Full V1 DAPO group filtering by acc, one inflight generation batch",
                   "CPU precision-aware optimizer;vLLM TP8,maxseq512,explicit memory fraction",
                   f"Native step cap {args.steps}; ten epochs; checkpoints off; fresh run; validation every ten steps",
               ]})
    (out / "command.txt").write_text(shlex.join(command) + "\n")
    print(f"{'prepare' if args.prepare_only else 'train'}: {out}", flush=True)
    if args.prepare_only:
        write_json(out / "prepare-exit.json", {"exit_code": None})
        with (out / "prepare.stdout.log").open("w") as stdout, (out / "prepare.stderr.log").open("w") as stderr:
            result = subprocess.run([*command, "--cfg", "job", "--resolve"], cwd=out,
                                    env=env, stdout=stdout, stderr=stderr)
        if result.returncode == 0:
            extract_resolved_config(out / "prepare.stdout.log", out / "resolved-config.yaml")
        write_json(out / "prepare-exit.json", {"exit_code": result.returncode,
                   "recipe_sha256": recipe_sha, "resolved_config_sha256":
                   digest(out / "resolved-config.yaml") if result.returncode == 0 else None})
        return result.returncode
    prewarm_cuda_utils(out, env)
    with (out / "run.log").open("x") as log:
        child = subprocess.Popen(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
        write_json(out / "pid.json", {"launcher_pid": os.getpid(), "driver_pid": child.pid,
                   "utc": datetime.now(UTC).isoformat(), "namespace": identity["namespace"]})
        returncode = child.wait()
    write_json(out / "exit.json", {"exit_code": returncode, "utc": datetime.now(UTC).isoformat()})
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
