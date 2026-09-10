#!/usr/bin/env python3
"""Run native verl GRPO training steps with mandatory IsoExec score checks.

Source the bootstrap environment first. Ray must already be running; this
launcher does not manage its lifecycle. GPU allocation uses Ray's resource pool.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/mnt/local_store/isoexec-bringup"))
    parser.add_argument("--model", type=Path, help="checkpoint override; defaults to the prepared Qwen3.5-9B")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--run-tag", help="Optional artifact/run-name suffix; letters, digits, hyphen, underscore")
    parser.add_argument("--response-length", type=int, default=512)
    parser.add_argument("--prompt-length", type=int, default=1024)
    parser.add_argument("--wandb", action="store_true", help="Log the real native training run to W&B")
    parser.add_argument("--backend", choices=["fsdp", "fsdp2", "megatron"], required=True)
    parser.add_argument("--rollout", choices=["vllm", "sglang"], required=True)
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--tp", type=int, default=2, help="Trainer tensor parallel size")
    parser.add_argument("--rollout-tp", type=int, help="Rollout TP; defaults to trainer TP")
    parser.add_argument("--ep", type=int, default=1, help="Megatron trainer expert parallel size; rollout stays EP1")
    parser.add_argument(
        "--trainer-offload",
        action="store_true",
        help="Use native Megatron parameter and optimizer CPU offload between phases",
    )
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--token-budget", type=int, default=2048)
    parser.add_argument("--rollout-memory-fraction", type=float)
    parser.add_argument("--rollout-token-budget", type=int, default=8192, help="vLLM prefill token capacity")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.rollout_tp is None:
        args.rollout_tp = args.tp
    if args.rollout_tp < 1 or args.gpus % args.rollout_tp:
        parser.error("GPU count must be divisible by positive rollout TP")
    if args.rollout_memory_fraction is None:
        args.rollout_memory_fraction = 0.35 if (args.backend, args.rollout) == ("megatron", "vllm") else 0.4
    if args.rollout_token_budget < 1:
        parser.error("--rollout-token-budget must be positive")
    if not 0 < args.rollout_memory_fraction < 1:
        parser.error("--rollout-memory-fraction must be between zero and one")
    if (
        args.gpus % args.tp
        or min(args.gpus, args.tp, args.steps, args.token_budget, args.response_length, args.prompt_length) < 1
    ):
        parser.error("positive sizes required, with GPU count divisible by TP")
    root = args.root.resolve()
    if not Path("/mnt/local_store").is_dir() or not root.is_relative_to(Path("/mnt/local_store").resolve()):
        parser.error("--root must be under mounted /mnt/local_store")
    model = args.model.resolve() if args.model is not None else root / "models/Qwen3.5-9B"
    data = root / "datasets/gsm8k"
    for file in [model / "config.json", data / "train.parquet", data / "test.parquet"]:
        if not file.is_file():
            parser.error(f"missing {file}; run tools/prepare_validation_data.py first")
    lane = f"{args.backend}-{args.rollout}-{'eager' if args.eager else 'graphs'}"
    if args.model is not None:
        lane = f"{model.name.lower()}-{lane}"
    if args.run_tag:
        if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in args.run_tag):
            parser.error("--run-tag may contain only letters, digits, hyphen and underscore")
        lane = f"{lane}-{args.run_tag}"
    output = root / ("dry-runs" if args.dry_run else "verl") / lane
    output.mkdir(parents=True, exist_ok=True)
    previous = [output / name for name in ("gate.json", "metrics.jsonl", "config.yaml", "invocation.json", "diagnostics")]
    if not args.dry_run and any(path.exists() for path in previous):
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        archive = output / "previous" / stamp
        archive.mkdir(parents=True)
        for path in previous:
            if path.exists():
                path.rename(archive / path.name)
    import verl
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    overrides = [
        "algorithm.adv_estimator=grpo",
        "algorithm.use_kl_in_reward=False",
        f"data.train_files=[{data / 'train.parquet'}]",
        f"data.val_files=[{data / 'test.parquet'}]",
        "data.train_batch_size=32",
        f"data.max_prompt_length={args.prompt_length}",
        f"data.max_response_length={args.response_length}",
        "data.filter_overlong_prompts=True",
        "data.filter_overlong_prompts_workers=1",
        "data.dataloader_num_workers=2",
        "data.truncation=error",
        "+data.apply_chat_template_kwargs.enable_thinking=False",
        f"actor_rollout_ref.model.path={model}",
        f"actor_rollout_ref.model.trust_remote_code={args.trust_remote_code}",
        "actor_rollout_ref.model.enable_isoexec=True",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        f"actor_rollout_ref.actor.strategy={args.backend}",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        "actor_rollout_ref.actor.ppo_mini_batch_size=16",
        "actor_rollout_ref.actor.use_dynamic_bsz=True",
        f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={args.token_budget}",
        "actor_rollout_ref.actor.use_kl_loss=False",
        "actor_rollout_ref.actor.entropy_coeff=0",
        f"actor_rollout_ref.rollout.name={args.rollout}",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={args.rollout_tp}",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={args.rollout_memory_fraction}",
        "actor_rollout_ref.rollout.n=4",
        "actor_rollout_ref.rollout.temperature=0.7",
        "actor_rollout_ref.rollout.top_p=1.0",
        "actor_rollout_ref.rollout.top_k=-1",
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True",
        f"actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu={args.token_budget}",
        f"actor_rollout_ref.rollout.enforce_eager={args.eager}",
        "actor_rollout_ref.rollout.free_cache_engine=True",
        f"actor_rollout_ref.rollout.max_model_len={args.prompt_length + args.response_length}",
        "actor_rollout_ref.rollout.max_num_seqs=128",
        "actor_rollout_ref.rollout.enable_prefix_caching=False",
        "actor_rollout_ref.rollout.cudagraph_capture_sizes=[1,2,4,8,16,32,64,128]",
        "trainer.use_v1=True",
        "trainer.logger=[console,file,wandb]" if args.wandb else "trainer.logger=[console,file]",
        "trainer.project_name=isoexec-fresh-bringup",
        f"trainer.experiment_name={lane}",
        f"trainer.n_gpus_per_node={args.gpus}",
        "trainer.nnodes=1",
        "trainer.save_freq=-1",
        "trainer.test_freq=-1",
        "trainer.val_before_train=False",
        "trainer.resume_mode=disable",
        f"trainer.total_training_steps={args.steps}",
        f"trainer.default_local_dir={output / 'checkpoints'}",
        "+ray_kwargs.ray_init.address=auto",
    ]
    if args.rollout == "vllm":
        overrides += [f"actor_rollout_ref.rollout.max_num_batched_tokens={args.rollout_token_budget}"]
    if args.backend == "megatron":
        overrides += [
            "actor_rollout_ref.actor.megatron.sequence_parallel=False",
            f"actor_rollout_ref.actor.megatron.tensor_model_parallel_size={args.tp}",
            f"actor_rollout_ref.actor.megatron.expert_model_parallel_size={args.ep}",
            f"actor_rollout_ref.actor.megatron.param_offload={args.trainer_offload}",
            f"actor_rollout_ref.actor.megatron.optimizer_offload={args.trainer_offload}",
            "actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1",
            "actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full",
            "actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform",
            "actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1",
        ]
    else:
        overrides += [
            "actor_rollout_ref.actor.fsdp_config.param_offload=False",
            "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False",
            "actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True",
        ]
    if args.rollout == "sglang":
        overrides += ["+actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=flashinfer"]
    with initialize_config_dir(config_dir=str(Path(verl.__file__).parent / "trainer/config"), version_base=None):
        config = compose(
            config_name="ppo_megatron_trainer" if args.backend == "megatron" else "ppo_trainer", overrides=overrides
        )
    # Establish the admitted numerical environment before verl derives Ray defaults.
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    # Forward the build's paths to newly launched workers; never serialize secrets.
    env = {
        name: value
        for name, value in os.environ.items()
        if name
        in {
            "PYTHONPATH",
            "VLLM_BATCH_INVARIANT",
            "NETRC",
            "LD_LIBRARY_PATH",
            "CUDA_HOME",
            "CUDNN_PATH",
            "CUDA_LIB_PATH",
            "HF_HOME",
            "TORCH_HOME",
            "XDG_CACHE_HOME",
            "CUDA_CACHE_PATH",
            "PYTHONPYCACHEPREFIX",
            "TMPDIR",
            "UV_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
            "PIK_CACHE",
            "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "FLASHINFER_WORKSPACE_BASE",
            "SGLANG_CACHE_DIR",
        }
        or name.startswith("SKYRL_")
    }
    env.update(PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
    wandb_url = None
    if args.wandb:
        import wandb

        entity = os.environ.get("WANDB_ENTITY") or wandb.Api().default_entity
        env["WANDB_ENTITY"] = entity
        env["WANDB_RUN_ID"] = uuid.uuid4().hex[:8]
        wandb_url = f"https://wandb.ai/{entity}/isoexec-fresh-bringup/runs/{env['WANDB_RUN_ID']}"
        env["WANDB_DIR"] = str(output / "wandb")
        Path(env["WANDB_DIR"]).mkdir(exist_ok=True)
        for name in ("WANDB_ENTITY", "WANDB_BASE_URL"):
            if name in os.environ:
                env[name] = os.environ[name]
    env["TRANSFER_QUEUE_RAY_NAMESPACE"] = f"isoexec-{lane}-{uuid.uuid4().hex}"
    OmegaConf.update(config, "ray_kwargs.ray_init.namespace", env["TRANSFER_QUEUE_RAY_NAMESPACE"], force_add=True)
    env["VERL_FILE_LOGGER_PATH"] = str(output / "metrics.jsonl")
    env["ISOEXEC_SCORE_FAILURE_DIR"] = str(output / "diagnostics")
    OmegaConf.update(
        config,
        "ray_kwargs.ray_init.runtime_env",
        {"py_executable": sys.executable, "env_vars": env},
        merge=False,
        force_add=True,
    )
    OmegaConf.save(config, output / "config.yaml")
    (output / "invocation.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    print(f"Resolved native verl configuration: {output / 'config.yaml'}", flush=True)
    if not args.dry_run:
        os.chdir(output)
        from verl.trainer.main_ppo import main as native_main

        native_main.__wrapped__(config)
        records = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
        updates = [record for record in records if "actor/grad_norm" in record["data"]]
        if len(updates) != args.steps:
            raise RuntimeError(f"Expected {args.steps} training steps, found {len(updates)}")
        actual_steps = [record["step"] for record in updates]
        if actual_steps != list(range(1, args.steps + 1)):
            raise RuntimeError(f"Expected consecutive training steps 1..{args.steps}, got {actual_steps}")
        for record in updates:
            metrics = record["data"]
            norm = metrics["actor/grad_norm"]
            if not math.isfinite(norm) or norm <= 0:
                raise RuntimeError(f"Step {record['step']} has no finite nonzero training signal: {norm}")
            if metrics.get("isoexec/logprob_max_abs") != 0 or metrics.get("isoexec/verified_tokens", 0) <= 0:
                raise RuntimeError(f"Step {record['step']} lacks exact independent score verification")
        receipt = {
            "PASS": True,
            "model": str(model),
            "graphs": not args.eager,
            "token_budget": args.token_budget,
            "rollout_token_budget": args.rollout_token_budget if args.rollout == "vllm" else None,
            "rollout_memory_fraction": args.rollout_memory_fraction,
            "gpus": args.gpus,
            "rollout_tp": args.rollout_tp,
            "trainer_tp": args.tp,
            "trainer_ep": args.ep,
            "trainer_offload": args.trainer_offload,
            "completed_at": datetime.now(UTC).isoformat(),
            "wandb_url": wandb_url,
            "backend": args.backend,
            "rollout": args.rollout,
            "steps": len(updates),
            "step_unit": "native_training_global_step",
            "training_steps": [record["step"] for record in updates],
            "verified_tokens": sum(r["data"]["isoexec/verified_tokens"] for r in updates),
            "grad_norms": [r["data"]["actor/grad_norm"] for r in updates],
            "per_step": [
                {
                    "step": r["step"],
                    "verified_tokens": r["data"]["isoexec/verified_tokens"],
                    "logprob_max_abs": r["data"]["isoexec/logprob_max_abs"],
                    "grad_norm": r["data"]["actor/grad_norm"],
                    "gsm8k_reward_mean": r["data"].get("critic/rewards/mean"),
                }
                for r in updates
            ],
        }
        (output / "gate.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
