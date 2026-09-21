#!/usr/bin/env python3
"""Invoke a native verl GRPO example for a five-step Qwen3.5 comparison.

Source the validated environment first. Ray is externally managed. Preparation
runs the native Hydra --cfg job --resolve path, never the training loop.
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


# Only deployment/library settings cross the launcher boundary. In particular,
# inherited IsoExec numerical flags and W&B/API credentials are not propagated.
INHERITED = (
    "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "PATH", "PYTHONPATH",
    "LD_LIBRARY_PATH", "LIBRARY_PATH", "CPATH", "CPLUS_INCLUDE_PATH", "CUDA_HOME", "CUDNN_PATH",
    "CUDA_LIB_PATH", "CC", "CXX", "MAX_JOBS", "HF_HOME", "HF_HUB_CACHE",
    "HF_DATASETS_CACHE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "UV_CACHE_DIR",
    "UV_PROJECT_ENVIRONMENT", "VIRTUAL_ENV", "ISOEXEC_FLA_SOURCE", "NVTE_FLASH_ATTN",
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_receipt(root: Path) -> dict:
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args])
    names = git("ls-files", "-z", "--cached", "--others", "--exclude-standard").decode().split("\0")
    files = {name: digest(root / name) for name in sorted(set(names)) if name and (root / name).is_file()}
    return {"root": str(root), "head": git("rev-parse", "HEAD").decode().strip(),
            "status": git("status", "--porcelain").decode(), "file_sha256": files}


def literal(value) -> str:
    """Hydra dictionaries require bare keys; string values remain quoted."""
    if isinstance(value, dict):
        return "{" + ",".join(f"{key}:{literal(val)}" for key, val in value.items()) + "}"
    return json.dumps(value)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def extract_resolved_config(stdout: Path, destination: Path) -> None:
    from omegaconf import OmegaConf

    lines = stdout.read_text().splitlines(keepends=True)
    starts = [index for index, line in enumerate(lines) if line.startswith("model_engine:")]
    if len(starts) != 1:
        raise ValueError(f"expected one top-level model_engine: marker, found {len(starts)}")
    config = OmegaConf.create("".join(lines[starts[0]:]))
    required = {"model_engine", "actor_rollout_ref", "data", "algorithm", "trainer", "ray_kwargs"}
    if not OmegaConf.is_dict(config) or not required.issubset(config.keys()):
        raise ValueError("native Hydra output is missing expected root configuration keys")
    destination.write_text(OmegaConf.to_yaml(config, resolve=True))


def prewarm_cuda_utils(out: Path, env: dict[str, str]) -> None:
    code = """
import hashlib, json, os, sys
from pathlib import Path
import torch
from triton.backends.nvidia.driver import CudaUtils
assert not torch.cuda.is_initialized()
CudaUtils()
assert not torch.cuda.is_initialized()
paths = {line.split(None, 5)[5] for line in Path('/proc/self/maps').read_text().splitlines()
         if len(line.split(None, 5)) == 6 and '/cuda_utils.' in line}
assert len(paths) == 1 and not next(iter(paths)).endswith(' (deleted)'), paths
path = Path(next(iter(paths)))
assert path.is_relative_to(Path(os.environ['TRITON_CACHE_DIR']).resolve())
stat = path.stat()
receipt = {'path': str(path), 'device': stat.st_dev, 'inode': stat.st_ino,
           'size': stat.st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
           'cuda_initialized': torch.cuda.is_initialized()}
Path(sys.argv[1]).write_text(json.dumps(receipt, indent=2) + '\\n')
"""
    with (out / "triton-prewarm.log").open("w") as log:
        subprocess.run([sys.executable, "-B", "-c", code, str(out / "triton-prewarm.json")],
                       env={**env, "CUDA_VISIBLE_DEVICES": ""}, cwd=out,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("native", "isoexec"), required=True)
    parser.add_argument("--stack", choices=("fsdp2-vllm", "megatron-sglang"), default="fsdp2-vllm")
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--flashinfer-cache", type=Path,
                        help="Reuse a completed external FlashInfer cache after its workers have exited")
    parser.add_argument("--build-cache", type=Path,
                        help="Reuse completed external build caches with unchanged source/ABI after workers exit")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    mounted = Path("/mnt/local_store").resolve(strict=True)
    root = args.out_root.resolve()
    if not root.is_relative_to(mounted):
        parser.error("--out-root must be beneath /mnt/local_store")
    flashinfer_cache = args.flashinfer_cache.resolve(strict=True) if args.flashinfer_cache else None
    if flashinfer_cache is not None and (not flashinfer_cache.is_relative_to(mounted) or not flashinfer_cache.is_dir()):
        parser.error("--flashinfer-cache must be an existing directory beneath /mnt/local_store")
    build_cache = args.build_cache.resolve(strict=True) if args.build_cache else None
    if build_cache is not None and (not build_cache.is_relative_to(mounted) or not build_cache.is_dir()):
        parser.error("--build-cache must be an existing directory beneath /mnt/local_store")
    repo = Path(__file__).resolve().parents[2]
    verl = Path("/home/ray/default/verl")
    megatron = args.stack == "megatron-sglang"
    example = verl / "examples/grpo_trainer" / (
        "run_qwen3_8b_megatron.sh" if megatron else "run_qwen3_5_27b_fsdp.sh"
    )
    model = Path("/mnt/local_store/isoexec-bringup/models/Qwen3.5-9B").resolve()
    data = Path("/mnt/local_store/isoexec-bringup/datasets/gsm8k").resolve()
    target_path = root / "wandb-target.json"
    for path in (example, model / "config.json", data / "train.parquet", data / "test.parquet", target_path):
        if not path.is_file():
            parser.error(f"required input missing: {path}")
    target = json.loads(target_path.read_text())
    for key in ("entity", "project"):
        if not isinstance(target.get(key), str) or not target[key]:
            parser.error(f"wandb-target.json requires nonempty {key}")
    out = root / args.arm
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run.log").exists() or (out / "exit.json").exists():
        parser.error(f"arm already launched: {out}; use a fresh out-root")
    identity_path = out / "identity.json"
    if identity_path.exists():
        identity = json.loads(identity_path.read_text())
    else:
        token = uuid.uuid4().hex[:12]
        identity = {"arm": args.arm, "run_id": token, "namespace": f"verl-q35-{args.arm}-{token}",
                    "experiment_name": f"qwen35-9b-{args.arm}-{token}"}
        write_json(identity_path, identity)
    env = {key: os.environ[key] for key in INHERITED if key in os.environ}
    # The native script calls python3; keep it in the same interpreter environment
    # as this launcher and the explicit Ray worker py_executable.
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", os.defpath)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(
        [str(verl), str(repo), *env.get("PYTHONPATH", "").split(os.pathsep)]))
    cache = build_cache or out / "build"
    directories = {
        **{f"ISOEXEC_{family.upper()}_SM90_BUILD_DIR": cache / family
           for family in ("moe", "gdn", "norms", "conv", "logprobs", "rope")},
        "TRITON_CACHE_DIR": cache / "triton", "TORCH_EXTENSIONS_DIR": cache / "torch",
        "TORCHINDUCTOR_CACHE_DIR": cache / "inductor", "PIK_CACHE": cache / "pik",
        "FLASHINFER_WORKSPACE_BASE": flashinfer_cache or cache / "flashinfer", "ISOEXEC_MM_CUBLASLT_CACHE": cache / "cublaslt",
        "SGLANG_CACHE_DIR": cache / "sglang",
        "CUDA_CACHE_PATH": cache / "cuda", "XDG_CACHE_HOME": cache / "xdg",
        "TORCH_HOME": cache / "torch-home", "PYTHONPYCACHEPREFIX": cache / "pycache",
        "WANDB_DIR": out / "wandb", "WANDB_CACHE_DIR": out / "wandb-cache",
        "WANDB_CONFIG_DIR": out / "wandb-config", "WANDB_DATA_DIR": out / "wandb-data",
        "TMPDIR": mounted / "vc-tmp" / identity["run_id"],
    }
    for key, path in directories.items():
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1", "DEVICE": "gpu", "VERL_USE_UV": "0",
        "CUDA_VISIBLE_DEVICES": "" if args.prepare_only else "0,1,2,3,4,5,6,7",
        "RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0",
        "INFER_BACKEND": "sglang" if megatron else "vllm", "NDEVICES_PER_NODE": "8", "NNODES": "1",
        "FSDP_SIZE": "8", "SP_SIZE": "1", "GEN_TP": "4", "MODEL_PATH": str(model),
        "TRAIN_FILE": str(data / "train.parquet"), "TEST_FILE": str(data / "test.parquet"),
        "PROJECT_NAME": target["project"], "EXPERIMENT_NAME": identity["experiment_name"],
        "RAY_DATA_HOME": str(root), "WORKING_DIR": str(verl), "CKPTS_DIR": str(out / "checkpoints"),
        "RUNTIME_ENV": str(verl / "verl/trainer/runtime_env.yaml"),
        "RAY_ADDRESS": "auto", "TRANSFER_QUEUE_RAY_NAMESPACE": identity["namespace"],
        "NETRC": "/mnt/local_store/secrets/verl-compare.netrc", "WANDB_ENTITY": target["entity"],
        "WANDB_PROJECT": target["project"], "WANDB_RUN_ID": identity["run_id"],
        "WANDB_NAME": identity["experiment_name"], "WANDB_MODE": "online",
        "VERL_FILE_LOGGER_PATH": str(out / "metrics.jsonl"),
        "VLLM_PLUGINS": "isoexec" if args.arm == "isoexec" and not megatron else "",
    })
    if megatron:
        # Let each model provider select its attention backend. The shared build
        # environment disables TE flash attention, conflicting with native MCore.
        env.pop("NVTE_FLASH_ATTN", None)
        env.update({
            "CUDA_DEVICE_MAX_CONNECTIONS": "1", "NGPUS_PER_NODE": "8",
            "ACTOR_TP": "4", "ACTOR_PP": "1", "ROLLOUT_TP": "4",
            "TRAIN_BATCH_SIZE": "64", "PPO_MINI_BATCH_SIZE": "16",
        })
    common = [
        "actor_rollout_ref.actor.fsdp_config.param_offload=False",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False",
        "actor_rollout_ref.actor.fsdp_config.offload_policy=False",
        "actor_rollout_ref.ref.fsdp_config.param_offload=False",
        "actor_rollout_ref.ref.fsdp_config.optimizer_offload=False",
        "actor_rollout_ref.ref.fsdp_config.offload_policy=False",
        "actor_rollout_ref.actor.fsdp_config.model_dtype=bf16",
        "actor_rollout_ref.ref.fsdp_config.model_dtype=bf16",
        "actor_rollout_ref.actor.use_kl_loss=False",
        "actor_rollout_ref.rollout.calculate_log_probs=True",
        "actor_rollout_ref.rollout.logprobs_mode=raw_logprobs",
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config={mode:0,cudagraph_mode:FULL_DECODE_ONLY,cudagraph_num_of_warmups:1}",
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.mamba_ssm_cache_dtype=float32",
        "actor_rollout_ref.rollout.max_num_seqs=320",
        "actor_rollout_ref.rollout.max_model_len=3072",
        "actor_rollout_ref.rollout.temperature=1.0",
        "actor_rollout_ref.rollout.top_p=1.0", "actor_rollout_ref.rollout.top_k=-1",
        "actor_rollout_ref.actor.fsdp_config.seed=42", "actor_rollout_ref.rollout.seed=42", "data.seed=42",
        "actor_rollout_ref.actor.fsdp_config.full_determinism=False",
        "actor_rollout_ref.rollout.full_determinism=False",
        "trainer.total_training_steps=5", "trainer.resume_mode=disable",
        "trainer.save_freq=-1", "trainer.val_before_train=False", "trainer.test_freq=-1",
        "trainer.logger=[console,file,wandb]", "+ray_kwargs.ray_init.address=auto",
    ]
    if megatron:
        common = [value for value in common if ".fsdp_config." not in value and ".engine_kwargs.vllm." not in value]
        common += [
            f"data.train_files={literal(str(data / 'train.parquet'))}",
            f"data.val_files={literal(str(data / 'test.parquet'))}",
            "data.shuffle=False", "data.train_batch_size=64",
            "actor_rollout_ref.model.use_remove_padding=True",
            "actor_rollout_ref.model.use_fused_kernels=False",
            "actor_rollout_ref.actor.ppo_mini_batch_size=16",
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
            "actor_rollout_ref.actor.use_dynamic_bsz=False",
            "actor_rollout_ref.actor.megatron.param_offload=False",
            "actor_rollout_ref.actor.megatron.optimizer_offload=False",
            "actor_rollout_ref.actor.megatron.tensor_model_parallel_size=4",
            "actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=1",
            "actor_rollout_ref.actor.megatron.context_parallel_size=1",
            "actor_rollout_ref.actor.megatron.expert_model_parallel_size=1",
            "actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1",
            "actor_rollout_ref.actor.megatron.sequence_parallel=False",
            "actor_rollout_ref.actor.megatron.use_mbridge=True",
            "actor_rollout_ref.actor.megatron.vanilla_mbridge=False",
            "actor_rollout_ref.actor.megatron.dtype=bfloat16",
            "actor_rollout_ref.actor.megatron.seed=42",
            "actor_rollout_ref.actor.megatron.use_remove_padding=True",
            "actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full",
            "actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform",
            "actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1",
            "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False",
            "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
            "actor_rollout_ref.rollout.gpu_memory_utilization=0.45",
            "actor_rollout_ref.rollout.enable_prefix_caching=False",
            "actor_rollout_ref.rollout.enable_chunked_prefill=False",
            "+actor_rollout_ref.rollout.engine_kwargs.sglang.disable_radix_cache=True",
            "+actor_rollout_ref.rollout.engine_kwargs.sglang.chunked_prefill_size=-1",
            "+actor_rollout_ref.rollout.engine_kwargs.sglang.max_prefill_tokens=8192",
            "+actor_rollout_ref.rollout.engine_kwargs.sglang.mamba_ssm_dtype=float32",
            f"trainer.project_name={literal(target['project'])}",
            f"trainer.experiment_name={literal(identity['experiment_name'])}",
        ]
    # Runtime profile is supplied by the existing integration only when enabled.
    # Do not merge a native empty VLLM_PLUGINS value over its resolved profile.
    runtime_env = {key: value for key, value in env.items() if key not in {
        "DEVICE", "VERL_USE_UV", "INFER_BACKEND", "NDEVICES_PER_NODE", "NNODES", "FSDP_SIZE", "SP_SIZE", "GEN_TP",
        "MODEL_PATH", "TRAIN_FILE", "TEST_FILE", "PROJECT_NAME", "EXPERIMENT_NAME", "RAY_DATA_HOME",
        "WORKING_DIR", "CKPTS_DIR", "RUNTIME_ENV", "RAY_ADDRESS", "CUDA_VISIBLE_DEVICES",
    }}
    overrides = common + [
        f"actor_rollout_ref.model.enable_isoexec={args.arm == 'isoexec'}",
        f"trainer.default_local_dir={literal(str(out / 'checkpoints'))}",
        f"+ray_kwargs.ray_init.namespace={literal(identity['namespace'])}",
        f"ray_kwargs.ray_init.runtime_env.py_executable={literal(sys.executable)}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars={literal(runtime_env)}",
    ]
    command = ["bash", str(example), *overrides]
    recipe_sha = hashlib.sha256(json.dumps({"command": command, "example": digest(example),
                                            "launcher": digest(Path(__file__))}, sort_keys=True).encode()).hexdigest()
    if not args.prepare_only:
        prepared = out / "prepare-exit.json"
        resolved = out / "resolved-config.yaml"
        if not prepared.is_file() or not resolved.is_file():
            parser.error("run --prepare-only successfully and review resolved-config.yaml before training")
        proof = json.loads(prepared.read_text())
        if proof.get("exit_code") != 0 or proof.get("recipe_sha256") != recipe_sha or proof.get("resolved_config_sha256") != digest(resolved):
            parser.error("prepared recipe/config changed or preparation failed; repeat --prepare-only before training")
    source_files = {"verl": source_receipt(verl), "isoexec": source_receipt(repo)}
    write_json(out / "source-receipts.json", source_files)
    write_json(out / "common-overrides.json", common)
    write_json(out / "environment.json", {"driver": env, "ray_workers": runtime_env,
               "excluded": "Credentials and inherited numerical activation flags; authentication uses NETRC path only."})
    manifest = {**identity, "stack": args.stack, "created_utc": datetime.now(UTC).isoformat(), "cwd": str(out),
                "command": command, "example_sha256": digest(example), "python": sys.executable,
                "model_config_sha256": digest(model / "config.json"),
                "dataset_sha256": {part: digest(data / f"{part}.parquet") for part in ("train", "test")},
                "wandb": {key: target[key] for key in ("entity", "project")},
                "artifacts": {name: str(out / name) for name in (
                    "resolved-config.yaml", "prepare.stdout.log", "source-receipts.json", "environment.json", "common-overrides.json",
                    "run.log", "metrics.jsonl", "exit.json")},
                "implementation_difference": (
                    "Native Megatron-Bridge selects the checkpoint's registered model; IsoExec uses its unified Megatron host. Provider and model-construction receipts establish the actual paths."
                    if megatron else "Native HF retains vision parameters and executes a zero-contribution dummy vision forward for text; IsoExec executes its text core."
                ) + " This is an end-to-end implementation comparison, not an isolated operator benchmark.",
                "profile": "Existing IsoExec integration resolves its numerical environment only for enable_isoexec=True; native arm does not import IsoExec in this launcher."}
    write_json(out / "manifest.json", manifest)
    (out / "command.txt").write_text(shlex.join(command) + "\n")
    print(f"{args.arm}: {'prepare' if args.prepare_only else 'train'}; artifacts: {out}", flush=True)
    if args.prepare_only:
        write_json(out / "prepare-exit.json", {"exit_code": None, "config_validation": "pending"})
        with (out / "prepare.stdout.log").open("w") as stdout, (out / "prepare.stderr.log").open("w") as stderr:
            result = subprocess.run([*command, "--cfg", "job", "--resolve"], cwd=out, env=env, stdout=stdout, stderr=stderr)
        if result.returncode != 0:
            write_json(out / "prepare-exit.json", {"exit_code": result.returncode})
            return result.returncode
        try:
            extract_resolved_config(out / "prepare.stdout.log", out / "resolved-config.yaml")
        except Exception as error:
            write_json(out / "prepare-exit.json", {"exit_code": 1, "native_exit_code": 0,
                       "config_validation": "failed", "error": f"{type(error).__name__}: {error}"})
            raise
        write_json(out / "prepare-exit.json", {"exit_code": 0, "recipe_sha256": recipe_sha,
                   "resolved_config_sha256": digest(out / "resolved-config.yaml")})
    else:
        prewarm_cuda_utils(out, env)
        with (out / "run.log").open("w") as log:
            result = subprocess.run(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
        write_json(out / "exit.json", {"exit_code": result.returncode, "utc": datetime.now(UTC).isoformat()})
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
