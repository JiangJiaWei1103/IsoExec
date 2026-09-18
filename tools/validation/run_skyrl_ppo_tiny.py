#!/usr/bin/env python3
import argparse
import ast
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys

parser = argparse.ArgumentParser(description="Launch one native SkyRL Megatron/vLLM PPO step with a tiny checkpoint")
parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
parser.add_argument("--out", type=pathlib.Path, required=True)
parser.add_argument("--ray-address", required=True)
parser.add_argument("--cudagraph", action="store_true", help="Exercise FULL_DECODE_ONLY graph replay")
parser.add_argument(
    "--production-topology", action="store_true", help="Use trainer TP4/EP8/DP2 and vLLM TP8 on eight GPUs"
)
parser.add_argument(
    "--synthetic-reward", action="store_true", help="Use response checksum rewards for nonzero gradients"
)
parser.add_argument(
    "--full-distribution",
    action="store_true",
    help="Exercise SkyRL transport plus IsoExec bit-exact full-vocabulary comparison",
)
parser.add_argument(
    "--keep-engine-resident",
    action="store_true",
    help="Validation only: bypass vLLM sleep/wake while retaining weight sync and post-sync verification",
)
args = parser.parse_args()
if not args.out.resolve().is_relative_to(pathlib.Path("/mnt/local_store").resolve()):
    raise ValueError("Output must be under /mnt/local_store")
os.environ["RAY_ADDRESS"] = args.ray_address
os.environ.setdefault("SKYRL_RAY_PG_TIMEOUT_IN_S", "600")
root = args.out.resolve()
root.mkdir(parents=True, exist_ok=True)
model = root / "model"
model.mkdir(exist_ok=True)
for p in args.checkpoint.resolve().iterdir():
    if p.is_file() and not (model / p.name).exists():
        if p.suffix == ".safetensors":
            (model / p.name).symlink_to(p)
        else:
            shutil.copy2(p, model / p.name)
p = model / "tokenizer_config.json"
cfg = json.loads(p.read_text())
cfg["chat_template"] = "{% for message in messages %}{{ message['content'] }} {% endfor %}"
p.write_text(json.dumps(cfg))
data = root / "train.json"
data.write_text(
    json.dumps(
        [
            {
                "prompt": [{"role": "user", "content": "t2 t3 t5"}],
                "env_class": "isoexec_synthetic_checksum" if args.synthetic_reward else "gsm8k",
                "reward_spec": {"method": "rule", "ground_truth": "0"},
                "extra_info": {"index": i},
            }
            for i in range(1 if args.full_distribution else 2)
        ]
    )
)
overrides = {
    "data.train_data": str(data),
    "trainer.enable_isoexec": "true",
    "trainer.policy.model.path": str(model),
    "trainer.strategy": "megatron",
    "trainer.placement.colocate_all": "true",
    "trainer.placement.policy_num_gpus_per_node": 1,
    "trainer.placement.ref_num_gpus_per_node": 1,
    "trainer.remove_microbatch_padding": "true",
    "trainer.epochs": 1,
    "trainer.eval_before_train": "false",
    "trainer.eval_interval": -1,
    "trainer.update_epochs_per_batch": 1,
    "trainer.train_batch_size": 2,
    "trainer.policy_mini_batch_size": 2,
    "trainer.micro_forward_batch_size_per_gpu": 1,
    "trainer.micro_train_batch_size_per_gpu": 1,
    "trainer.ckpt_interval": -1,
    "trainer.hf_save_interval": 1 if args.synthetic_reward else -1,
    "trainer.max_prompt_length": 32,
    "trainer.algorithm.advantage_estimator": "grpo",
    "trainer.algorithm.use_kl_loss": "false",
    "trainer.algorithm.kl_loss_coef": 0,
    "trainer.enable_ray_gpu_monitor": "false",
    "trainer.logger": "console",
    "trainer.resume_mode": "null",
    "trainer.log_path": str(root / "logs"),
    "trainer.ckpt_path": str(root / "checkpoints"),
    "trainer.export_path": str(root / "exports"),
    "generator.inference_engine.backend": "vllm",
    "generator.inference_engine.num_engines": 1,
    "generator.inference_engine.tensor_parallel_size": 1,
    "generator.inference_engine.run_engines_locally": "true",
    "generator.inference_engine.weight_sync_backend": "nccl",
    "generator.inference_engine.gpu_memory_utilization": 0.25,
    "generator.inference_engine.max_num_batched_tokens": 128,
    "generator.inference_engine.engine_init_kwargs": json.dumps(
        {"max_model_len": 64, "max_num_seqs": 16, "compilation_config": {"mode": 0, "cudagraph_mode": "NONE"}}
    ),
    "generator.inference_engine.enforce_eager": "true",
    "generator.batched": "true",
    "generator.n_samples_per_prompt": 2,
    "generator.sampling_params.max_generate_length": 8,
    "generator.sampling_params.temperature": 0.7,
    "environment.env_class": "isoexec_synthetic_checksum" if args.synthetic_reward else "gsm8k",
}
if args.full_distribution:
    engine_kwargs = json.loads(overrides["generator.inference_engine.engine_init_kwargs"])
    engine_kwargs["max_num_seqs"] = 4
    overrides.update(
        {
            "trainer.rollout_logprob_comparison": "full",
            "trainer.train_batch_size": 1,
            "trainer.policy_mini_batch_size": 1,
            "generator.inference_engine.logprob_output": "full",
            "generator.inference_engine.gpu_memory_utilization": 0.1,
            "generator.inference_engine.engine_init_kwargs": json.dumps(engine_kwargs),
            "trainer.algorithm.temperature": 1.0,
            "generator.sampling_params.max_generate_length": 2,
            "generator.sampling_params.temperature": 1.0,
            "generator.sampling_params.logprobs": 1,
        }
    )
if args.cudagraph:
    overrides["generator.inference_engine.enforce_eager"] = "false"
    engine_kwargs = json.loads(overrides["generator.inference_engine.engine_init_kwargs"])
    engine_kwargs["compilation_config"]["cudagraph_mode"] = "FULL_DECODE_ONLY"
    overrides["generator.inference_engine.engine_init_kwargs"] = json.dumps(engine_kwargs)
if args.production_topology:
    overrides.update({
        "trainer.placement.policy_num_gpus_per_node": 8,
        "trainer.policy.megatron_config.tensor_model_parallel_size": 4,
        "trainer.policy.megatron_config.expert_model_parallel_size": 8,
        "trainer.policy.megatron_config.expert_tensor_parallel_size": 1,
        "generator.inference_engine.tensor_parallel_size": 8,
        "generator.inference_engine.distributed_executor_backend": "mp",
    })
entry = (
    [str(pathlib.Path(__file__).with_name("skyrl_synthetic_ppo.py"))]
    if args.synthetic_reward
    else ["-m", "skyrl.train.entrypoints.main_base"]
)
cmd = [sys.executable, *entry] + [f"{k}={v}" for k, v in overrides.items()]
(root / "argv.json").write_text(json.dumps(cmd, indent=2))
with (root / "run.log").open("w") as log:
    child_env = dict(os.environ)
    if args.keep_engine_resident:
        child_env["ISOEXEC_VALIDATION_KEEP_ENGINE_RESIDENT"] = "1"
    process = subprocess.Popen(
        cmd,
        cwd=root,
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    for line in process.stdout:
        log.write(line)
        print(line, end="", flush=True)
    code = process.wait()
if code:
    raise SystemExit(code)
text = (root / "run.log").read_text()
match = re.search(r"(\{'policy_entropy':.*?\})", text)
if "Training done!" not in text or match is None:
    raise RuntimeError("Native PPO did not emit completed training metrics")
metrics = ast.literal_eval(match[1])
if not args.full_distribution and metrics["minibatch_rollout_logprobs_abs_diff_max"] != 0:
    raise RuntimeError("Native PPO reported a nonzero rollout/trainer gap")
verified_rows = None
if args.full_distribution:
    verified = re.search(r"'policy/full_logprobs_verified_rows':\s*([1-9][0-9]*)", text)
    if verified is None:
        raise RuntimeError("Native PPO did not report any bit-exact full-distribution comparisons")
    verified_rows = int(verified[1])
receipt = {
    "status": "PASS",
    "exit_code": code,
    "global_step": 1,
    "metrics": metrics,
    "synthetic_checksum_reward": args.synthetic_reward,
    "full_distribution": args.full_distribution,
    "full_logprobs_verified_rows": verified_rows,
    "keep_engine_resident": args.keep_engine_resident,
    "cudagraph": args.cudagraph,
    "production_topology": args.production_topology,
    "log_sha256": hashlib.sha256((root / "run.log").read_bytes()).hexdigest(),
}
if args.synthetic_reward:
    import torch
    from safetensors.torch import load_file

    before = load_file(str(model / "model.safetensors"))
    after = {}
    for shard in (root / "exports/global_step_1/policy").glob("*.safetensors"):
        after.update(load_file(str(shard)))
    changed = [key for key in before if key in after and not torch.equal(before[key], after[key])]
    if not math.isfinite(metrics["grad_norm"]) or metrics["grad_norm"] <= 0 or "lm_head.weight" not in changed:
        raise RuntimeError("Synthetic PPO did not produce a nonzero gradient and changed LM head")
    nonfinite = [key for key, value in after.items() if not torch.isfinite(value).all()]
    if nonfinite:
        raise RuntimeError(f"Synthetic PPO exported nonfinite weights: {nonfinite[:5]}")
    receipt["changed_weight_names"] = changed
    receipt["changed_weight_tensors"] = len(changed)
(root / "gate.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
