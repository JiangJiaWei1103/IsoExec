#!/usr/bin/env python3
"""Five native SkyRL GRPO updates on released weights and real GSM8K rewards.

Source a SkyRL-enabled bootstrap environment (the validated run uses
/mnt/local_store/isoexec-build-clean/env.sh) and W&B authentication before
invoking. Ray owns GPU
allocation through SkyRL's native placement groups. No synthetic rewards,
checkpoint rewriting, or tokenizer substitutions are used.
"""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--skyrl', type=Path, default=Path('/home/ray/default/SkyRL-IsoExec-Standalone'))
    p.add_argument('--dataset', type=Path, default=Path('/mnt/local_store/isoexec-bringup/datasets/gsm8k/train.parquet'))
    p.add_argument('--gpus', type=int, default=4)
    p.add_argument('--tp', type=int, default=4)
    p.add_argument('--ep', type=int, default=1)
    p.add_argument('--engine-tp', type=int, default=4)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--samples', type=int, default=4)
    p.add_argument('--response-length', type=int, default=2048)
    p.add_argument('--steps', type=int, default=5)
    p.add_argument('--graphs', action='store_true', help='capture full decode graphs; eager remains the default')
    p.add_argument('--run-name', default='isoexec-mimo-skyrl-five-step')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--verify-only', action='store_true', help='verify completed logs and W&B history without training')
    a = p.parse_args()
    if any(v < 1 for v in (a.gpus, a.tp, a.ep, a.engine_tp, a.batch_size, a.samples, a.response_length, a.steps)):
        p.error('GPU, parallel, batch, sample, length and step counts must be positive')
    if a.gpus % a.tp or a.gpus % a.ep or a.gpus % a.engine_tp:
        p.error('training TP/EP and engine TP must each divide the allocated GPU count')
    root = a.out.resolve()
    if not root.is_relative_to(Path('/mnt/local_store').resolve()):
        p.error('output must be under /mnt/local_store')
    root.mkdir(parents=True, exist_ok=True)
    import pyarrow.parquet as parquet
    rows = parquet.read_table(a.dataset).to_pylist()
    train = root / 'train.json'
    train.write_text(json.dumps([{'prompt': r['prompt'], 'env_class': 'gsm8k',
        'reward_spec': {'method': 'rule', 'ground_truth': r['reward_model']['ground_truth']},
        'extra_info': r['extra_info']} for r in rows]))
    from isoexec.models import config_for
    from isoexec.schema import MLA
    model_cfg = config_for(str(a.checkpoint.resolve()))
    is_mla = any(isinstance(m, MLA) for m, _ in model_cfg.layers)
    compilation = {'mode': 0, 'cudagraph_mode': 'FULL_DECODE_ONLY' if a.graphs else 'NONE'}
    if a.graphs:
        capacity = a.batch_size * a.samples
        compilation['cudagraph_capture_sizes'] = sorted({capacity, *[2 ** n for n in range(capacity.bit_length()) if 2 ** n <= capacity]})
    cfg = {
        'data.train_data': str(train), 'trainer.enable_isoexec': True,
        'trainer.policy.model.path': str(a.checkpoint.resolve()), 'trainer.strategy': 'megatron',
        'trainer.placement.colocate_all': True,
        'trainer.placement.policy_num_gpus_per_node': a.gpus,
        'trainer.placement.ref_num_gpus_per_node': a.gpus,
        'trainer.policy.megatron_config.tensor_model_parallel_size': a.tp,
        'trainer.policy.megatron_config.expert_model_parallel_size': a.ep,
        'trainer.policy.megatron_config.expert_tensor_parallel_size': a.tp if a.ep == 1 else 1,
        'trainer.remove_microbatch_padding': True,
        'trainer.epochs': 1, 'trainer.max_training_steps': a.steps,
        'trainer.eval_before_train': False, 'trainer.eval_interval': -1,
        'trainer.update_epochs_per_batch': 1, 'trainer.train_batch_size': a.batch_size,
        'trainer.policy_mini_batch_size': a.batch_size,
        'trainer.micro_forward_batch_size_per_gpu': 1, 'trainer.micro_train_batch_size_per_gpu': 1,
        'trainer.ckpt_interval': a.steps, 'trainer.hf_save_interval': -1,
        'trainer.max_prompt_length': 512,
        'trainer.algorithm.advantage_estimator': 'grpo',
        'trainer.algorithm.use_kl_loss': False, 'trainer.algorithm.kl_loss_coef': 0,
        'trainer.algorithm.dynamic_sampling.type': 'filter',
        'trainer.algorithm.dynamic_sampling.max_sample_batches': 30,
        'trainer.policy.optimizer_config.lr': 1e-6,
        'trainer.enable_ray_gpu_monitor': False, 'trainer.logger': 'wandb',
        'trainer.project_name': 'isoexec-bringup', 'trainer.run_name': a.run_name,
        'trainer.resume_mode': None, 'trainer.log_path': str(root / 'logs'),
        'trainer.ckpt_path': str(root / 'checkpoints'), 'trainer.export_path': str(root / 'exports'),
        'generator.inference_engine.backend': 'vllm',
        'generator.inference_engine.num_engines': a.gpus // a.engine_tp,
        'generator.inference_engine.tensor_parallel_size': a.engine_tp,
        'generator.inference_engine.run_engines_locally': True,
        'generator.inference_engine.weight_sync_backend': 'nccl',
        'generator.inference_engine.gpu_memory_utilization': .7,
        'generator.inference_engine.max_num_batched_tokens': 4096,
        'generator.inference_engine.engine_init_kwargs': {
            'max_model_len': 512 + a.response_length, 'max_num_seqs': a.batch_size * a.samples,
            'compilation_config': compilation,
            **({'enable_prefix_caching': False} if is_mla else {})},
        'generator.inference_engine.enforce_eager': not a.graphs,
        'generator.batched': True, 'generator.n_samples_per_prompt': a.samples,
        'generator.sampling_params.max_generate_length': a.response_length,
        'generator.sampling_params.temperature': 1.0, 'environment.env_class': 'gsm8k',
    }
    if is_mla:
        cfg['generator.inference_engine.enable_prefix_caching'] = False
    command = [sys.executable, '-m', 'skyrl.train.entrypoints.main_base']
    command += [f'{k}={json.dumps(v) if not isinstance(v, str) else v}' for k, v in cfg.items()]
    (root / 'argv.json').write_text(json.dumps(command, indent=2))
    (root / 'environment.json').write_text(json.dumps({'python': sys.executable,
        'skyrl_source': str(a.skyrl.resolve()), 'isoexec_source': str(Path(__file__).resolve().parents[2])}, indent=2))
    (root / 'data-receipt.json').write_text(json.dumps({'source': str(a.dataset),
        'source_sha256': hashlib.sha256(a.dataset.read_bytes()).hexdigest(), 'rows': len(rows),
        'converted_sha256': hashlib.sha256(train.read_bytes()).hexdigest(), 'reward': 'native gsm8k'}, indent=2))
    if a.prepare_only:
        return
    env = dict(os.environ)
    env['PYTHONPATH'] = ':'.join([str(a.skyrl), str(a.skyrl / 'skyrl-gym'), str(Path(__file__).resolve().parents[2]), env.get('PYTHONPATH', '')])
    env.update(SKYRL_PYTHONPATH_EXPORT='1', SKYRL_LD_LIBRARY_PATH_EXPORT='1', RAY_ADDRESS='auto',
               WANDB_DIR=str(root), SKYRL_RAY_PG_TIMEOUT_IN_S='600')
    # Redact secrets even if an upstream exception prints a runtime_env payload.
    secrets = [v for k, v in env.items() if v and any(s in k for s in ('API_KEY', 'TOKEN', 'SECRET', 'PASSWORD'))]
    code = 0
    if not a.verify_only:
        with (root / 'run.log').open('w') as log:
            proc = subprocess.Popen(command, env=env, cwd=root, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                for secret in secrets:
                    line = line.replace(secret, '[REDACTED]')
                log.write(line)
                log.flush()
                print(line, end='', flush=True)
            code = proc.wait()
    if code:
        raise SystemExit(code)
    text = (root / 'run.log').read_text()
    metrics = [ast.literal_eval(m.group(0)) for m in re.finditer(r"\{'policy_entropy':.*?\}", text)]
    if 'Training done!' not in text or len(metrics) != a.steps:
        raise RuntimeError(f'Expected {a.steps} completed updates, found {len(metrics)}')
    for i, row in enumerate(metrics, 1):
        if not math.isfinite(row['grad_norm']) or row['grad_norm'] <= 0:
            raise RuntimeError(f'Step {i}: nonfinite or zero gradient')
        if row['minibatch_rollout_logprobs_abs_diff_max'] != 0:
            raise RuntimeError(f'Step {i}: trainer/rollout score mismatch')
    receipt = {'status': 'PASS', 'steps': len(metrics), 'per_step_metrics': metrics,
        'requested_capture_regime': compilation['cudagraph_mode'],
        'synthetic_rewards': False, 'checkpoint_resume_tested': False,
        'wandb_urls': sorted(set(re.findall(r'https://wandb.ai/[^\s]+/runs/[A-Za-z0-9]+', text))),
        'checkpoint_files': [str(f.relative_to(root)) for f in (root / 'checkpoints').rglob('*') if f.is_file()],
        'log_sha256': hashlib.sha256((root / 'run.log').read_bytes()).hexdigest()}
    import wandb
    urls = receipt['wandb_urls']
    if len(urls) != 1:
        raise RuntimeError(f'Expected one W&B run URL, found {len(urls)}')
    run_path = urls[0].split('wandb.ai/', 1)[1].replace('/runs/', '/')
    history = list(wandb.Api().run(run_path).scan_history(keys=['trainer/global_step',
        'policy/grad_norm', 'policy/minibatch_rollout_logprobs_abs_diff_max']))
    if [r['trainer/global_step'] for r in history] != list(range(1, a.steps + 1)):
        raise RuntimeError('W&B update IDs do not match every requested optimizer step')
    for row in history:
        grad = row['policy/grad_norm']
        if not math.isfinite(grad) or grad <= 0 or row['policy/minibatch_rollout_logprobs_abs_diff_max'] != 0:
            raise RuntimeError(f'W&B update {row["trainer/global_step"]}: gradient or exactness failed')
    receipt['verified_step_history'] = history
    (root / 'gate.json').write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
