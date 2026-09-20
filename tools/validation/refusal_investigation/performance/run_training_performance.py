#!/usr/bin/env python3
"""Prepare by default; --execute starts the explicitly allocated eight-GPU probe."""

import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from performance_common import digest, external, positive, validate_config, validate_inputs, validate_manifest, write_json, read_json


def trainer_environment(source):
    module = ast.parse((Path(source) / 'isoexec/runtimes/eager/host.py').read_text())
    for node in module.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == 'TRAINER_ENV':
            value = ast.literal_eval(node.value)
            if not isinstance(value, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in value.items()):
                raise ValueError('Unsupported trainer environment declaration')
            return value
    raise ValueError('TRAINER_ENV was not found')


def make_environment(manifest, out, threads):
    env = dict(os.environ)
    for key in list(env):
        if key == 'ISOEXEC' or key.startswith('ISOEXEC_') or key in ('CUBLAS_WORKSPACE_CONFIG', 'CUBLASLT_WORKSPACE_SIZE', 'PYTHONPYCACHEPREFIX'):
            del env[key]
    source, skyrl = manifest['isoexec']['path'], manifest['skyrl']['path']
    env.update(trainer_environment(source))
    env.update(PYTHONPATH=f'{source}:{skyrl}:{skyrl}/skyrl-gym',
               CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
               WANDB_MODE='disabled', PERFORMANCE_GPU_EXECUTION='explicit-launcher-request',
               NCCL_DEBUG='INFO', NCCL_DEBUG_SUBSYS='INIT,ENV,ALLOC',
               NCCL_DEBUG_FILE=str(out / 'nccl.%h.%p.log'),
               ISOEXEC_FLA_SOURCE='/home/ray/default/flash-linear-attention',
               ISOEXEC_REFUSAL_ROOT=str(out / 'refusals'),
               ISOEXEC_REFUSAL_UPDATES='1' if manifest['updates'] else '0',
               CUDA_HOME='/mnt/local_store/isoexec-moe-sm90/cuda13/nvidia/cu13',
               CPATH='/opt/cudnn/include', MAX_JOBS='4')
    if manifest['variant'] == 'old-recorded':
        if 'CUBLAS_WORKSPACE_CONFIG' in env or 'CUBLASLT_WORKSPACE_SIZE' in env:
            raise ValueError('Old recorded source unexpectedly contains early workspace pins')
    elif (env.get('CUBLAS_WORKSPACE_CONFIG'), env.get('CUBLASLT_WORKSPACE_SIZE')) != (':16:8', '1'):
        raise ValueError('Current source lacks required early workspace pins')
    build = out / 'build'
    for family in ('MOE', 'GDN', 'NORMS', 'CONV', 'LOGPROBS', 'ROPE'):
        env[f'ISOEXEC_{family}_SM90_BUILD_DIR'] = str(build / family.lower())
    for key, leaf in {'ISOEXEC_MM_CUBLASLT_CACHE': 'cublaslt', 'TORCH_EXTENSIONS_DIR': 'torch',
                     'TRITON_CACHE_DIR': 'triton', 'PIK_CACHE': 'pik', 'CUDA_CACHE_PATH': 'cuda',
                     'TORCHINDUCTOR_CACHE_DIR': 'inductor', 'FLASHINFER_WORKSPACE_BASE': 'flashinfer',
                     'SGLANG_CACHE_DIR': 'sglang', 'XDG_CACHE_HOME': 'xdg', 'HF_HOME': 'hf',
                     'TORCH_HOME': 'torch-home', 'UV_CACHE_DIR': 'uv'}.items():
        env[key] = str(build / leaf)
    # Ray is not used, but keep temporary socket paths short for native helpers.
    env['TMPDIR'] = str(external(Path('/mnt/local_store') / f'pab-{os.getpid()}'))
    return env



def gpu_preflight(out):
    commands = [
        ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits'],
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name', '--format=csv,noheader,nounits'],
    ]
    evidence = {'checked_unix': time.time(), 'queries': []}
    for command in commands:
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            evidence['error'] = str(error)
            write_json(out / 'gpu-preflight.json', evidence)
            raise RuntimeError('GPU ownership/free-state query failed') from error
        evidence['queries'].append({'command': command, 'returncode': result.returncode,
                                    'stdout': result.stdout, 'stderr': result.stderr})
    write_json(out / 'gpu-preflight.json', evidence)
    if any(q['returncode'] for q in evidence['queries']):
        raise RuntimeError('nvidia-smi query failed; refusing to launch')
    gpu_lines = [line for line in evidence['queries'][0]['stdout'].splitlines() if line.strip()]
    devices = {int(line.split(',')[0].strip()) for line in gpu_lines}
    if devices != set(range(8)):
        raise RuntimeError('Expected exactly physical GPUs 0 through 7')
    if evidence['queries'][1]['stdout'].strip():
        raise RuntimeError('A GPU compute process is present; refusing contention without killing it')
    return evidence


def check_prepared_identity(out, note):
    previous = out / 'prepared.json'
    if not previous.exists():
        return
    old = read_json(previous)
    for key in ('variant', 'command', 'manifest_sha256', 'input_sha256', 'config_sha256', 'tool_hashes'):
        if old.get(key) != note[key]:
            raise ValueError(f'Prepared output identity changed: {key}; use a fresh output directory')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant-manifest', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--input-bundle', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--warmup-updates', type=positive, default=3)
    parser.add_argument('--measured-updates', type=positive, default=5)
    parser.add_argument('--cpu-threads', type=positive, default=24)
    parser.add_argument('--execute', action='store_true', help='Only after exclusive eight-GPU allocation')
    args = parser.parse_args()
    manifest = validate_manifest(args.variant_manifest)
    inputs = validate_inputs(args.input_bundle)
    validate_config(args.config, inputs)
    if args.cpu_threads != 24:
        raise ValueError('Production comparison requires 24 CPU threads')
    out = external(args.out)
    if out.exists():
        allowed = {'build', 'prepared.json', 'cache-clone-receipt.json', 'cache-clone.json'}
        unexpected = {p.name for p in out.iterdir()} - allowed
        if unexpected:
            raise ValueError(f'Output contains prior run state: {sorted(unexpected)}')
    env = make_environment(manifest, out, args.cpu_threads)
    here = Path(__file__).resolve().parent
    probe = here / 'training_performance_probe.py'
    command = [sys.executable, '-B', '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=8', str(probe),
               '--variant-manifest', str(args.variant_manifest.resolve()), '--config', str(args.config.resolve()),
               '--input-bundle', str(args.input_bundle.resolve()), '--out', str(out),
               '--warmup-updates', str(args.warmup_updates), '--measured-updates', str(args.measured_updates),
               '--cpu-threads', str(args.cpu_threads)]
    # Never serialize the inherited process environment (it can contain credentials).
    disclosed_keys = {'PYTHONPATH', 'CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                      'CUBLAS_WORKSPACE_CONFIG', 'CUBLASLT_WORKSPACE_SIZE', 'TMPDIR',
                      'NCCL_DEBUG', 'NCCL_DEBUG_SUBSYS', 'NCCL_DEBUG_FILE',
                      'TORCH_EXTENSIONS_DIR', 'TRITON_CACHE_DIR', 'PIK_CACHE', 'CUDA_CACHE_PATH'}
    disclosed_keys.update(k for k in env if k == 'ISOEXEC' or k.startswith('ISOEXEC_'))
    note = {'status': 'prepared-only', 'variant': manifest['variant'], 'command': command,
            'environment': {k: env[k] for k in sorted(disclosed_keys) if k in env},
            'manifest_sha256': digest(args.variant_manifest), 'input_sha256': digest(args.input_bundle),
            'config_sha256': digest(args.config),
            'tool_hashes': {p.name: digest(p) for p in sorted(here.glob('*.py'))}}
    check_prepared_identity(out, note)
    write_json(out / 'prepared.json', note)
    if not args.execute:
        print(json.dumps({'status': 'prepared-only', 'receipt': str(out / 'prepared.json')}))
        return
    gpu_preflight(out)
    Path(env['TMPDIR']).mkdir(parents=True, exist_ok=False)
    Path(env['TRITON_CACHE_DIR']).mkdir(parents=True, exist_ok=True)
    note['status'] = 'started'
    note['started_unix'] = time.time()
    write_json(out / 'launch.json', note)
    returncode = 1
    try:
        with (out / 'run.log').open('w') as log:
            # Serial CPU-only CudaUtils prewarm; no shared helper compilation races.
            prewarm_env = dict(env, CUDA_VISIBLE_DEVICES='')
            subprocess.run([sys.executable, '-B', '-c',
                            'from triton.backends.nvidia.driver import CudaUtils; CudaUtils()'],
                           env=prewarm_env, stdout=log, stderr=subprocess.STDOUT, check=True)
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
            returncode = result.returncode
    finally:
        write_json(out / 'exit.json', {'returncode': returncode, 'finished_unix': time.time()})
    raise SystemExit(returncode)


if __name__ == '__main__':
    main()
