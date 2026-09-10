"""Reserve one Ray GPU for real MiMo graph/sleep/update and fresh trainer scoring.

Run after sourcing /mnt/local_store/isoexec-bringup/env.sh. All subprocess
artifacts remain in local_store; the actor releases its GPU even after failure.
"""
import json
import os
from pathlib import Path
import subprocess

import ray

ROOT = Path('/mnt/local_store/isoexec-bringup')
REPO = Path(__file__).resolve().parents[2]


def main():
    inherited = {k: v for k, v in os.environ.items()
                 if k in {'LD_LIBRARY_PATH', 'CUDA_HOME', 'CUDA_LIB_PATH', 'TMPDIR',
                          'HF_HOME', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH', 'TRITON_CACHE_DIR',
                          'TORCH_HOME', 'PIK_CACHE', 'TORCH_EXTENSIONS_DIR',
                          'TORCHINDUCTOR_CACHE_DIR', 'FLASHINFER_WORKSPACE_BASE'}
                 or k.startswith('SKYRL_')}
    python = str(ROOT / 'envs/core/bin/python')
    ray.init(address='auto', runtime_env={'env_vars': inherited, 'py_executable': python})

    @ray.remote(num_gpus=1)
    class Gate:
        def run(self):
            result = {'ray_gpu_ids': ray.get_gpu_ids(), 'phases': []}
            env = dict(os.environ, PYTHONPATH=str(REPO))
            base = [python, str(REPO / 'examples/validation/gate_glm_engine.py'),
                    '--model', str(ROOT / 'models/MiMo-7B-RL'),
                    '--output', str(ROOT / 'mimo/vllm-lifecycle.json')]
            for phase in ('engine', 'reference'):
                command = base + ['--phase', phase]
                if phase == 'engine':
                    command += ['--graphs', '--sleep', '--weight-update']
                with (ROOT / f'mimo/vllm-lifecycle-{phase}.log').open('w') as log:
                    proc = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                result['phases'].append({'phase': phase, 'exit_code': proc.returncode})
                if proc.returncode:
                    break
            return result

    actor = Gate.remote()
    try:
        result = ray.get(actor.run.remote())
        (ROOT / 'mimo/vllm-lifecycle-launch.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        if any(row['exit_code'] for row in result['phases']):
            raise SystemExit(1)
    finally:
        ray.kill(actor)
        ray.shutdown()


if __name__ == '__main__':
    main()
