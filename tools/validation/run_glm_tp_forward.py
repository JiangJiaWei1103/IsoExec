"""Ray-owned real GLM tensor-parallel forward comparison against a qualified receipt."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import ray


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tp', type=int, choices=(2, 4, 8), default=4)
    p.add_argument('--model', default='/mnt/local_store/models/GLM-4.7-Flash')
    p.add_argument('--reference', default='/mnt/local_store/isoexec-bringup/glm/vllm-eager.json')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if not a.out.resolve().is_relative_to(Path('/mnt/local_store').resolve()):
        p.error('output must be under local_store')
    a.out.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    inherited = {k:v for k,v in os.environ.items() if k in {
        'LD_LIBRARY_PATH','CUDA_HOME','CUDA_LIB_PATH','TMPDIR','HF_HOME','XDG_CACHE_HOME',
        'CUDA_CACHE_PATH','TRITON_CACHE_DIR','TORCH_HOME','PIK_CACHE','TORCH_EXTENSIONS_DIR',
        'TORCHINDUCTOR_CACHE_DIR','FLASHINFER_WORKSPACE_BASE'}}
    ray.init(address='auto', runtime_env={'env_vars':inherited,'py_executable':sys.executable})

    @ray.remote(num_gpus=a.tp)
    class Gate:
        def run(self):
            env = dict(os.environ, PYTHONPATH=str(repo))
            env['CUDA_VISIBLE_DEVICES'] = ','.join(str(int(g)) for g in ray.get_gpu_ids())
            command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                f'--nproc-per-node={a.tp}', str(repo/'examples/validation/gate_glm_tp_backward.py'),
                '--model', a.model, '--engine-receipt', a.reference, '--tp1-receipt', a.reference,
                '--output', str(a.out/'gate.json'), '--forward-only']
            with (a.out/'run.log').open('w') as log:
                code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            return {'exit_code':code,'ray_gpu_ids':ray.get_gpu_ids(),'command':command}

    actor = Gate.remote()
    try:
        result = ray.get(actor.run.remote())
        (a.out/'launch.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
        if result['exit_code']:
            raise SystemExit(result['exit_code'])
    finally:
        ray.kill(actor)
        ray.shutdown()


if __name__ == '__main__':
    main()
