"""Ray-owned long-prompt GLM vLLM TP4 / TP1 trainer diagnostic."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import ray


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    if not root.is_relative_to(Path('/mnt/local_store').resolve()):
        parser.error('output must be under local_store')
    root.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    inherited = {k:v for k,v in os.environ.items() if k in {
        'LD_LIBRARY_PATH','CUDA_HOME','CUDA_LIB_PATH','TMPDIR','HF_HOME','XDG_CACHE_HOME',
        'CUDA_CACHE_PATH','TRITON_CACHE_DIR','TORCH_HOME','PIK_CACHE','TORCH_EXTENSIONS_DIR',
        'TORCHINDUCTOR_CACHE_DIR','FLASHINFER_WORKSPACE_BASE'}}
    ray.init(address='auto', runtime_env={'env_vars':inherited,'py_executable':sys.executable})

    @ray.remote(num_gpus=4)
    class Gate:
        def run(self):
            env = dict(os.environ, PYTHONPATH=str(repo))
            env['CUDA_VISIBLE_DEVICES'] = ','.join(str(int(g)) for g in ray.get_gpu_ids())
            command = [sys.executable, str(repo/'examples/validation/gate_glm_engine.py'),
                '--model','/mnt/local_store/models/GLM-4.7-Flash','--tp','4',
                '--prompts','/mnt/local_store/isoexec-bringup/glm/sglang-long-prompts.json',
                '--max-tokens','128','--output',str(root/'gate.json')]
            result = {'ray_gpu_ids':ray.get_gpu_ids(),'phases':[]}
            for phase in ['engine','reference']:
                with (root/f'{phase}.log').open('w') as log:
                    code = subprocess.run(command+['--phase',phase],env=env,stdout=log,stderr=subprocess.STDOUT).returncode
                result['phases'].append({'phase':phase,'exit_code':code})
                if not (root/'gate.json').exists():
                    break
            return result

    actor = Gate.remote()
    try:
        result = ray.get(actor.run.remote())
        (root/'launch.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
        if any(r['exit_code'] for r in result['phases']):
            raise SystemExit(1)
    finally:
        ray.kill(actor)
        ray.shutdown()


if __name__ == '__main__':
    main()
