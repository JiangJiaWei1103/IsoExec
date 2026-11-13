"""CPU checks first, then one bounded collective/EP parity run. No cluster actions."""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import modal

ROOT=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/root/IsoExec')
SOURCE=Path(os.environ.get('ISOEXEC_VALIDATION_SOURCE',str(ROOT)))
app=modal.App('isoexec-throughput')
prepared=os.environ.get('ISOEXEC_THROUGHPUT_CPU_IMAGE')
image=modal.Image.from_id(prepared or os.environ.get('ISOEXEC_THROUGHPUT_BASE_IMAGE','im-LFh96x2m2a342qgEO6uznH'))
if not prepared:
    image=image.add_local_dir(str(SOURCE/'isoexec'),'/root/IsoExec/isoexec',copy=True,
                              ignore=['**/csrc/**','**/__pycache__/**','**/*.pyc'])
    if os.environ.get('ISOEXEC_THROUGHPUT_BASE_HAS_SGLANG')!='1':
        image=image.run_commands('pip install --no-deps sglang==0.5.23 sglang-kernel==0.4.10 gguf==0.19.0')


@app.function(image=image,cpu=(2,4),memory=(8192,16384),timeout=360,retries=0,
              max_containers=1,single_use_containers=True)
def cpu():
    env=os.environ|{'PYTHONPATH':'/root/IsoExec','OMP_NUM_THREADS':'1',
                   'LD_LIBRARY_PATH':'/tmp/isoexec-driver-stub:'+os.environ.get('LD_LIBRARY_PATH','')}
    paths=['isoexec/ops/collectives/tests/test_pik_root_cast_cpu.py',
           'isoexec/ops/collectives/tests/test_pik_vec_admission_cpu.py',
           'isoexec/ops/collectives/tests/test_pik_fused_barrier_cpu.py',
           'isoexec/runtimes/sglang/tests/test_request_capacity_cpu.py',
           'isoexec/runtimes/sglang/tests/test_state_pool_cpu.py',
           'isoexec/runtimes/sglang/tests/test_state_rows_cpu.py']
    r=subprocess.run(['python','-m','pytest','-q','-p','no:cacheprovider',*paths],cwd='/root/IsoExec',
                     env=env,capture_output=True,text=True,timeout=300,check=False)
    print(r.stdout,flush=True);print(r.stderr[-4000:],flush=True)
    return {'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr}


gpu_types=(['H200:4','H100!:4'] if os.environ.get('ISOEXEC_THROUGHPUT_GPUS')=='4'
           else ['H200:4','H100!:4','H200:2','H100!:2'])


@app.function(image=image,gpu=gpu_types,cpu=(4,8),memory=(16384,32768),
              timeout=180,startup_timeout=60,retries=0,max_containers=1,scaledown_window=2,single_use_containers=True)
def verify(root_only:bool=False):
    import torch
    start=time.monotonic();results=[]
    env=os.environ|{'PYTHONPATH':'/root/IsoExec','OMP_NUM_THREADS':'1',
                   'ISOEXEC_TEST_EP_WORLD':str(torch.cuda.device_count()),'ISOEXEC_PIK_FASTLAUNCH':'1',
                   'ISOEXEC_PIK_FUSED_BARRIER':'0'}
    paths=['isoexec/ops/collectives/tests/test_pik_root_cast_gpu.py']
    if not root_only:paths.append('isoexec/ops/moe/tests/test_engine_p2p_gpu.py::test_peer_return_words_real_experts_graph_and_timing')
    for path in paths:
        print('RUN '+path,flush=True)
        try:
            r=subprocess.run(['python','-m','pytest','-q','-s','-p','no:cacheprovider',path],
                    cwd='/root/IsoExec',env=env,capture_output=True,text=True,check=False,
                    timeout=max(1,int(150-(time.monotonic()-start))))
            row={'path':path,'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
        except subprocess.TimeoutExpired:
            row={'path':path,'returncode':124,'stdout':'','stderr':'bounded check timed out'}
        print(row['stdout'],flush=True);print(row['stderr'][-4000:],flush=True);results.append(row)
        if row['returncode']:break
    seconds=time.monotonic()-start;rate=4.54 if 'H200' in torch.cuda.get_device_name() else 3.95
    return {'gpu':torch.cuda.get_device_name(),'count':torch.cuda.device_count(),'seconds':seconds,
            'results':results,'resource_cost_estimate_usd':seconds*(torch.cuda.device_count()*rate+8*.0473+32*.008)/3600}


@app.local_entrypoint()
def main(stage:str='cpu',root_only:bool=False):
    # Fail before allocating a GPU if its cached MoE extension no longer
    # represents the CUDA sources being tested.
    baseline='29dd0dc8864e4dc584319b8b6bc066f771c5b374'
    cuda_root=SOURCE/'isoexec/ops/moe/moe_sm90'
    for path in [*(cuda_root/'csrc').glob('*'),cuda_root/'_extension.py']:
        if path.is_file():
            relative=path.relative_to(SOURCE).as_posix()
            original=subprocess.check_output(['git','show',baseline+':'+relative],cwd=ROOT)
            if path.read_bytes()!=original:
                raise RuntimeError('Changed CUDA/extension sources need CPU compilation: '+relative)
    manifest_path=SOURCE/'validation-source.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
    else:
        names=('isoexec/core/flags.py','isoexec/runtimes/sglang/_state_pool.py',
               'isoexec/ops/collectives/pik/allreduce.py','isoexec/ops/collectives/pik/linear.py',
               'isoexec/ops/collectives/pik/integrations/vllm_patch.py',
               'isoexec/ops/collectives/tests/test_pik_root_cast_gpu.py')
        manifest={'files':{name:hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() for name in names}}
    if stage in ('cpu','all'):
        r=cpu.remote();r['source_manifest']=manifest
        Path('/tmp/isoexec-throughput-cpu.json').write_text(json.dumps(r,indent=2))
        assert r['returncode']==0
        Path('/tmp/isoexec-throughput-image.json').write_text(json.dumps({'image_id':image.object_id,'source':str(SOURCE)}))
        print('CPU passed; GPU-ready image '+image.object_id)
    if stage in ('gpu','all'):
        r=verify.remote(root_only);r['source_manifest']=manifest
        Path('/tmp/isoexec-throughput-gpu.json').write_text(json.dumps(r,indent=2))
        assert len(r['results'])==(1 if root_only else 2) and all(x['returncode']==0 for x in r['results'])
    elif stage!='cpu':raise ValueError('stage must be cpu, gpu or all')
