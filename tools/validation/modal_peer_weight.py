"""Bounded post-FC2 weighting parity, expert-capacity measurement and tile certification."""
import json
import os
import subprocess
import time
from pathlib import Path

import modal

ROOT=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/root/IsoExec')
SOURCE=Path(os.environ.get('ISOEXEC_VALIDATION_SOURCE',str(ROOT)))
app=modal.App('isoexec-peer-weight')
prepared=os.environ.get('ISOEXEC_PEER_CPU_IMAGE_ID')
image=modal.Image.from_id(prepared or 'im-LSR5WFxV5rF7VdE1YOTvAQ')
files=('isoexec/ops/moe/engine_p2p.py','isoexec/ops/moe/expert_parallel.py',
             'isoexec/ops/moe/moe_sm90/integration.py','isoexec/ops/moe/tests/test_engine_p2p_gpu.py',
             'isoexec/ops/moe/tests/bench_expert_capacity_gpu.py','isoexec/ops/mm/mm_tiles.py',
             'isoexec/ops/moe/moe_sm90/ops.py','isoexec/ops/moe/moe_sm90/csrc/bindings.cpp',
             'isoexec/ops/moe/moe_sm90/csrc/gemm.cu','isoexec/ops/moe/moe_sm90/csrc/routing.cu',
             'isoexec/ops/moe/moe_sm90/csrc/counts_plan.cuh','isoexec/ops/moe/moe_sm90/padded_routes.py')
if not prepared:
    for name in files:
        image=image.add_local_file(str(SOURCE/name),'/root/IsoExec/'+name,copy=True)
    image=image.run_commands(
        'cd /root/IsoExec && LD_LIBRARY_PATH=/tmp/isoexec-driver-stub:$LD_LIBRARY_PATH '
        'LIBRARY_PATH=/usr/local/cuda/lib64/stubs:$LIBRARY_PATH '
        'python -c \'from isoexec.ops.moe.moe_sm90._extension import extension; '
        'e=extension(); assert hasattr(e,"gemm_with_tile_rows") and hasattr(e,"counts_plan_with_tile_rows"); '
        'print("MoE tile_rows CPU compiled")\'')
else:
    # CUDA sources are deliberately left untouched after CPU compilation.
    previous=Path(os.environ['ISOEXEC_PEER_IMAGE_SOURCE']) if os.environ.get('ISOEXEC_PEER_IMAGE_SOURCE') else None
    for name in files:
        if previous and name.endswith(('.cpp','.cu','.cuh')) and (SOURCE/name).read_bytes()!=(previous/name).read_bytes():
            raise RuntimeError('CUDA sources changed; CPU-compile this source before allocating GPUs')
        if name.endswith('.py') and (SOURCE/name).is_file():
            if previous and (previous/name).is_file() and (SOURCE/name).read_bytes()==(previous/name).read_bytes():
                continue
            image=image.add_local_file(str(SOURCE/name),'/root/IsoExec/'+name,copy=True)


@app.function(image=image,timeout=180,retries=0,max_containers=1,single_use_containers=True)
def cpu_preflight():
    return 'MoE tile_rows CPU compile passed; no GPU allocated'


gpu_count=int(os.environ.get('ISOEXEC_VALIDATION_GPUS','2'))
assert gpu_count in (2,4)


@app.function(image=image,gpu=[f'H200:{gpu_count}',f'H100!:{gpu_count}'],cpu=(4,8),memory=(16384,32768),timeout=180,
              startup_timeout=60,retries=0,max_containers=1,scaledown_window=2,single_use_containers=True)
def verify(skip_weight_pairs:bool=False):
    import torch
    start=time.monotonic()
    env=os.environ|{'PYTHONPATH':'/root/IsoExec','ISOEXEC_TEST_EP_WORLD':str(torch.cuda.device_count()),
                   'ISOEXEC_PIK_FASTLAUNCH':'1','ISOEXEC_MOE_EP_P2P':'1','OMP_NUM_THREADS':'1'}
    base=['python','-m','pytest','-q','-s','-p','no:cacheprovider']
    commands=[
        base+['isoexec/ops/moe/tests/test_engine_p2p_gpu.py::test_every_bf16_pair_matches_torch_post_fc2_weighting'],
        base+['isoexec/ops/moe/tests/test_engine_p2p_gpu.py::test_peer_return_words_real_experts_graph_and_timing'],
        base+['isoexec/ops/moe/tests/test_engine_ep_dispatch_gpu.py'],
        ['python','isoexec/ops/moe/tests/bench_expert_capacity_gpu.py'],
        ['python','isoexec/ops/mm/tests/mm_tiles_plumbing_gpu.py'],
    ]
    if skip_weight_pairs:
        commands=commands[1:]
    results=[]
    for command in commands:
        print('RUN '+' '.join(command),flush=True)
        try:
            done=subprocess.run(command,cwd='/root/IsoExec',env=env,capture_output=True,text=True,
                                timeout=max(1,int(155-(time.monotonic()-start))),check=False)
            row={'command':command,'returncode':done.returncode,'stdout':done.stdout,'stderr':done.stderr}
        except subprocess.TimeoutExpired:
            row={'command':command,'returncode':124,'stdout':'','stderr':'bounded check timed out'}
        results.append(row);print(row['stdout'],flush=True);print(row['stderr'][-5000:],flush=True)
        if row['returncode']:break
    seconds=time.monotonic()-start
    rate=4.54 if 'H200' in torch.cuda.get_device_name() else 3.95
    return {'gpu':torch.cuda.get_device_name(),'count':torch.cuda.device_count(),'seconds':seconds,
            'results':results,'resource_cost_estimate_usd':seconds*(torch.cuda.device_count()*rate+8*.0473+32*.008)/3600}


@app.local_entrypoint()
def main(cpu_only:bool=False,skip_weight_pairs:bool=False):
    if cpu_only:
        print(cpu_preflight.remote())
        Path('/tmp/isoexec-peer-cpu-image.json').write_text(json.dumps(
            {'image_id':image.object_id,'source':str(SOURCE)},indent=2))
        print(image.object_id)
        return
    result=verify.remote(skip_weight_pairs)
    result['source_manifest']=json.loads((SOURCE/'validation-source.json').read_text())
    Path('/tmp/isoexec-peer-weight.json').write_text(json.dumps(result,indent=2))
    print('Result: /tmp/isoexec-peer-weight.json; function resource estimate $'+str(result['resource_cost_estimate_usd']))
    if len(result['results'])!=(4 if skip_weight_pairs else 5) or any(r['returncode'] for r in result['results']):raise RuntimeError('Checks failed')
