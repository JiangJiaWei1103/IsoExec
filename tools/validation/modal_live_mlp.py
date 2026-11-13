"""CPU checks before bounded activation/GEMM or four-rank MoE checks."""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import modal

ROOT=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/root/IsoExec')
SOURCE=Path(os.environ.get('ISOEXEC_VALIDATION_SOURCE',str(ROOT)))
app=modal.App('isoexec-live-mlp')
prepared=os.environ.get('ISOEXEC_LIVE_MLP_IMAGE')
image=modal.Image.from_id(prepared or 'im-18AN8CX1QT1oTvlJTt0jES')
if not prepared:
    image=image.add_local_dir(str(SOURCE/'isoexec'),'/root/IsoExec/isoexec',copy=True,
                              ignore=['**/csrc/**','**/__pycache__/**','**/*.pyc'])


def _source_manifest():
    manifest=json.loads((SOURCE/'validation-source.json').read_text())
    for path,digest in manifest['sha256'].items():
        if hashlib.sha256((SOURCE/path).read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'frozen source changed: {path}')
    manifest['csrc_sha256']={str(p.relative_to(SOURCE)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (SOURCE/'isoexec').rglob('*') if p.is_file() and 'csrc' in p.parts}
    return manifest


def _check_sources(manifest):
    for path,digest in (manifest['sha256']|manifest['csrc_sha256']).items():
        if hashlib.sha256((Path('/root/IsoExec')/path).read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'prepared image source mismatch: {path}')


@app.function(image=image,cpu=(2,4),memory=(8192,16384),timeout=180,retries=0,
              max_containers=1,single_use_containers=True)
def cpu(suite: str, manifest):
    _check_sources(manifest)
    paths=['isoexec/nn/tests/test_gemm_census_cpu.py','isoexec/nn/tests/test_slots_cpu.py',
           'isoexec/compiler/realization/tests/test_graph_cpu.py',
           'isoexec/ops/mm/tests/test_no_grad_dispatch_cpu.py','isoexec/ops/mm/tests/test_mm_runtime_seam_cpu.py',
           'isoexec/checks/tests/test_twin_classes_cpu.py',
           'isoexec/nn/tests/test_accelerator_resolution_cpu.py',
           'isoexec/nn/tests/test_mlp_cpu.py',
           'isoexec/ops/tests/test_production_aliases_cpu.py',
           'isoexec/ops/tests/test_resolve_cpu.py',
           'isoexec/ops/moe/moe_sm90/tests/test_owner_combine_unified_cpu.py',
           'isoexec/ops/moe/moe_sm90/tests/test_after_fc2_owner_cpu.py',
           'isoexec/ops/moe/tests/test_engine_ep_dispatch_cpu.py']
    if suite=='ep4':
        paths=['isoexec/ops/moe/moe_sm90/tests/test_owner_combine_unified_cpu.py',
               'isoexec/ops/moe/moe_sm90/tests/test_after_fc2_owner_cpu.py']
    elif suite=='prefill':
        paths=['isoexec/nn/tests/test_gemm_census_cpu.py','isoexec/ops/mm/tests/test_mm_runtime_seam_cpu.py']
    env=os.environ|{'PYTHONPATH':'/root/IsoExec','OMP_NUM_THREADS':'1',
        'LD_LIBRARY_PATH':'/tmp/isoexec-driver-stub:'+os.environ.get('LD_LIBRARY_PATH','')}
    r=subprocess.run(['python','-m','pytest','-q','-p','no:cacheprovider',*paths],cwd='/root/IsoExec',env=env,
                     capture_output=True,text=True,timeout=150,check=False)
    print(r.stdout,flush=True);print(r.stderr[-4000:],flush=True)
    return {'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr}


@app.function(image=image,gpu=['H200','H100!'],cpu=(2,4),memory=(8192,16384),timeout=150,startup_timeout=60,
              retries=0,max_containers=1,scaledown_window=2,single_use_containers=True)
def verify(suite: str, manifest):
    _check_sources(manifest)
    import torch
    start=time.monotonic();results=[]
    env=os.environ|{'PYTHONPATH':'/root/IsoExec','OMP_NUM_THREADS':'1','ISOEXEC_PIK_FASTLAUNCH':'1'}
    commands=(['python','-m','pytest','-q','-s','-p','no:cacheprovider',
                      'isoexec/ops/mlp/mlp_sm90/tests/test_silu_mul_gpu.py'],
                    ['python','isoexec/ops/mm/tests/bench_live_mlp_gpu.py']) if suite=='activation' else (
                    ['python','isoexec/ops/mm/tests/bench_live_mlp_gpu.py','--prefill-only'],) if suite=='prefill' else (
                    ['python','isoexec/ops/mm/tests/mm_tiles_plumbing_gpu.py'],)
    for command in commands:
        try:
            r=subprocess.run(command,cwd='/root/IsoExec',env=env,capture_output=True,text=True,
                             timeout=max(1,int(125-(time.monotonic()-start))),check=False)
            row={'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
        except subprocess.TimeoutExpired:
            row={'returncode':124,'stdout':'','stderr':'bounded check timed out'}
        print(row['stdout'],flush=True);print(row['stderr'][-4000:],flush=True);results.append(row)
        if row['returncode']:break
    seconds=time.monotonic()-start;rate=4.54 if 'H200' in torch.cuda.get_device_name() else 3.95
    return {'gpu':torch.cuda.get_device_name(),'seconds':seconds,'results':results,
            'resource_cost_estimate_usd':seconds*(rate+4*.0473+16*.008)/3600}


@app.function(image=image,gpu=['H200:4','H100!:4'],cpu=(4,8),memory=(16384,32768),timeout=160,startup_timeout=60,
              retries=0,max_containers=1,scaledown_window=2,single_use_containers=True)
def ep4(tokens: int, manifest):
    _check_sources(manifest)
    import torch
    start=time.monotonic()
    env=os.environ|{'PYTHONPATH':'/root/IsoExec','OMP_NUM_THREADS':'1',
                   'ISOEXEC_TEST_EP_WORLD':'4','ISOEXEC_TEST_EP_TOKENS':str(tokens),'ISOEXEC_PIK_FASTLAUNCH':'1'}
    r=subprocess.run(['python','-m','pytest','-q','-s','-p','no:cacheprovider',
        'isoexec/ops/moe/tests/test_engine_p2p_gpu.py','-k','peer_return_words_real_experts_graph_and_timing'],
        cwd='/root/IsoExec',env=env,capture_output=True,text=True,timeout=135,check=False)
    print(r.stdout,flush=True);print(r.stderr[-6000:],flush=True)
    seconds=time.monotonic()-start
    rate=4.54 if 'H200' in torch.cuda.get_device_name() else 3.95
    return {'gpu':torch.cuda.get_device_name(),'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr,
            'seconds':seconds,'resource_cost_estimate_usd':seconds*(4*rate+8*.0473+32*.008)/3600}


@app.local_entrypoint()
def main(stage:str='cpu',suite:str='activation',tokens:int=400):
    if suite not in ('activation','tiles','ep4','prefill'):raise ValueError('unknown suite')
    if not 1<=tokens<=8192:raise ValueError('tokens must fit the validated peer buffer')
    manifest=_source_manifest()
    if stage=='cpu':
        r=cpu.remote(suite,manifest);Path('/tmp/isoexec-live-mlp-cpu.json').write_text(json.dumps(r,indent=2))
        assert r['returncode']==0
        Path('/tmp/isoexec-live-mlp-image.json').write_text(json.dumps(
            {'image_id':image.object_id,'source':str(SOURCE),'source_manifest':manifest}))
        print('GPU-ready '+image.object_id)
    elif stage=='gpu':
        if not prepared:raise RuntimeError('CPU checks must pass before GPU allocation')
        receipt=json.loads(Path('/tmp/isoexec-live-mlp-image.json').read_text())
        if receipt['image_id']!=prepared or receipt['source']!=str(SOURCE):
            raise RuntimeError('prepared image does not match the CPU-checked source')
        if 'source_manifest' in receipt and receipt['source_manifest']!=manifest:
            raise RuntimeError('CPU-checked source changed')
        if suite=='ep4':
            r=ep4.remote(tokens,manifest);r['source_manifest']=manifest
            Path(f'/tmp/isoexec-live-mlp-ep4-t{tokens}-gpu.json').write_text(json.dumps(r,indent=2))
            assert r['returncode']==0
            return
        r=verify.remote(suite,manifest);r['source_manifest']=manifest
        Path(f'/tmp/isoexec-live-mlp-{suite}-gpu.json').write_text(json.dumps(r,indent=2))
        assert len(r['results'])==(2 if suite=='activation' else 1) and all(v['returncode']==0 for v in r['results'])
    else:raise ValueError('stage must be cpu or gpu')
