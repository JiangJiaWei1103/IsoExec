"""CPU-compile GDN/MoE first, then one bounded decode parity/performance run. No cluster access."""
import json
import os
import subprocess
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/root/IsoExec')
SOURCE = Path(os.environ.get('ISOEXEC_VALIDATION_SOURCE', str(ROOT)))
TEST_SOURCE = Path(os.environ.get('ISOEXEC_VALIDATION_TEST_SOURCE', str(SOURCE)))
BASELINE = Path(os.environ.get('ISOEXEC_GDN_BASELINE', '/tmp/isoexec-decode-before'))
app = modal.App('isoexec-decode')
prepared = os.environ.get('ISOEXEC_DECODE_CPU_IMAGE_ID')
if prepared:
    changed_cuda = []
    if modal.is_local():
        before = json.loads(Path('/tmp/isoexec-decode-cpu-image.json').read_text())
        import hashlib

        prior_root = Path(before['source'])
        for path in (SOURCE/'isoexec').rglob('*'):
            if path.is_file() and '/csrc/' in str(path) and path.suffix in ('.cu','.cuh','.cpp','.h'):
                name = path.relative_to(SOURCE)
                old = prior_root/name
                if not old.exists() or hashlib.sha256(old.read_bytes()).digest()!=hashlib.sha256(path.read_bytes()).digest():
                    changed_cuda.append(str(name))
    image = (modal.Image.from_id(prepared)
             .add_local_dir(str(SOURCE/'isoexec'),'/root/IsoExec/isoexec',copy=True,
                            ignore=['**/csrc/**','**/__pycache__/**','**/*.pyc']))
    for path in changed_cuda:
        image=image.add_local_file(str(SOURCE/path),'/root/IsoExec/'+path,copy=True)
    if changed_cuda:
        if any(not p.startswith('isoexec/ops/gdn/gdn_cpr_sm90/csrc/') for p in changed_cuda):
            raise RuntimeError('Changed CUDA sources require a fresh full CPU prepare: '+repr(changed_cuda))
        image=image.run_commands(
            'cd /root/IsoExec && LD_LIBRARY_PATH=/tmp/isoexec-driver-stub:$LD_LIBRARY_PATH '
            'LIBRARY_PATH=/usr/local/cuda/lib64/stubs:$LIBRARY_PATH '
            'python -c \'from isoexec.ops.gdn.gdn_cpr_sm90._extension import extension; extension(); print("Changed GDN sources CPU compiled")\'')
else:
    image = (modal.Image.from_id('im-GEy2YYhcNXfFxi5ksj8ytB')
             .add_local_dir(str(SOURCE/'isoexec'), '/root/IsoExec/isoexec', copy=True,
                            ignore=['**/__pycache__/**','**/*.pyc'])
             .add_local_dir(str(BASELINE/'isoexec/ops/gdn/gdn_cpr_sm90/csrc'),
                            '/root/gdn_decode_before/csrc',copy=True)
             .env({'ISOEXEC_GDN_BASELINE_CSRC':'/root/gdn_decode_before/csrc','OMP_NUM_THREADS':'1',
                   'PYTHONPATH':'/root/IsoExec','MAX_JOBS':'2'})
             .run_commands(
                 'cd /root/IsoExec && python -m pytest -q -p no:cacheprovider '
                 'isoexec/ops/moe/tests/test_engine_ep_dispatch_cpu.py '
                 'isoexec/ops/moe/tests/test_engine_dispatch_specialization_cpu.py '
                 'isoexec/ops/collectives/tests/test_group_metadata_cache_cpu.py '
                 'isoexec/ops/collectives/tests/test_pik_vec_admission_cpu.py',
                 'cd /root/IsoExec && LD_LIBRARY_PATH=/tmp/isoexec-driver-stub:$LD_LIBRARY_PATH '
                 'LIBRARY_PATH=/usr/local/cuda/lib64/stubs:$LIBRARY_PATH '
                 'python -c \'from isoexec.ops.moe.moe_sm90._extension import extension; extension(); print("MoE CPU compiled")\'',
                 'cd /root/IsoExec && LD_LIBRARY_PATH=/tmp/isoexec-driver-stub:$LD_LIBRARY_PATH '
                 'LIBRARY_PATH=/usr/local/cuda/lib64/stubs:$LIBRARY_PATH '
                 'python -c \'from isoexec.ops.gdn.gdn_cpr_sm90._extension import extension; extension(); print("GDN CPU compiled")\'',
                 'cd /root/IsoExec && LD_LIBRARY_PATH=/tmp/isoexec-driver-stub:$LD_LIBRARY_PATH '
                 'LIBRARY_PATH=/usr/local/cuda/lib64/stubs:$LIBRARY_PATH TORCH_CUDA_ARCH_LIST=9.0a '
                 'python -c \'from isoexec.ops.gdn.gdn_cpr_sm90.tests.test_state_encoding_perf_gpu import probe_extension; probe_extension(); print("Encoding probe and before-decode CPU compiled")\''))

# Tests can be finalized while the immutable production sources compile on CPU.
# Preserve all compiled C++/CUDA source mtimes when adding those Python tests.
for family in ('moe','gdn/gdn_cpr_sm90'):
    image = image.add_local_dir(str(TEST_SOURCE/f'isoexec/ops/{family}/tests'),
                                f'/root/IsoExec/isoexec/ops/{family}/tests',copy=True,
                                ignore=['**/csrc/**','**/__pycache__/**','**/*.pyc'])
image=image.run_commands(
    'cd /root/IsoExec && python -m pytest -q -p no:cacheprovider '
    'isoexec/ops/moe/tests/test_engine_ep_dispatch_cpu.py '
    'isoexec/ops/moe/tests/test_engine_dispatch_specialization_cpu.py '
    'isoexec/ops/collectives/tests/test_group_metadata_cache_cpu.py '
    'isoexec/ops/collectives/tests/test_pik_vec_admission_cpu.py',
    'cd /root/IsoExec && LD_LIBRARY_PATH=/tmp/isoexec-driver-stub:$LD_LIBRARY_PATH '
    'LIBRARY_PATH=/usr/local/cuda/lib64/stubs:$LIBRARY_PATH TORCH_CUDA_ARCH_LIST=9.0a '
    'python -c \'from isoexec.ops.gdn.gdn_cpr_sm90.tests.test_state_encoding_perf_gpu import probe_extension; probe_extension(); print("Final baseline/probe CPU precompile complete")\'')


@app.function(image=image,timeout=180,retries=0,max_containers=1,single_use_containers=True)
def cpu_preflight():
    return 'CPU checks and GDN/MoE/probe compilation passed; no GPU allocated'


@app.function(image=image,gpu=['H100!:2','H200:2'],cpu=(4,8),memory=(16384,32768),
              timeout=300,startup_timeout=60,retries=0,max_containers=1,scaledown_window=2,
              single_use_containers=True)
def verify():
    import torch
    start=time.monotonic()
    env=os.environ|{'ISOEXEC_TEST_EP_WORLD':str(torch.cuda.device_count()),'ISOEXEC_PIK_FASTLAUNCH':'1',
                    'ISOEXEC_PIK_FUSED_BARRIER':'0','ISOEXEC_MOE_EP_P2P':'1'}
    paths=[
        'isoexec/ops/gdn/gdn_cpr_sm90/tests/test_state_encoding_perf_gpu.py',
        'isoexec/ops/gdn/gdn_cpr_sm90/tests/test_request_state_gpu.py',
        'isoexec/ops/gdn/gdn_cpr_sm90/tests/test_engine_state_gpu.py',
        'isoexec/ops/moe/tests/test_engine_p2p_gpu.py',
        'isoexec/ops/moe/tests/test_engine_ep_dispatch_gpu.py',
        'isoexec/ops/moe/tests/test_engine_dispatch_gpu.py',
    ]
    results=[]
    for path in paths:
        print('RUN '+path,flush=True)
        cmd=['python','-m','pytest','-q','-s','-p','no:cacheprovider',path]
        try:
            done=subprocess.run(cmd,cwd='/root/IsoExec',env=env,capture_output=True,text=True,
                                timeout=max(1,int(275-(time.monotonic()-start))),check=False)
            row={'path':path,'returncode':done.returncode,'stdout':done.stdout,'stderr':done.stderr}
        except subprocess.TimeoutExpired:
            row={'path':path,'returncode':124,'stdout':'','stderr':'bounded check timed out'}
        print(row['stdout'],flush=True);print(row['stderr'][-5000:],flush=True)
        results.append(row)
        if row['returncode']:break
    seconds=time.monotonic()-start
    rate=4.54 if 'H200' in torch.cuda.get_device_name() else 3.95
    return {'gpu':torch.cuda.get_device_name(),'count':torch.cuda.device_count(),'seconds':seconds,
            'results':results,'resource_cost_estimate_usd':seconds*(torch.cuda.device_count()*rate+8*.0473+32*.008)/3600}


@app.local_entrypoint()
def main(cpu_only:bool=False):
    if cpu_only:
        print(cpu_preflight.remote())
        data={'image_id':image.object_id,'source':str(SOURCE)}
        Path('/tmp/isoexec-decode-cpu-image.json').write_text(json.dumps(data,indent=2))
        print(data)
        return
    result=verify.remote()
    Path('/tmp/isoexec-decode.json').write_text(json.dumps(result,indent=2))
    print('Result: /tmp/isoexec-decode.json; function resource estimate $'+str(result['resource_cost_estimate_usd']))
    if len(result['results'])!=6 or any(r['returncode'] for r in result['results']):
        raise RuntimeError('Decode checks failed')
