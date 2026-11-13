"""Bounded single-GPU execution-plan measurement; no weight downloads or cluster operations."""
import json
import os
import subprocess
import time
from pathlib import Path

import modal

ROOT=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/root/IsoExec')
SOURCE=Path(os.environ.get('ISOEXEC_VALIDATION_SOURCE',str(ROOT)))
app=modal.App('isoexec-decode-plans')
image=modal.Image.from_id('im-fBuMdVN5wAv1PBvWKU5kol')
for name in ('isoexec/ops/mm/launch.py','isoexec/ops/mm/mm_tiles.py','isoexec/ops/mm/tests/bench_decode_plans_gpu.py'):
    image=image.add_local_file(str(SOURCE/name),'/root/IsoExec/'+name,copy=True)


@app.function(image=image,gpu=['H200','H100!'],cpu=(2,4),memory=(8192,16384),timeout=180,
              startup_timeout=60,retries=0,max_containers=1,scaledown_window=2,single_use_containers=True)
def measure():
    import torch
    start=time.monotonic()
    done=subprocess.run(['python','isoexec/ops/mm/tests/bench_decode_plans_gpu.py'],cwd='/root/IsoExec',
                        capture_output=True,text=True,timeout=160,check=False)
    print(done.stdout,flush=True);print(done.stderr[-5000:],flush=True)
    seconds=time.monotonic()-start
    data=None
    for line in done.stdout.splitlines():
        if line.startswith('RESULT_JSON='):data=json.loads(line.split('=',1)[1])
    rate=4.54 if 'H200' in torch.cuda.get_device_name() else 3.95
    return {'returncode':done.returncode,'data':data,'stdout':done.stdout,'stderr':done.stderr,
            'seconds':seconds,'resource_cost_estimate_usd':seconds*(rate+4*.0473+16*.008)/3600}


@app.local_entrypoint()
def main():
    result=measure.remote()
    Path('/tmp/isoexec-decode-plans.json').write_text(json.dumps(result,indent=2))
    print('Result: /tmp/isoexec-decode-plans.json; function resource estimate $'+str(result['resource_cost_estimate_usd']))
    if result['returncode'] or result['data'] is None:raise RuntimeError('Plan measurement failed')
