"""CPU checks first, then bounded SM90 parity and compile-cache checks. No cluster operations."""

import json
import os
import subprocess
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/root/IsoExec')
SOURCE = Path(os.environ.get('ISOEXEC_VALIDATION_SOURCE', str(ROOT)))
app = modal.App('isoexec-runtime-scalars')
# Same locked environment and precompiled, unchanged MoE C++ sources as the
# preceding parity run. Copy the complete frozen candidate over its Python tree.
image = (modal.Image.from_id('im-keP0RpPffaNufWSPPVEsAR')
         .add_local_dir(str(SOURCE / 'isoexec'), '/root/IsoExec/isoexec', copy=True,
                        ignore=['**/__pycache__/**', '**/*.pyc'])
         .run_commands(
             'cd /root/IsoExec && PYTHONPATH=/root/IsoExec python -m pytest -q -p no:cacheprovider '
             'isoexec/ops/collectives/tests/test_pik_fastlaunch_cpu.py '
             'isoexec/ops/collectives/tests/test_group_metadata_cache_cpu.py '
             'isoexec/ops/collectives/tests/test_pik_vec_admission_cpu.py '
             'isoexec/ops/collectives/tests/test_pik_ar_vec_cpu.py '
             'isoexec/ops/collectives/tests/test_pik_sym_pool_key_cpu.py '
             'isoexec/ops/collectives/tests/test_pik_transport_observability_cpu.py '
             'isoexec/ops/moe/tests/test_engine_dispatch_specialization_cpu.py '
             'isoexec/ops/mm/tests/test_mm_vendor_provenance_cpu.py '
             'isoexec/ops/mm/tests/test_mm_runtime_seam_cpu.py')
         .run_commands(
             'cd /root/IsoExec && mkdir -p /tmp/isoexec-driver-stub && '
             'ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /tmp/isoexec-driver-stub/libcuda.so.1 && '
             'PYTHONPATH=/root/IsoExec LD_LIBRARY_PATH=/tmp/isoexec-driver-stub:$LD_LIBRARY_PATH '
             'LIBRARY_PATH=/usr/local/cuda/lib64/stubs:$LIBRARY_PATH MAX_JOBS=4 '
             'python -c \'from isoexec.ops.moe.moe_sm90._extension import extension; extension(); '
             'print("CPU MoE precompile complete")\''))


@app.function(image=image, timeout=180, retries=0, max_containers=1, single_use_containers=True)
def cpu_preflight():
    return 'CPU checks and MoE precompile complete; no GPU allocated'


@app.function(image=image, gpu=['H100!:2', 'H200:2'], cpu=(4, 8), memory=(16384, 32768),
              timeout=240, startup_timeout=60, retries=0, max_containers=1,
              scaledown_window=2, single_use_containers=True)
def verify():
    import torch
    import triton

    start = time.monotonic()
    hardware = {'gpu': torch.cuda.get_device_name(), 'count': torch.cuda.device_count(),
                'torch': str(torch.__version__), 'triton': str(triton.__version__)}
    print(json.dumps(hardware), flush=True)
    env = os.environ | {'PYTHONPATH': '/root/IsoExec', 'OMP_NUM_THREADS': '1', 'MAX_JOBS': '4',
                        'ISOEXEC_TEST_EP_WORLD': str(torch.cuda.device_count()),
                        'ISOEXEC_PIK_FASTLAUNCH': '1', 'ISOEXEC_PIK_FUSED_BARRIER': '0'}
    commands = [
        ['python', '-m', 'pytest', '-q', '-s', '-p', 'no:cacheprovider',
         'isoexec/ops/moe/tests/test_engine_dispatch_gpu.py'],
        ['python', '-m', 'pytest', '-q', '-s', '-p', 'no:cacheprovider',
         'isoexec/ops/mm/tests/test_launch_memo_gpu.py'],
        ['python', 'isoexec/ops/mm/tests/mm_tiles_plumbing_gpu.py'],
        ['python', '-m', 'pytest', '-q', '-s', '-p', 'no:cacheprovider',
         'isoexec/ops/moe/tests/test_engine_ep_dispatch_gpu.py'],
        ['python', '-m', 'pytest', '-q', '-s', '-p', 'no:cacheprovider',
         'isoexec/ops/collectives/tests/test_pik_decode_gpu.py'],
    ]
    results = []
    for command in commands:
        print('RUN ' + ' '.join(command), flush=True)
        remaining = max(1, int(215 - (time.monotonic() - start)))
        try:
            done = subprocess.run(command, cwd='/root/IsoExec', env=env, capture_output=True,
                                  text=True, timeout=remaining, check=False)
            row = {'command': command, 'returncode': done.returncode,
                   'stdout': done.stdout, 'stderr': done.stderr}
        except subprocess.TimeoutExpired:
            row = {'command': command, 'returncode': 124, 'stdout': '', 'stderr': 'bounded check timed out'}
        results.append(row)
        print(row['stdout'], flush=True)
        print(row['stderr'][-6000:], flush=True)
        if row['returncode']:
            break
    seconds = time.monotonic() - start
    rate = 4.54 if 'H200' in hardware['gpu'] else 3.95
    return {'hardware': hardware, 'results': results, 'seconds': seconds,
            'resource_cost_estimate_usd': seconds * (hardware['count'] * rate + 8 * 0.0473 + 32 * 0.008) / 3600}


@app.local_entrypoint()
def main(cpu_only: bool = False):
    if cpu_only:
        print(cpu_preflight.remote())
        return
    result = verify.remote()
    manifest = SOURCE / 'validation-source.json'
    if manifest.exists():
        result['source_manifest'] = json.loads(manifest.read_text())
    path = Path('/tmp/isoexec-runtime-scalars.json')
    path.write_text(json.dumps(result, indent=2))
    print(f"Result: {path}; function resource estimate=${result['resource_cost_estimate_usd']:.3f}, excludes build/startup")
    if len(result['results']) != 5 or any(row['returncode'] for row in result['results']):
        raise RuntimeError('Parity or compile-cache checks failed')
