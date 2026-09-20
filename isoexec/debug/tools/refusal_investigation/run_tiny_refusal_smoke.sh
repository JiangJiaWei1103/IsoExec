#!/usr/bin/env bash
# One tiny managed-Ray PPO step; launch only after full-node GPU ownership is granted.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(realpath "$script_dir/../../../..")"
out="${1:?pass a fresh external output directory}"
shift
prepare_only=0
if [[ "${1:-}" == --prepare-only ]]; then prepare_only=1; shift; fi
[[ $# == 0 ]] || { echo 'Unexpected arguments' >&2; exit 2; }
source /mnt/local_storage/isoexec-build-clean/env.sh
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0
skyrl_source="${SKYRL_SOURCE:-/home/ray/default/SkyRL}"
export PYTHONPATH="$repo_root:$skyrl_source:$skyrl_source/skyrl-gym"
export CUDA_HOME=/mnt/local_storage/isoexec-moe-sm90/cuda13/nvidia/cu13
export CPATH=/opt/cudnn/include MAX_JOBS=4
export SKYRL_PYTHONPATH_EXPORT=1 SKYRL_LD_LIBRARY_PATH_EXPORT=1
export SKYRL_RAY_PG_TIMEOUT_IN_S=180 SKYRL_WAIT_UNTIL_INFERENCE_SERVER_HEALTHY_TIMEOUT_S=3600
export RAY_ADDRESS=auto RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
unset RAY_RUNTIME_ENV_HOOK
export ISOEXEC_REFUSAL_UPDATES=1
export ISOEXEC_TINY_SMOKE_OUT="$out"
"$PY" - <<'PY'
import os
from pathlib import Path
out = Path(os.environ['ISOEXEC_TINY_SMOKE_OUT']).resolve()
if not out.is_relative_to(Path('/mnt/local_store').resolve()):
    raise ValueError('Output must be under /mnt/local_store')
if any((out / p).exists() for p in ('run.log', 'launcher.log', 'gate.json')):
    raise ValueError('Choose a fresh output; previous run evidence will not be overwritten')
out.mkdir(parents=True, exist_ok=True)
PY
out="$(realpath "$out")"
if [[ "$(du -sm /home/ray/default | cut -f1)" -ge 10240 ]]; then
    echo 'Workspace has reached the 10 GiB limit' >&2; exit 1
fi
for family in MOE GDN NORMS CONV LOGPROBS ROPE; do
    export "ISOEXEC_${family}_SM90_BUILD_DIR=$out/build/${family,,}"
done
export TORCH_EXTENSIONS_DIR="$out/build/torch" TRITON_CACHE_DIR="$out/build/triton"
export TORCHINDUCTOR_CACHE_DIR="$out/build/inductor"
export ISOEXEC_MM_CUBLASLT_CACHE="$out/build/cublaslt"
export PIK_CACHE="$out/build/pik" CUDA_CACHE_PATH="$out/build/cuda"
export PYTHONPYCACHEPREFIX="$out/build/pycache" ISOEXEC_REFUSAL_ROOT="$out/refusals"
export TMPDIR
TMPDIR="$(mktemp -d /mnt/local_store/ie-tiny.XXXXXXXX)"
checkpoint="${ISOEXEC_TINY_CHECKPOINT:-/mnt/local_storage/isoexec-moe-sm90/tiny-moe}"
cmd=("$PY" "$repo_root/tools/validation/run_skyrl_ppo_tiny.py"
     --checkpoint "$checkpoint" --out "$out" --ray-address auto --synthetic-reward --cudagraph)
"$PY" - "$out" "${cmd[@]}" <<'PY'
import json, os, sys
from pathlib import Path
out = Path(sys.argv[1])
keys = [f'ISOEXEC_{f}_SM90_BUILD_DIR' for f in ('MOE','GDN','NORMS','CONV','LOGPROBS','ROPE')]
keys += ['CUDA_VISIBLE_DEVICES','PYTHONPATH','PYTHONPYCACHEPREFIX','TMPDIR','ISOEXEC_REFUSAL_UPDATES',
         'ISOEXEC_REFUSAL_ROOT','TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR','TORCHINDUCTOR_CACHE_DIR',
         'ISOEXEC_MM_CUBLASLT_CACHE','PIK_CACHE','CUDA_CACHE_PATH']
(out / 'launch-plan.json').write_text(json.dumps({'command':sys.argv[2:],
    'environment':{k:os.environ[k] for k in keys}, 'topology':'TP1/EP1, one colocated GPU',
    'gpu_ownership':'Full-node exclusive; managed Ray chooses physical GPU, assignments recorded while active'}, indent=2)+'\n')
PY
if [[ "$prepare_only" == 1 ]]; then
    echo "Prepared $out/launch-plan.json; no Ray or GPU work started"
    exit 0
fi
# Build the shared Triton driver helper once before parallel Ray worker imports.
CUDA_VISIBLE_DEVICES='' "$PY" - "$out" > "$out/triton-prewarm.log" 2>&1 <<'PY'
import hashlib, json, os, sys
from pathlib import Path
from triton.backends.nvidia.driver import CudaUtils
CudaUtils()
paths = {line.split(None, 5)[5] for line in Path('/proc/self/maps').read_text().splitlines()
         if len(line.split(None, 5)) == 6 and '/cuda_utils.' in line}
assert len(paths) == 1 and not next(iter(paths)).endswith(' (deleted)'), paths
path = Path(next(iter(paths)))
assert path.is_relative_to(Path(os.environ['TRITON_CACHE_DIR']).resolve())
stat = path.stat()
receipt = {'path':str(path), 'device':stat.st_dev, 'inode':stat.st_ino,
           'size':stat.st_size, 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
(Path(sys.argv[1]) / 'triton-prewarm.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps(receipt))
PY
nvidia-smi --query-gpu=index,uuid --format=csv,noheader > "$out/gpu-index-uuid.csv"
"${cmd[@]}" > "$out/launcher.log" 2>&1 &
driver_pid=$!
echo "$driver_pid" > "$out/smoke-driver.pid"
while kill -0 "$driver_pid" 2>/dev/null; do
    date -u +%FT%TZ >> "$out/gpu-assignments.log"
    nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name --format=csv,noheader >> "$out/gpu-assignments.log" || true
    sleep 5
done
set +e
wait "$driver_pid"
code=$?
set -e
echo "{\"exit_code\":$code}" > "$out/exit.json"
if [[ "$code" != 0 ]]; then
    echo "Tiny PPO failed ($code); see $out/launcher.log" >&2
    exit "$code"
fi
exec "$PY" "$script_dir/verify_tiny_refusal_smoke.py" --out "$out"
