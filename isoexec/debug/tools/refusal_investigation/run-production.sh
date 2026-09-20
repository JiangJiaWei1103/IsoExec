#!/usr/bin/env bash
set -euo pipefail
source /mnt/local_storage/isoexec-build-clean/env.sh
source /mnt/local_storage/secrets/wandb.env
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(realpath "$script_dir/../../../..")"
name="${1:?pass a fresh production run name}"
shift
case "$name" in
    *[!a-zA-Z0-9_-]*|'') echo 'Run name must contain only letters, digits, underscores or hyphens' >&2; exit 1 ;;
esac
out="/mnt/local_store/isoexec-sm90-prod/$name"
if [[ -f "$out/run.log" || -f "$out/exit.json" ]]; then
    echo 'Run already has logs; choose a fresh name' >&2
    exit 1
fi
export CUDA_HOME=/mnt/local_storage/isoexec-moe-sm90/cuda13/nvidia/cu13
export CPATH=/opt/cudnn/include MAX_JOBS=4
skyrl_source="${SKYRL_SOURCE:-/home/ray/default/SkyRL}"
export PYTHONPATH="$repo_root:$skyrl_source:$skyrl_source/skyrl-gym"
export PYTHONDONTWRITEBYTECODE=1
for family in MOE GDN NORMS CONV LOGPROBS ROPE; do
    export "ISOEXEC_${family}_SM90_BUILD_DIR=$out/build/${family,,}"
done
export TORCH_EXTENSIONS_DIR="$out/build/torch"
export TRITON_CACHE_DIR="$out/build/triton"
export TORCHINDUCTOR_CACHE_DIR="$out/build/inductor"
export PIK_CACHE="$out/build/pik"
export ISOEXEC_MM_CUBLASLT_CACHE="$out/build/cublaslt"
export CUDA_CACHE_PATH="$out/build/cuda"
# Symmetric-memory rendezvous uses Unix sockets below TMPDIR.
export TMPDIR
TMPDIR="$(mktemp -d /mnt/local_store/ie-prod.XXXXXXXX)"
unset RAY_RUNTIME_ENV_HOOK
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export SKYRL_PYTHONPATH_EXPORT=1 SKYRL_LD_LIBRARY_PATH_EXPORT=1
export SKYRL_WAIT_UNTIL_INFERENCE_SERVER_HEALTHY_TIMEOUT_S=3600
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ISOEXEC_REFUSAL_ROOT=/mnt/local_store/isoexec-refusals
export ISOEXEC_REFUSAL_UPDATES=1
# Triton's helper cache uses atomic replacement without a compile lock. Populate
# it once before parallel workers can map different inodes at the same pathname.
CUDA_VISIBLE_DEVICES='' "$PY" - "$out" <<'PY'
import os
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
cache = Path(os.environ["TRITON_CACHE_DIR"]).resolve()
if not root.is_relative_to(Path("/mnt/local_store/isoexec-sm90-prod").resolve()) or cache != root / "build/triton":
    raise RuntimeError("Triton helper cache must be inside the private run output")
from triton.backends.nvidia.driver import CudaUtils

CudaUtils()
print(f"Prewarmed Triton cuda_utils in {cache}", flush=True)
PY
exec "$PY" "$repo_root/tools/validation/run_dapo_production.py" \
    --baselines "$script_dir/baseline-4jb7eaem.json" \
    --baseline-id 4jb7eaem \
    --skyrl "$skyrl_source" \
    --checkpoint /mnt/local_storage/isoexec-bringup/models/Qwen3.5-35B-A3B-Base \
    --data-dir /mnt/local_storage/skyrl-mtp/production/data \
    --out "$out" --steps 50 "$@"
