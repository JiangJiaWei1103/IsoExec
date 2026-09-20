#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
probe_source=$(cd -- "$here/../../../.." && pwd)
probe_args=()
while (($#)); do
    case "$1" in
        --source) probe_source="${2:?--source requires a repository path}"; shift 2 ;;
        *) probe_args+=("$1"); shift ;;
    esac
done
source /mnt/local_store/isoexec-build-clean/env.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPYCACHEPREFIX
export PYTHONPATH="$probe_source"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_HOME=/mnt/local_store/isoexec-moe-sm90/cuda13/nvidia/cu13
export CPATH=/opt/cudnn/include MAX_JOBS=4
export ISOEXEC_MM_FWD_ONLY=1 ISOEXEC_MM_FWD_ONLY_BMM=1
probe_cache="${ROUTER_DW_CACHE:?set source-private external cache}"
export TMPDIR="${ROUTER_DW_TMP:-/mnt/local_store/rdw-$BASHPID}"
"$PY" - "$probe_cache" "$TMPDIR" <<'PY'
from pathlib import Path
import sys
root = Path('/mnt/local_store').resolve()
for value in sys.argv[1:]:
    if not Path(value).resolve().is_relative_to(root):
        raise SystemExit(f'Generated state must remain below /mnt/local_store: {value}')
PY
for family in MOE GDN NORMS CONV LOGPROBS ROPE; do
    export "ISOEXEC_${family}_SM90_BUILD_DIR=$probe_cache/${family,,}"
done
export ISOEXEC_MM_CUBLASLT_CACHE="$probe_cache/cublaslt"
export TRITON_CACHE_DIR="$probe_cache/triton" TORCH_EXTENSIONS_DIR="$probe_cache/torch"
export CUDA_CACHE_PATH="$probe_cache/cuda" PIK_CACHE="$probe_cache/pik"
mkdir -p "$TMPDIR"
exec "$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
    "$here/router_dw_probe.py" "${probe_args[@]}"
