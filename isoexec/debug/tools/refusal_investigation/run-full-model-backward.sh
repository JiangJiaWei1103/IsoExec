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
export CUDA_HOME=/mnt/local_store/isoexec-moe-sm90/cuda13/nvidia/cu13
export CPATH=/opt/cudnn/include MAX_JOBS=4
skyrl_source="${SKYRL_SOURCE:-/home/ray/default/SkyRL}"
export PYTHONPATH="$probe_source:$skyrl_source:$skyrl_source/skyrl-gym"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPYCACHEPREFIX
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
probe_cache="${FULL_PROBE_CACHE:?set snapshot-private external cache}"
export TMPDIR="${FULL_PROBE_TMP:-/mnt/local_store/fbt-$BASHPID}"
for family in MOE GDN NORMS CONV LOGPROBS ROPE; do
    export "ISOEXEC_${family}_SM90_BUILD_DIR=$probe_cache/${family,,}"
done
export ISOEXEC_MM_CUBLASLT_CACHE="$probe_cache/cublaslt"
export TORCH_EXTENSIONS_DIR="$probe_cache/torch"
export TRITON_CACHE_DIR="$probe_cache/triton"
export PIK_CACHE="$probe_cache/pik"
export CUDA_CACHE_PATH="$probe_cache/cuda"
"$PY" - "$probe_cache" "$TMPDIR" "${FULL_PROBE_OUT:?set unique external output directory}" <<'PY'
from pathlib import Path
import sys
root = Path('/mnt/local_store').resolve()
for value in sys.argv[1:]:
    if not Path(value).resolve().is_relative_to(root):
        raise SystemExit(f'Generated state must remain below /mnt/local_store: {value}')
PY
mkdir -p "$TMPDIR"
exec "$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
    "$here/full_model_backward_probe.py" --out "$FULL_PROBE_OUT" "${probe_args[@]}"
