#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source_root="${ISOEXEC_PROBE_SOURCE_ROOT:-$(cd -- "$script_dir/../../../.." && pwd)}"
probe_tool="${ISOEXEC_OPTIMIZER_PROBE_TOOL:-optimizer_pipeline_probe.py}"
case "$probe_tool" in
    optimizer_pipeline_probe.py|trainer_update_probe.py) ;;
    *) printf '%s\n' "Unsupported optimizer probe: $probe_tool" >&2; exit 2 ;;
esac
artifact_root="${ISOEXEC_INVESTIGATION_ROOT:-/mnt/local_store/refusal-work-20260919/step13-investigation}"
require_external_path() {
    case "$(realpath -m -- "$1")" in
        /mnt/local_storage/*) ;;
        *) printf '%s\n' "Generated state must remain below /mnt/local_store: $1" >&2; exit 2 ;;
    esac
}
require_external_path "$artifact_root"
source "${ISOEXEC_PROBE_ENV_FILE:-/mnt/local_store/isoexec-build-clean/env.sh}"
source_tag=$(printf '%s' "$source_root" | sha256sum | cut -c1-16)
build_root="${ISOEXEC_PROBE_BUILD_ROOT:-$artifact_root/build-$source_tag}"
cache_root="$artifact_root/cache-$source_tag"
skyrl_source="${SKYRL_SOURCE:-/home/ray/default/SkyRL}"
export PYTHONPATH="$source_root:$skyrl_source:$skyrl_source/skyrl-gym"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
# Short enough for native distributed components' Unix-domain socket names.
export TMPDIR="${ISOEXEC_PROBE_TMPDIR:-/mnt/local_store/ip-${source_tag:0:8}}"
export PYTHONPYCACHEPREFIX="$cache_root/pycache"
export XDG_CACHE_HOME="$cache_root/xdg"
export CUDA_CACHE_PATH="$cache_root/cuda"
export TORCHINDUCTOR_CACHE_DIR="$cache_root/inductor"
export TORCH_EXTENSIONS_DIR="$build_root/torch"
export TRITON_CACHE_DIR="$build_root/triton"
export PIK_CACHE="$build_root/pik"
for family in MOE GDN NORMS CONV LOGPROBS ROPE; do
    export "ISOEXEC_${family}_SM90_BUILD_DIR=$build_root/${family,,}"
done
export OMP_NUM_THREADS="${OPTIMIZER_PROBE_THREADS:-24}"
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
probe_out="${OPTIMIZER_PROBE_OUT:-$artifact_root/optimizer-$(date -u +%Y%m%dT%H%M%SZ)}"
config="${OPTIMIZER_PROBE_CONFIG:-/mnt/local_store/isoexec-sm90-prod/isoexec-refusal-dapo35-20260919T102838Z/config.json}"
for path in "$build_root" "$cache_root" "$TMPDIR" "$probe_out"; do
    require_external_path "$path"
done
for variable in UV_CACHE_DIR HF_HOME TORCH_HOME FLASHINFER_WORKSPACE_BASE SGLANG_CACHE_DIR; do
    if [[ -n "${!variable:-}" ]]; then
        require_external_path "${!variable}"
    fi
done
mkdir -p "$TMPDIR" "$PYTHONPYCACHEPREFIX" "$build_root" "$probe_out"
exec "$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
  "$script_dir/$probe_tool" --config "$config" \
  --out "$probe_out" --updates "${OPTIMIZER_PROBE_UPDATES:-128}" "$@"
