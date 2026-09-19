#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export ISOEXEC_OPTIMIZER_PROBE_TOOL=trainer_update_probe.py
export OPTIMIZER_PROBE_UPDATES="${OPTIMIZER_PROBE_UPDATES:-2}"
exec bash "$script_dir/run_optimizer_probe.sh" "$@"
