#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "${ISOEXEC_PERFORMANCE_ENV:?Set ISOEXEC_PERFORMANCE_ENV to the pinned runtime environment script}"
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPYCACHEPREFIX
exec "$PY" -B "$here/run_training_performance.py" "$@"
