# Registration evidence, 2026-09-28

[Results](results.txt) retain final summary lines and original log locations.
[Source hashes](source_sha256.json) identify the kernel package and registration
files at closeout. They are a historical source snapshot, not a build attestation
or qualification of later refactors; preserve these hashes when source changes.
See [qualification scope](../../QUALIFICATION.md) for coverage and limits, and
[benchmark results](../../benchmarks/20260928/README.md) for timing evidence.

The run used H100, CUDA 12.8, the pinned Python environment below and the local
FLA checkout. From the repository root, use an available GPU and keep generated
state outside the workspace:

```bash
export PYTHONPATH=.
export OMP_NUM_THREADS=4
export ISOEXEC_FLA_SOURCE=/home/ray/default/flash-linear-attention
export ISOEXEC_GDN_CPR_SM90_BUILD_DIR=/mnt/local_store/isoexec-gdn-cpr-sm90/resume-20260927/build-prepared
export TORCH_EXTENSIONS_DIR=/mnt/local_store/cache/torch_extensions
export TRITON_CACHE_DIR=/mnt/local_store/cache/triton
export TMPDIR=/mnt/local_store/tmp
export MAX_JOBS=4
PY=/mnt/local_store/venvs/vllm-pinned/bin/python

CUDA_VISIBLE_DEVICES=0 "$PY" -m pytest -q isoexec/ops/gdn/gdn_cpr_sm90/tests
CUDA_VISIBLE_DEVICES=2 "$PY" -m pytest -q isoexec/runtimes/tests/test_gdn_cpr_runtime_gpu.py
CUDA_VISIBLE_DEVICES=1 "$PY" isoexec/checks/tests/resolver_biteq_gpu.py

CUDA_VISIBLE_DEVICES=0 "$PY" -m pytest -q --tb=short \
  isoexec/ops/tests/test_*_cpu.py isoexec/core/tests/test_*_cpu.py \
  isoexec/checks/tests/test_*_cpu.py isoexec/nn/tests/test_*_cpu.py \
  isoexec/runtimes/tests/test_*_cpu.py isoexec/schema/tests/test_*_cpu.py

CUDA_VISIBLE_DEVICES='' "$PY" -m pytest -q \
  isoexec/runtimes/vllm/tests isoexec/runtimes/sglang/tests \
  isoexec/runtimes/megatron/tests \
  --ignore=isoexec/runtimes/sglang/tests/test_kv_pool_wraparound_gpu.py
```

The CPU qualification used a guarded Python runner passing the same immediate
`test_*_cpu.py` files to `pytest.main`; its path is
`/mnt/local_store/isoexec-gdn-cpr-sm90/run_cpu_qualification.py`.
Sanitizer reproduction commands and tool versions are in the
[audit](../../diagnostics/README.md). The 191 focused tests are a subset of the
432 kernel-package tests; counts should not be summed as distinct coverage.
