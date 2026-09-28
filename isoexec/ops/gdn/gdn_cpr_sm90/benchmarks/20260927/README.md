# Quiet H100 measurements, final dispatch

These files preserve the 2026-09-27 snapshot described in [PERFORMANCE.md](../../PERFORMANCE.md).
They do not claim that the requested vendor-performance target or sanitizer qualification is complete.
The strict target still fails 42/48 many-sequence rows and 46/60 rows including regular shapes.

- Model JSON files contain every measured arm and row. `_graph` and `_eager` times are **milliseconds**;
  ratios are dimensionless. `cpr_train` includes all backward saves; `cpr` at trainer head counts is
  output-only prefill. `selected_mode` records actual host dispatch.
- Metadata records software, device information, and source hashes for the measured snapshot.
- `baseline_` files preserve the original two-pass implementation measured with the corrected harness.
- `comparison.csv` uses **microseconds**, including saved trainer forward, and retains all 60 rows.
- `summary.json` records the exact acceptance failures and bitwise-comparison counts.
- `interim-final-v2/` preserves the earlier candidate snapshot; it is not mixed into the current tables.

The complete family test suite, including backward tests, passed **430 tests in 40.33 s**, with 14
`torch.jit.script_method` deprecation warnings. The [test log](tests.txt) preserves the result. This
test result does not resolve the separately reported two-pass racecheck warnings.

The exact test command, run from the repository root, was:

```bash
env CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. \
  ISOEXEC_FLA_SOURCE=/home/ray/default/flash-linear-attention \
  ISOEXEC_GDN_CPR_SM90_BUILD_DIR=/mnt/local_store/isoexec-gdn-cpr-sm90/resume-20260927/build-prepared \
  /mnt/local_store/venvs/vllm-pinned/bin/python \
  -m pytest isoexec/ops/gdn/gdn_cpr_sm90/tests -q \
  > /mnt/local_store/isoexec-gdn-cpr-sm90/resume-20260927/final-dispatch-tests.log 2>&1
```

Local full artifacts and reproduction commands are documented in `PERFORMANCE.md`. Keep these recorded
measurements distinct from later kernel changes; a new measurement should carry its own provenance.
