# Quiet H100 measurements, separate sweep/output launches

This snapshot measures the retained kernel after the two-pass sweep and output were split into
separate launches. The former combined kernel was removed to avoid its unresolved asynchronous
write/write warning pattern. See the [current diagnostic audit](../../diagnostics/README.md) for
the precise sanitizer coverage; timing results are not sanitizer qualification.

The requested faster-of-FLA-and-FlashInfer target remains unmet. The exact failure counts are in
[summary.json](summary.json); [PERFORMANCE.md](../../PERFORMANCE.md) gives the full 48-row many-sequence
grid and the regular-shape costs. September 27 results remain in the neighboring `20260927` directory.

- Raw model JSON contains all arms and correctness checks. `_graph` and `_eager` values are
  **milliseconds**. `cpr_train` includes all backward saves; `cpr` at trainer geometry is output-only.
- `selected_mode` records actual automatic dispatch. Paired forced two-pass, fused and prepared arms
  are retained, as are FlashInfer output-only and both FLA output-only/autograd-forward arms.
- [comparison.csv](comparison.csv) and [comparison.md](comparison.md) use **microseconds**. Prior is
  the September 27 final dispatch, not the earlier original kernel or contended measurements.
- Metadata records the software, GPU, starting clocks, source hashes and command for each model.
  Both models ran sequentially on otherwise idle GPU 3, with 5 warmups and 20 timed graph replays.

From the repository root, run each model separately:

```bash
env CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. \
  ISOEXEC_FLA_SOURCE=/home/ray/default/flash-linear-attention \
  ISOEXEC_GDN_CPR_SM90_BUILD_DIR=/mnt/local_store/isoexec-gdn-cpr-sm90/qualification-20260928/bench/build \
  TORCH_EXTENSIONS_DIR=/mnt/local_store/cache/torch_extensions \
  TRITON_CACHE_DIR=/mnt/local_store/cache/triton TMPDIR=/mnt/local_store/tmp MAX_JOBS=4 \
  /mnt/local_store/venvs/vllm-pinned/bin/python \
  -m isoexec.ops.gdn.gdn_cpr_sm90.bench --model qwen3_5_35b_a3b \
  --sections many,prefill,train_fwd --require-vendor-parity \
  --out /mnt/local_store/isoexec-gdn-cpr-sm90/qualification-20260928/bench
# Repeat with --model qwen3_6_27b.
```

The strict acceptance flag intentionally returns exit status 1 for these measurements after writing
all results. It does not round ratios, suppress slow rows, or substitute a favorable forced mode.
Local logs, builds and report-generation scripts are retained under the command's output directory.
