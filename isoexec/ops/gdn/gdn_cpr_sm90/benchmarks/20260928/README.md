# Quiet H100 measurements, separate sweep/output launches

This snapshot measures the retained kernel after the two-pass sweep and output were split into
separate launches. The former combined kernel was removed to avoid its unresolved asynchronous
write/write warning pattern. See the [current diagnostic audit](../../diagnostics/README.md) for
the precise sanitizer coverage; timing results are not sanitizer qualification.

The requested faster-of-FLA-and-FlashInfer target remains unmet. The exact failure counts are in
[summary.json](summary.json); [PERFORMANCE.md](../../PERFORMANCE.md) summarizes the result and regular-shape costs.
Complete raw data and September 27 snapshots are [archived in Git](../README.md).

- Archived raw model JSON contains all arms and correctness checks. `_graph` and `_eager` values are
  **milliseconds**. `cpr_train` includes all backward saves; `cpr` at trainer geometry is output-only.
- `selected_mode` records actual automatic dispatch. Paired forced two-pass, fused and prepared arms
  are retained, as are FlashInfer output-only and both FLA output-only/autograd-forward arms.
- [comparison.csv](comparison.csv) retains all 60 rows in **microseconds**. Prior is
  the September 27 final dispatch, not the earlier original kernel or contended measurements.
- Metadata records the software, GPU, starting clocks, source hashes and command for each model.
  Both models ran sequentially on otherwise idle GPU 3, with 5 warmups and 20 timed graph replays.

To measure the current checkout, run each model separately from its repository root.
Its supported comparison lanes may differ from this archived run. To reproduce
the historical lane set, use source revision
`339231671de6279b59496129f50e0eacb6ce72d0` and the recorded environment; the
metadata hashes identify the benchmark and kernel sources used in this snapshot:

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
The metadata and summary describe the measured snapshot, including the `current_*_matches`
checks performed at measurement time; those checks do not describe later checkouts.
Provision `/mnt/local_store` before rerunning; do not redirect generated state into the workspace.
