# Shared GEMM tuning: investigation and optimization

The changes are in `isoexec/ops/collectives/pik/`, beneath the model definitions and backend adapters. There are no model names, fixed Qwen dimensions, or verl-specific branches in the runtime change. The shared row-parallel path is used by eager/FSDP/FSDP2/Megatron trainers and vLLM/SGLang engines, including dense and shared-expert projections. This does not expand the set of supported models, hardware, or topologies.

## Findings

The five-step Qwen3.5-9B comparison exposed first-use tuning costs and a later generation spike. The initial explanation that every new token count retunes was too broad: the bundled PIK implementation already grouped M > 384 into power-of-two buckets. Triton prints the original M even when its cache canonicalizes that key. Large exact-looking keys in logs therefore do not prove that grouping failed.

The remaining small-M policy did keep every M <= 384 distinct. Archived worker logs show M=66, 93, and 99 separately tuning the same `(N=4096, leaf_K=512, local_leaves=2)` geometry. The higher-level schedule picker already groups these lengths into bucket 128. A fresh provenance probe selected the bundled PIK; there was no evidence supporting the suspected external-package escape.

A second, concrete bug was in schedule benchmarking. The picker admitted candidates using the reduction plan's leaf precision, but the benchmark inferred leaf precision from the output tensor. With multiple BF16 leaves the output is FP32, so the benchmark timed the FP32-leaf arithmetic instead. This could compile and tune an extra kernel family and choose a schedule using timings for a different calculation. Final execution still used the requested plan; the bug did not itself establish a forward mismatch.

The schedule cache also keyed only on geometry. Device and precision plans needed separate admission/timing entries.

## Changes

1. Default `PIK_AUTOTUNE_M_BUCKET_FLOOR` is 1 instead of 384. All positive token counts can share a power-of-two tuning bucket. Explicit custom floors, including 0 to disable grouping, retain their behavior.
2. Schedule benchmarking receives the same `leaf_dtype` used for admission and final dispatch. It no longer infers that precision from the output dtype.
3. The in-process schedule cache separates device, input/weight/output dtypes, and leaf precision in addition to geometry.

A follow-up review aligned the declared default in `core/flags.py` and its explicit-default comparison test with the new floor of 1. The operator default was already 1; this corrects what the toolchain comparison reports when the environment variable is unset. The focused numerics-switch suite passed all 7 tests after this correction.

The actual M argument, strides, launch grid, exact fastlaunch specialization, and CUDA graph shapes remain unchanged. Legal `BLOCK_K | LEAF_K` constraints, narrow-leaf fallback, and numerical schedule admission remain active. Tuning still occurs on the first encounter with a new structural bucket; this patch does not claim to eliminate compilation or all cold-start cost. It does not change tuning measurement budgets or disk persistence.

## Validation

Artifacts are under `/mnt/local_store/isoexec-tuning-20260921`.

- Shared operator CPU suite: **132 passed**, including an actual Triton autotuner regression that preserves exact launch arguments while reducing tuning sweeps, and regressions for leaf-precision propagation and cache isolation.
- Runtime/integration CPU suite: **493 passed, 2 skipped** with the current IsoExec, SkyRL and verl trees explicitly selected. An initial run resolved the older installed SkyRL checkout and failed its optimizer-diagnostic-hook expectation; no runtime change was made for that environment-selection issue.
- The GPU harness uses the real fused-tree autotuner and full current configuration space. Compilation is primed before paired timing, so its first-use numbers measure tuning-cache misses rather than compilation-order advantages. Reference comparisons use bit patterns, including signed zero. Runtime M/strides are observed at the JIT entry, and CUDA graph outputs are compared against the reference.

Representative completed geometry results:

| Geometry | Old/new candidate benchmarks | Old/new cumulative first-use tuning seconds |
|---|---:|---:|
| Qwen-sized dense, leaf 1536, 2 local leaves, N=4096 | 154 / 66 | 17.98 / 7.67 |
| Shared expert, leaf 64, 8 local leaves, N=2048 | 126 / 54 | 14.46 / 6.28 |
| GLM-sized expert, leaf 192, 4 local leaves, N=2048 | 126 / 54 | 14.56 / 6.28 |
| Narrow leaf 16, 8 local leaves, N=256 | 14 / 6 | 1.62 / 0.69 |

Across those four admitted geometries and 16 token counts each, actual candidate benchmarks fell from **420 to 180** and cumulative first-use time after compilation priming fell from **48.61 to 20.92 seconds** (57% less). All output comparisons were bitwise equal to the cuBLAS leaf reference, and graph replay matched. These are operator tuning measurements, not an end-to-end training speedup. The full receipts record individual shapes, warm timing, and graph checks.

Warm-throughput checks alternated old/new policies using CUDA graphs, rather than allowing Python dispatch gaps to dominate small-kernel measurements. Selected configurations were identical in all four checked cells: dense M=224 took 18.437/18.257 microseconds, shared-expert M=255 took 11.212/11.197, GLM M=320 took 8.785/8.824, and narrow-leaf M=17 took 6.408/6.384. Differences were within 1%; these finite samples are not a universal performance bound. Summary and detailed receipts: `gpu/summary.json` under the artifact root.

The real `ti_gemm` picker was also exercised with BF16 and FP32 leaf plans and FP32 outputs. All benchmark dispatches used their requested leaf precision, both results matched the cuBLAS leaf reference bitwise, and two distinct schedule-cache entries were retained.

An intentionally unusual geometry—leaf 1376, one local leaf, odd N=257, and padded input stride—exposed a pre-existing difference between a forced Triton fused schedule and cuBLAS even with exact-M tuning. This was retained as a negative admission case, not counted as cross-provider equality. The actual one-leaf dispatcher selected cuBLAS and matched its reference exactly at M=1, 160, and 513. Forced-schedule old/new equality only tests tile-selection invariance for that case.

Integration checks used private build/cache directories under `integration/`:

- Two-rank collective lifetime test passed on both ranks: capture a graph, grow the collective pools with a larger eager operation, then replay the original graph with exact results. Four captured pools remained retained.
- Tiny attention and supported hybrid/MoE fixtures each passed clean trainer/vLLM sampled-logprob equality with `FULL_DECODE_ONLY` graphs. Each prepare phase exercised 11 actual graph replays and correctly refused/exported a planted single-token 0.125 logprob error. Each trace-enabled replay phase completed three clean replays and 33 actual graph replays.
- The supported hybrid fixture was `/mnt/local_store/isoexec-moe-sm90/tiny-moe`: hidden width 512, three GDN layers, one attention layer, and eight experts. An initial width-32 hybrid fixture was rejected because the cleaned SM90 norm implementation does not support that width; its failure log is preserved as `integration/hybrid-unsupported-fixture.log`. No support restriction was bypassed to obtain a pass.

These checks cover operator behavior and two eager-trainer/vLLM model integrations. They are not a new five-step training comparison or qualification of every backend.

## Native techniques and remaining work

See [the native optimization audit](2026-09-21-native-optimization-audit.md). Native startup preparation of bounded structural shapes is worth adapting to the shared operators. Fused/batched weight digests and fewer small host transfers are another concrete candidate, but their contribution must be measured before implementation.

Cross-run tuning reuse remains incomplete, but a follow-up native-system audit corrected the initial explanation of persistence. IsoExec's own `PIK_CACHE/autotune.json` saves at normal process exit, has competing whole-file writers, and lacks a hardware/toolchain/kernel-version fingerprint. However, the installed vLLM also enables **upstream Triton disk autotuning** through `TRITON_CACHE_AUTOTUNING=1`; the completed IsoExec arm contains 719 PIK tuning records saved through that separate, versioned mechanism. IsoExec therefore already had prompt disk persistence in this environment. The upstream disk lookup still uses exact M, while our in-memory dictionary canonicalizes M into buckets; these two reuse policies do not align. The comparison launcher also gives each run its own cache directories. The higher-level schedule cache remains in memory only. The next change should reuse upstream cache machinery, align structural keys, and explicitly support compatible cache reuse across launches. The current patch did not implement that lifecycle or validate fresh-process bucket reuse. See [the native cache lifecycle study](2026-09-21-native-cache-lifecycle.md).

Native chunked GDN forward, arbitrary GEMM reduction changes, attention split heuristics, and alternate log-softmax reductions cannot simply be substituted while claiming exact trainer/engine agreement. Backward has different requirements and already uses native FLA kernels in the GDN path.

The numerical contract discussed here is exact equality of checked sampled-token logprobs. It is not a direct measurement proving full-vocabulary KL is zero. The earlier five-step results predate this optimization and are not evidence of its end-to-end performance. Live qualification across every model/backend combination is not claimed by the shared implementation or the operator geometry matrix.
