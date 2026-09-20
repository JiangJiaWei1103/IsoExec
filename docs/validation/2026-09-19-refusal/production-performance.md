# Final matched PPO comparison

The final code with optimized trainer diagnostics measured **212.90 seconds/update**, versus **212.09 seconds** for the recorded avoueh70 code: **+0.38% observed** across two measured updates each. This bounded warmed test did not reproduce the earlier large first-step policy slowdown. It does not attribute that historical slowdown to diagnostics or establish narrow statistical equivalence from two samples.

| Actual native PPO run | Update 2 | Update 3 | Mean/median | Mean critical-rank forward/backward | Mean critical-rank optimizer |
|---|---:|---:|---:|---:|---:|
| Historical recorded source | 210.715 s | 213.460 s | 212.087 s | 189.748 s | 22.339 s |
| Final current source, diagnostics enabled | 213.084 s | 212.723 s | 212.903 s | 191.804 s | 21.099 s |

Phase columns use the same rank that determines each update's total; they do not sum maxima from different ranks. The observed current change is +2.056 seconds forward/backward and −1.239 seconds optimizer. These are timing observations, not pure diagnostic cost estimates.

## Verified workload and correctness scope

- Actual SkyRL Megatron policy-worker constructor, process groups, model/wrapper, `forward_backward(dual_clip)`, entropy and per-token/metric transfers, native packing, deferred gradient finalization, precision-aware CPU AdamW, scheduler and completion drain.
- Same 35B initial checkpoint, TP4/DP2/EP8/ETP1, 24 CPU threads/rank, config, seed, 512 recorded trajectories, exact shared reference-score files and v2 harness/library environment. Advantages and filtering controls are explicitly synthetic; historical PPO state was not recorded.
- Native packing executed 107 microbatches per replica. Printed token totals were 1,876,692 and1,622,809; DP1 contains 23 padding microbatches. Both variants had the same work counts.
- Historical source matched 721 IsoExec files in the avoueh70 receipt at recorded head `30750013a534b1dd22dc12760cf9aaa6d4bd7f9e`, plus 683 historical SkyRL files. The historical dirty source receipt, rather than bare Git HEAD, defines the baseline. Final source was clean frozen `b6606794294b343ba9cdb0a14ffc9461bb3477f2` (763 IsoExec/683 SkyRL files). Loaded Python module origins and hashes passed the probe guards.
- All eight ranks completed three updates. Every update asserted exact +1 advancement for all 4,182 owned HDO CPU-Adam counters/rank and finite metrics/gradient norm. The current run's 48 retained receipts (updates 2/3 × 3 phases × 8 ranks) all passed replicated trainer-state checks. Clean rotation intentionally removed update 1 receipts; successful execution confirms its checks passed, but its full records are not retained.
- Both drivers exited0. All GPU processes and recorded compiler-worker descendants exited. Release evidence is in each run's `release.json`.

## Timing limits and supporting evidence

Each run had one complete training warmup and two measured updates. Effective native classic/Lt workspaces were 32 MiB/1 MiB historically and 128 KiB/1 KiB currently. The historical baseline additionally performed untimed reference scoring; current loaded those exact scores. Warmup costs—234.89 seconds historical,307.51 current—therefore have different cache/allocator histories and must not be treated as a steady performance comparison. Native scoring and PPO invoke additional Inductor/JIT paths absent from the narrow NLL test. Cold compilation is a candidate contribution to first-step timing, not an established explanation of the prior +110 seconds.

No `.so`, `.cubin` or `.ptx` file changed in either private cache during the measured interval. This rules out observed binary generation there, not all library-internal tuning. Cache copies used independent inodes and verified hashes.

Thirty-eight ten-second telemetry polls/run gave 304 GPU samples/run. Mean SM clocks were 1,978.27 MHz historical and 1,978.42 MHz current (range 1,875–1,980 both); 18 samples/run were below 1,980. Maximum temperatures were 67/66°C. Brief clock-reason/power excursions occurred in both runs; the records do not show a sustained large clock difference. CPU one-minute load ranges were 36.64–87.63 historical and 23.65–86.47 current; these are coarse machine-load observations, not identical scheduling proof.

Numerical trajectories differ: first warmup gradient norm was 0.08545958 historical versus 0.08534607 current; update 3 was 0.08715804 versus 0.08478376. The fixture proves common tokens/reference/config, not cross-run gradient or parameter equality. Correctness changes, native reduction/provider behavior and changed router assignments can affect subsequent work. No extra numerical investigation or performance repeats were launched.

Machine-readable evidence: `ppo-comparison-final.json`, both `verified-summary.json` files, per-rank setup/summary/update files, shared source manifests, `telemetry/*.jsonl`, and the current retained trainer receipts. The earlier narrow NLL findings are in `NLL-RESULTS-r2.md`; their on/off difference is likewise an observed ratio, not a pure cost attribution. Original failed PPO r1 (wrong inherited cuDNN library path) remains preserved and contributes no timings; v2 preflight verified cuDNN 92301 with CUDA uninitialized before every launch.

Full external evidence directory: `/mnt/local_store/refusal-work-20260919/performance-ab/`.

The diagnostic CPU fingerprint optimization and exact CPU/CUDA receipt parity are documented in `cpu-fingerprint-performance.md`. Permanent norm-gradient correctness changes remain enabled; this comparison does not prove they caused the historical rare router mismatch.
