# Deterministic normalization weight gradients

Production `xzs2m2p4` stopped before its first optimizer update because all 81 complete replicated normalization gradients disagreed across tensor-parallel peers. The first rollout/trainer logprob gate passed. The new before-finalize check captured the differences before native gradient finalization or Adam could alter them. All eight GPUs were released automatically after exit 1.

## Defect

The SM90 RMS and gated-normalization backward kernels accumulated each CUDA block's weight-gradient partial into one FP32 row using `atomicAdd(float4*)`. Concurrent block completion determines the addition order, and floating-point addition is order-dependent. These are atomic memory operations, but their numerical reduction is not deterministic. The old source explicitly described backward as outside its determinism contract.

The affected ordinary RMS gradients are complete TP replicas:40 pre-attention norms,40 pre-MLP norms and the final norm. Their declarations are correct. Adding TP summation would incorrectly multiply complete gradients; excluding them from checks would conceal the defect. Per-head norms with genuinely partial gradients already have a separate declaration and reduction path.

The weight-gradient accumulator does not feed normalization's input-gradient calculation. Thus norm weight gradients can differ while input gradients and the same window's router-gradient fingerprints agree. The atomic implementation predates the replay diagnostics: its last pre-fix change is the preserved original SM90 implementation commit `c117efe`.

## Captured production evidence

All 648 saved tensors (81 per rank) contain finite FP32 gradients of shape[2048] for BF16 weights. Direct byte comparison of486 TP-peer/reference pairs finds13,484 differing elements out of995,328 (1.3547%), with10–59 changed elements per pair. Maximum absolute difference is2.384185791015625e-7; maximum relative L2 difference is0.0681%. Every dump independently reproduces its recorded capture fingerprint. Actual tensor comparisons, rather than fingerprint equality, establish the reported differences.

The detailed [tensor analysis](norm-gradient-failure-analysis.md) and external `/mnt/local_store/refusal-work-20260919/norm-gradient-failure/` artifacts retain the measurements, raw-byte hashes and all 81 per-norm results. This is a reproduced normalization-gradient defect; it does not yet establish the cause of the earlier step13 FP32 router-weight divergence.

## Correction and validation

Each block now writes its weight-gradient partial to a disjoint `[band,N]` row. A second kernel sums bands in ascending order using explicit round-to-nearest FP32 addition. The existing row plan, forward equations and input/gate-gradient equations remain unchanged. No reference rank is broadcast into model state, no gradient averaging is added, and no comparison is relaxed. Scratch is bounded by the selected band count (at most8MiB for1024 bands and width2048).

A two-GPU direct reproducer uses identical RMS/gated operands at 20,480 tokens, BF16 and FP32 weights, and 40 repeats. The old RMS BF16 result differed across ranks on14/40 comparisons; gated BF16 differed on4/40. Both FP32-weight cases differed on every cross-rank repeat. Exact operands and first differing outputs are retained.

The initial fixed implementation passed 320 evaluations with zero repeat/rank differences or nonfinite values. Forward outputs and input/gate gradients match the old implementation's raw-byte hashes. Warm backward CUDA-event medians were approximately0.186–0.192ms for RMS and0.196–0.206ms for gated, versus0.158–0.171ms and0.148–0.165ms before correction. These bounded operator timings are not production throughput measurements.

The final source passed **69 GPU tests and8 CPU tests (77 total,3.10s)**. Both new exact-repeat regressions fail against the preserved old library. The320-evaluation comparison used the initial fixed source; the final cleanup only avoids an unused gated no-weight scratch allocation and corrects comments, leaving weighted arithmetic unchanged. The final private library SHA256 is `ec5a3607e9df1a81f1baf7b2d19c1a748cec723d7b96313c49a86deb158c683c`. Tests include exact CUDA-graph replay and float64-reference gradient checks. Full-model validation now captures all complete replicated parameter gradients, including these81 norms, and valid owned slices after finalization. Expanded router dW shape testing also closes the independently discovered [packed-token coverage gap](packed-router-shape-coverage-audit.md).

The no-weight regression exercises raw gated forward/backward. An existing public autograd issue with an undefined optional weight fails before backward; production supplies weights and does not use that path. This separate API issue was recorded without expanding the numerical fix.

All kernel reproduction, source/library identities and logs are under `/mnt/local_store/refusal-work-20260919/norm-dw-fix/`, including `verified-summary.json`, `baseline-regression.log` and `final-tests-v2.log`.

The expanded full-model test passed with 20,480 and 21,504 packed tokens on all eight GPUs: 1,523 captures per rank per microbatch, all complete gradients and valid finalized owned intervals equal, and one successful CPU Adam update with finite gradient norm 7.01155567. All 40 post-update router weights matched within TP groups. The process exited 0 and released every GPU. See [the full-model report](full-model-backward-report.md) for scope and limits.

The [causal-chain audit](norm-router-causal-chain.md) explains why this defect could seed later router drift, but would require an unobserved model-visible norm-weight difference between historical syncs. A clean corrected run cannot establish that missing history. The required 50 successful production steps remain outstanding.
