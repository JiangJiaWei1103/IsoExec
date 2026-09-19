# Production norm-gradient refusal: actual saved tensor analysis

Run `xzs2m2p4` refused at `before-finalize`, update 1. This CPU-only analysis loads the actual saved tensors from all eight ranks under `/mnt/local_store/isoexec-refusals/isoexec-workspace-fixed-dapo35-20260919T1956Z/.trainer/rank*-pid*/update1/`. It does not execute model code, use GPUs, or alter source/cache state.

**Finding:** these are real, small gradient differences, not merely fingerprint discrepancies. They are compatible with rounding or accumulation-order differences. The tensor scale and direction do not resemble fundamentally different TP partial gradients or a missing common factor-of-four reduction. The saved values alone cannot identify the operation responsible, prove the gradients are complete, or exclude a small missing contribution.

## Coverage and magnitude

There are 648 dumps: 81 tensors per rank, comprising final norm and the pre-attention/pre-MLP norms in all 40 layers. Every dump contains 2,048 FP32 gradient values; the associated model parameter dtype in the receipt is BF16. Each tensor is marked `partial_before_finalize=false`, `status=complete-gradient`. Comparisons use reference rank 0 for ranks 1/2/3 and reference rank 4 for ranks 5/6/7. The two DP groups are not compared against each other.

| Observation | Result |
|---|---:|
| Tensor/reference pairs | 486 |
| Pairs with actual unequal FP32 bits | 486 |
| Differing elements / compared elements | 13,484 / 995,328 (1.3547%) |
| Differing elements per 2,048-value pair | 10–59 |
| Nonfinite values | 0 |
| Maximum absolute difference | 2.384185791015625e-7 |
| Median relative L2 difference | 1.9136567113e-5 (0.00191%) |
| 95th percentile relative L2 difference | 6.2672822352e-5 (0.00627%) |
| Maximum relative L2 difference | 6.8057005631e-4 (0.0681%) |
| Rank/reference L2 norm ratio, min–max | 0.9999932715–1.0000283190 |
| Minimum cosine similarity | 0.9999997685 |
| Changed-element FP32 ULP distance, median / p95 | 128 / 16,384 |
| Sign-flipping pair-elements | 4, at only two distinct tensor coordinates |

Relative L2 means `norm(rank-reference)/norm(reference)`, computed in FP64 from the exact saved FP32 values. All 81 tensors have per-group/per-rank metrics in `statistics.json`; `per-norm.tsv` gives the min/max across the six comparisons for every tensor. The compact `summary.json` includes the aggregate numbers, all 81 per-tensor ranges, and representative coordinates. Detailed metrics include dtype, changed counts, norms, cosine, least-squares scale, ratio quantiles, sign flips and ULP quantiles. Ratio statistics exclude reference coordinates at or below `1e-6*maxabs(reference)` to limit tiny-denominator amplification; no such filter is used for byte counts, absolute differences or L2 norms.

The maximum absolute difference is rank 7 versus rank 4, `lm.layers.31.pre_attn_norm.weight`, coordinate 1197:

```text
reference: -5.727983079850674e-06
rank 7:    -5.966401658952236e-06
difference: 2.384185791015625e-07
ULP distance: 524,288
```

This pair also has the largest relative tensor L2 difference. Its reference gradient L2 norm is approximately `3.51244e-4`.

Large FP32 ULP counts do not imply a large tensor-scale error here. For example, layer 7 pre-MLP norm coordinate 1737 crosses from `-1.2164491636212915e-10` on rank 4 to `+1.1118572729174048e-10` on ranks 5/6/7: absolute difference `2.3283064365386963e-10`, but monotonic FP32 ULP distance 1,576,681,472 because the path crosses zero. The remaining sign flip is layer 15 pre-MLP norm coordinate 218 on rank 7, with absolute difference `1.4551915228366852e-11`. ULP encoding collapses signed zeros and orders finite FP32 values monotonically; these counts must be interpreted with the absolute values and norms.

## Dump evidence

All **648** `dump_matches_capture` flags are true. Every receipt's captured/dumped descriptor pair agrees, every embedded payload proof agrees with its receipt, and an independent CPU implementation recomputes each saved tensor's custom fingerprints to the recorded capture descriptor successfully. SHA-256 of the actual saved raw bytes is also recorded per dump in `statistics.json`.

The equality analysis above compares actual saved FP32 bit patterns and arithmetic values, not the custom fingerprint. Matching recomputed capture fingerprints supports the receipt flags but does not logically prove the historical live tensor was byte-identical to the saved copy; the previously documented fingerprint collision limitation remains.

All 40 router-gradient fingerprint descriptors agree within each TP group in these receipts. Router gradient tensors were not dumped, so this analysis does not upgrade that observation to a direct router-byte equality claim.

## Artifacts and interpretation

- `summary.json`: compact summary, all 81 tensor metric ranges, representative coordinates.
- `statistics.json`: 486 detailed pair records, 648 dump-proof checks/raw-byte hashes, complete summary and examples.
- `per-norm.tsv`: 81-row comparison table.
- `analyze.py` and `analysis.log`: CPU-only reproducible calculation and output; launched with the source environment's Python, `CUDA_VISIBLE_DEVICES=''`, and `PYTHONDONTWRITEBYTECODE=1`.

All files are under `/mnt/local_store/refusal-work-20260919/norm-gradient-failure/`. No numerical cause or fix is established by this artifact analysis. The pattern is a small, sparse disagreement in otherwise nearly identical saved norm gradients, rather than grossly unequal partial-gradient vectors; exact-zero diagnostics correctly expose it.
