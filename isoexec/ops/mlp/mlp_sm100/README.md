> Current PR scope and support limits: [SM100 counterparts](../../../../docs/sm100-counterparts.md). Measurements and removed tuning controls below are development history, not fresh validation of this PR.

# mlp_sm100 — SM100 fused SiLU·mul

The registered `mlp.act` implementation is `sm100_fused_v1` on SM100. The public `silu_mul_fused(g,u)` computes the eager Megatron schedule `silu(g) * (u + 0.0)` in one CUDA launch, retaining its two BF16 rounding points and signed-zero behavior. It receives separate gate/up tensors as the native MLP does. `csrc/host.cpp` and `csrc/silu_mul.cu` build lazily through `_extension.py`; `csrc/plan.h` is included in the build digest. Import alone does not compile. The flat plan chooses threads, vectors per thread, blocks, and store mode; scalar fallback handles misaligned or non-vector widths. Family `spec.py` and `resolve.py` select this implementation on SM100.

## Development record

Round-4 fused SiLU·mul uses packed BF16 pair evaluation and keeps the scalar fallback. GPU relations reported 375 eager-bit comparisons and 4935 shape/plan comparisons with zero mismatches; the negative control differed in 364/375. A clean 20-sample four-provider rotation reported 63/63 cells at or below vLLM (ratio 0.445–0.995), whereas the prior build exceeded vLLM in seven cells. Profiling revised the bottleneck diagnosis: the 16384×3072 prior kernel and vLLM were issue-bound (56.2 vs 55.9 µs); packed evaluation cut warp instructions by 7.9% and yielded 53.5 vs 55.6 µs. Rejected plans included VPT 2/4/8 (3–27% slower) and persistent grids (1.2–6× slower). The historical note that dispatch was unwired is stale: inspect current `mlp/resolve.py` and `mlp/spec.py` for the live binding. The historical `set_tune` benchmark override has now been removed from runtime source.

### Source cleanup status

Development-only tuning, profile, probe and environment overrides were removed from retained source while preserving the recorded default launch rules. The GPU correctness and timing results above belong to the earlier source digest. This cleanup has CPU syntax/build-source checks only; it is not a new GPU validation or a fresh performance measurement.
