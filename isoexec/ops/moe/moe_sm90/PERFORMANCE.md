# H100 performance and qualification

For Qwen TP8 tuning, matched native comparisons, and actual eight-GPU graph measurements, see [TP8_PERFORMANCE.md](TP8_PERFORMANCE.md). The measurements below describe the earlier full-intermediate-width qualification.

Measured on NVIDIA H100 80GB HBM3, BF16, with the project environment (PyTorch 2.13.0+cu130, CUDA 13.0). Times are microseconds. Lower is better.

FC1 here includes SiLU and routing-probability multiplication. The native FC1 reference is cuBLAS plus one fused CUDA epilogue. Native FC2 writes FP32 directly but uses an unrestricted full-K sum. The CUDA FC2 column includes the required per-segment rounding and balanced tree.

| E | rows/expert | I | CUDA FC1 | native FC1 | CUDA FC2 tree | native FC2 | CUDA/native total |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 768 | 135.2 | 143.2 | 74.1 | 73.3 | 0.967 |
| 64 | 16 | 768 | 139.4 | 151.7 | 79.1 | 77.8 | 0.952 |
| 64 | 64 | 768 | 151.1 | 170.8 | 92.2 | 93.0 | 0.923 |
| 64 | 256 | 768 | 257.6 | 254.3 | 213.7 | 132.4 | 1.219 |
| 8 | 512 | 1536 | 117.7 | 110.5 | 81.3 | 48.7 | 1.249 |
| 256 | 1 | 512 | 349.6 | 377.8 | 176.9 | 188.1 | 0.931 |
| 256 | 16 | 512 | 362.0 | 397.1 | 192.5 | 207.0 | 0.918 |
| 256 | 128 | 512 | 458.6 | 532.2 | 345.6 | 301.7 | 0.964 |
| 64 | 128 | 1536 | 327.3 | 377.6 | 217.5 | 190.9 | 0.958 |

H=2048 and eight logical leaves in every row. E=256/I=512 and E=64/I=1536 are the locally available Qwen3.5 and GLM expert geometries. Populations are synthetic and uniform; these are kernel microbenchmarks, not measured model serving latencies.

**The full-K cuBLAS target is not met universally.** Combined FC1/FC2 time wins in seven of these nine cases. The two larger synthetic cases remain 22–25% slower overall; FC2 alone is about 1.6–1.7x the unrestricted FP32 GEMM there. Raw, unfused FC1 also trails cuBLAS on some large cases. No claim is made about outperforming all vLLM, SGLang or Megatron providers.

For semantically closer comparisons, the report also includes the existing IsoExec Triton tree kernel and cuBLAS with separately rounded, materialized leaves. Neither is claimed to be bitwise identical to this new WGMMA arithmetic identity. Full results: [CUDA 13](benchmark-cu13.json), [CUDA 12](benchmark-cu12.json).

## Method

Each timing is the median of five CUDA-event samples, each comprising 20 replays of a ten-call CUDA graph. Plans are prebuilt; weights are warm. The benchmark includes all expert weights, including weight sets larger than L2. It excludes routing and host launch overhead. The Triton reference uses fixed 64x64x32 tiles and GROUP_SIZE_M=8; this is not an exhaustive Triton autotuning comparison. The combined column sums the two independently timed kernels; it is not an end-to-end MoE timing.

Run `python -m isoexec.ops.moe.moe_sm90.benchmark --shape E,M,H,I,L --output /path/results.json`. Repeat `--shape` for additional cases. The native batched reference benefits from uniform expert populations. Compiler, Torch and GPU changes warrant remeasurement.

## Optimization evidence

Measured candidates included cp.async and TMA transfer pipelines, expert-major scheduling, two/four-way block-local K subtrees, whole-leaf accumulator pipelining, 16-token transposed decode tiles, 128/256-row cooperation, 64/128/256-column tiles, dedicated producer warps, exact K32 strips, register lifetime changes, L2 promotion combinations, and direct 128-row planning. Only the selected schedules remain in the implementation.

The following progression uses E=64, M=256, H=2048, I=768 and the CUDA 12 environment. These are separately measured rounds, not identical-run ablations. [Raw measurements](tuning-history.json) preserve both wins and regressions. Native fused epilogue baselines changed during development; use the final reports for native comparisons.

| Candidate | fused FC1 µs | FC2 tree µs |
|---|---:|---:|
| initial | 548.7 | 655.0 |
| tma | 321.4 | 381.6 |
| overlap | 315.7 | 409.1 |
| leaf-pipe | 317.4 | 350.8 |
| wide | 253.7 | 324.7 |
| row | 254.3 | 245.0 |
| striped | 252.6 | 218.9 |
| n256 | 268.1 | 233.6 |
| ws | 264.4 | 219.2 |
| pipeline | 255.5 | 250.2 |

TMA removed scalar copy/address work. Decode tiling reduced wasted token rows. Cooperating row warpgroups reuse each weight tile, and exact K32 strips avoid overfetch at 96-element leaf boundaries. Leaf rounding is packed into 32-bit registers; larger tree nodes use registers or shared memory according to register pressure. There is no runtime autotuner, global leaf workspace or floating-point atomic reduction.

Wider tiles and producer-warp variants lost occupancy or introduced spills. A four-buffer, two-accumulator K32 pipeline preserved bit patterns and avoided spills but was slower; it was discarded. The retained pipeline overlaps transfers and, on the whole-leaf path, the previous leaf fold with the next leaf MMA.

## Correctness and tooling

Both builds pass 47 tests. All 147 compiled kernels report zero stack and zero local-memory allocation. See [the test manifest](tests/README.md) and [qualification metadata](qualification.json). CUDA 12.8 and CUDA 13.0 builds were checked independently, with 90 matching cross-build output tensors. Compute Sanitizer memory and race checks cover the arithmetic suite. Native profiler hardware counters were unavailable (ERR_NVGPUCTRPERM), so no claim relies on counter measurements.

The final spill fix stores the oldest subtree in shared memory on the 192-wide middle-batch path. At E=64, M=32, H=2048, I=1536, FC2 improved from 159.7 to 153.4 µs on CUDA 12; unrestricted FP32 cuBLAS measured 155.1 µs.
