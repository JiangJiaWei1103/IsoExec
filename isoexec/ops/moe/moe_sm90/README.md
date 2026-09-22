# Hopper MoE CUDA kernels

A CUDA C++ and inline PTX implementation for SM90. The standalone forward API
needs no Triton, CUTLASS, vLLM, or SGLang dependency. Unified IsoExec selects the
`cuda_wgmma_v1` expert binding on SM90 for both training and rollout.
`integration.py` preserves the existing routing, EP transport, ETP tree, and
combine seams, and adds a native grouped-GEMM backward for training.

The unified integration passes engine/trainer score checks, TP4/EP8/DP2
composition, and a native SkyRL PPO step with zero score gap, finite gradients,
and changed weights. See [integration qualification](qualification-integration.json).
Backward uses native grouped GEMMs; shape invariance is asserted for forward,
not for the backward reductions. The five-step production comparison in
[TP8_PERFORMANCE.md](TP8_PERFORMANCE.md#production-validation) records zero
pre-update score mismatch and the remaining end-to-end overhead over native.

```python
import torch
from isoexec.ops.moe.moe_sm90 import moe

with torch.no_grad():
    y = moe(x, gate_up, down, expert_ids, probabilities, leaves=8)
```

Inputs are `x[T,H]`, `gate_up[E,2I,H]`, `down[E,H,I]` in BF16 or FP16;
`expert_ids[T,topk]` is contiguous CUDA int32 and `probabilities[T,topk]` is
contiguous CUDA FP32. Routing scores and top-k selection belong to the caller.
`y[T,H]` has the input dtype. `topk` may be 1–32, including repeated expert IDs.

For already dispatched activations:

```python
from isoexec.ops.moe.moe_sm90 import make_plan, fc1, fc1_glu, fc2

# CUDA int32 exclusive expert offsets, starting at 0 and ending at R.
plan = make_plan(offsets, rows=grouped_x.shape[0])
intermediate = fc1_glu(grouped_x, gate_up, plan, grouped_probabilities)
partial = fc2(intermediate, down, plan, leaves=8)  # FP32 [R,H], never [L,R,H]
```

`fc1` exposes the raw narrow grouped GEMM. `fc1_glu` fuses the projection,
activation and probability multiplication. Both GEMMs accept `out=`. Plans may
be reused while their expert offsets remain the same. `route`, `dispatch`,
`experts` and `combine` also expose the individual stages.
Rebuild a `RoutePlan` whenever the selected IDs change, even if expert counts
remain equal. Graph capture can include that rebuild.

## Numerical contract

The kernel family has its own arithmetic identity, version 1. It does **not**
claim bitwise equality with the previous Triton implementation or with cuBLAS.
Both runtimes use this identity; the mandatory pre-update score gate remains active.

* The reduced dimension advances in ascending `k16` WGMMA atoms. Tensor-core
  accumulators are FP32, with no unordered floating-point atomics or adaptive
  split-K. Scheduling and output tile sizes may change with the batch; a row's
  arithmetic does not.
* FC1 rounds its projection to the operand dtype. The fused epilogue separately
  rounds SiLU, its product with the up projection, and the product with the FP32
  routing probability. Its provider is CUDA `expf` and `__fdividef`, with
  explicit round-to-nearest multiplication and conversion. Compilation disables
  FMA contraction and FTZ; tensor-core behavior is the SM90 hardware behavior.
* FC2 resets accumulation at each fixed K segment, rounds the segment result RNE
  to the operand dtype, promotes it to FP32, and evaluates the balanced binary
  tree with lower-index subtrees on the left. For eight leaves the expression is
  `((l0+l1)+(l2+l3)) + ((l4+l5)+(l6+l7))`.
* Leaves and intermediate nodes live in registers or block-local shared memory.
  FC2 writes the FP32 GEMM result once. There is no global leaf tensor, global
  partial-sum workspace, or follow-up leaf-reduction launch.
* Routing uses integer atomics to assign compact expert rows. Within-expert row
  placement is unspecified. The inverse map and row-invariant GEMMs make the
  restored result independent of that placement. Combine uses ascending expert
  ID, then original route slot for ties, with a sequential FP32 sum and one final
  output conversion.

`leaves` must be 1, 2, 4 or 8. Each K segment must be a positive multiple of 8.
Aligned contiguous K shards are accepted without gathering weights: the row and
expert strides may exceed the logical K width, but must be positive multiples
of 8 elements and base pointers must be 16-byte aligned. Other layouts fail
explicitly. These are forward primitives; a differentiable call with gradient
recording enabled raises instead of silently dropping gradients.

## Execution and building

The implementation uses Hopper WGMMA, swizzled TMA transfers, compact GPU tile
metadata, and a fused FC1 epilogue. Shape-specific schedules include transposed
16-token decode tiles and cooperating row warpgroups for larger expert groups.
The 96-wide FC2 schedule transfers exactly three K32 strips per logical segment.

The first call lazily compiles an extension. Use a CUDA toolkit matching the
installed PyTorch CUDA major version; CUDA 12.8 and a complete CUDA 13.0 toolkit
have been exercised. The compiler target is **sm_90a**, and other GPU
architectures are rejected. C++20 is selected for current PyTorch versions.
An incomplete mixture of compiler, CRT and runtime wheel versions is not a
supported toolkit.

```bash
export CUDA_HOME=/path/to/matching/cuda
export ISOEXEC_MOE_SM90_BUILD_DIR=/path/to/build-cache  # optional
python -m pytest -q isoexec/ops/moe/moe_sm90/tests
python -m isoexec.ops.moe.moe_sm90.benchmark --output /path/to/results.json
```

The default cache is under `TORCH_EXTENSIONS_DIR/isoexec/moe-sm90` (with a user-cache
fallback), separated by PyTorch version, Python ABI and source digest. `ISOEXEC_MOE_SM90_BUILD_VERBOSE=1` prints compiler
resource reports. No build happens on package import. Warm the kernels before
CUDA graph capture; plans, dispatch, GEMMs and combine can then be captured and
replayed with changing routes and in-place weight updates. There is no device to
host count readback. Invalid expert IDs or offset values cause a device assertion;
structural input errors are checked on the host.

## Performance evidence

[Measured H100 results and tuning history](PERFORMANCE.md) include the remaining
gap to unrestricted cuBLAS on larger synthetic cases. The implementation does
not universally match the fastest full-K native GEMM.

`benchmark.py` times CUDA graph replays with prebuilt routing metadata. It compares
against the existing fixed-order Triton kernels, cuBLAS strided batched GEMM,
cuBLAS plus a fused CUDA activation, direct FP32-output cuBLAS FC2, and a cuBLAS
implementation that materializes and folds the rounded leaves. Uniform expert
populations favor the native batched baseline. Full-K cuBLAS does less arithmetic
than the rounded-tree operation and is not a numerical substitute.

The benchmark reports warm-weight microbenchmarks, not end-to-end model latency.
Use `--shape E,M,H,I,L` repeatedly to select cases, with `M` the rows per expert.
The colocated tests check bit patterns rather than numerical equality for every
invariance claim; see [tests/README.md](tests/README.md).

Instruction/layout reference: [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html).
