# Hopper norm kernels (`norms_sm90`)

CUDA C++ and inline PTX for SM90: decoder RMSNorm (plain and zero-centred `1 + w`), fused residual
add + RMSNorm, the MLA latent norms, and the GatedDeltaNet gated output norm — forward plus a fast
backward. No Triton, CUTLASS, quack or vLLM dependency; one C++ extension call per op from Python,
including training (the autograd `Function` is C++), and every entry point is CUDA-graph capturable
with no host sync.

```python
from isoexec.ops.norms_sm90 import rms_norm, add_rms_norm, gated_rms_norm

y        = rms_norm(x, w, eps, zero_centered=True)        # x [..., N] bf16
y, h     = add_rms_norm(x, residual, w, eps, True)        # h = bf16(x + residual), y = norm(h)
y        = gated_rms_norm(x, z, w, eps, True)             # x, z [T, hv, N] -> [T, hv*N]
```

Operands are bfloat16 CUDA tensors with a unit stride on the normalized dimension; other strides are
free (the GLM `kv_a` split view and the GDN gate's in_proj slice are read in place). Weights are
bfloat16 or float32. Widths: `N % 256 == 0`, `N == 128`, `N == 384` — every production width
(2048 / 4096 / 5120 decoder hidden, 768 and 512 MLA latents, 128 GDN value head). Gradients are
returned for `x`, `weight`, `residual` and the gate `z`.

`ops/_dispatch` binds these kernels into both host tables (`integration.bind`) on the arch whose
`FAMILIES["norms"]` row names this package. Both hosts resolve the same row — recipe v1 is a different
rounding schedule from the eager/fused impls it replaces.

## Numerical contract

The family has its own arithmetic identity, **recipe version 1**. It does **not** claim bitwise
equality with the eager (`F.rms_norm` → quack CuTe), the Triton `fused_outnorm`, TE or FLA kernels.
Both runtimes execute this identity or neither does.

`reference.py` is the executable statement of the recipe; `tests/test_sm90.py::test_matches_the_declared_recipe`
holds the kernels to it bit for bit at every production width.

**Forward.** For a row of width `N = L * 8 * K`, with `L` lanes and `K` chunks per lane taken from a
table indexed by `N` alone (`csrc/plan.h::fwd_lanes`: `L = 32` when `256 | N`, else `L = 16`):

* **Lane map.** Lane `l` owns columns `k*8L + 8l + j` for `k` in `[0, K)`, `j` in `[0, 8)`. The map is
  fixed by `N`; it is also what makes each load instruction of a warp cover one contiguous 8L-element
  region.
* **Sum of squares.** Each lane runs an ordered fp32 chain seeded at `+0`:
  `acc = add.rn(acc, mul.rn(v, v))` over its leaves in ascending `(k, j)`. The square is a separate
  rounded multiply — never an FMA — and the build passes `--fmad=false --ftz=false`.
* **Fold.** The lane roots combine by a butterfly with descending XOR offsets `L/2 … 1`, one
  `add.rn` per stage. IEEE addition is commutative, so every lane ends with the same bits.
* **rstd.** `frsqrt_rn(add.rn(div.rn(ssq, N), eps))` — the divide, the add and the reciprocal square
  root are each correctly rounded fp32 operations (`__frsqrt_rn` is correctly rounded on this
  toolchain; `rsqrt.approx` and a reciprocal-multiply divide are not, and are not used). `eps` is
  added to the mean square, before the root.
* **Epilogue.** `y = rnd_bf16(mul.rn(mul.rn(v, rstd), g))` — one narrowing round per element.
  `g = w` (plain) or `g = add.rn(1, w)` formed in fp32 registers from the live parameter, never
  cached. An fp32 weight is read as-is; a bf16 weight converts exactly.
* **Fused add.** `h = rnd_bf16(add.rn(x, r))` is stored as the residual stream and normalized. That
  is bit-for-bit torch's own bf16 add, so a host may keep either form of the residual.
* **Gated out-norm.** `y = rnd_bf16(mul.rn(mul.rn(mul.rn(v, rstd), g), silu(z)))` with
  `silu(z) = div.rn(z, add.rn(1, expf(-z)))`, CUDA libdevice `expf` and the non-FTZ divide. The
  single narrowing round is at the end. `expf` uses `ex2.approx.ftz` internally, so a gate below
  about −100 underflows to a signed zero instead of an fp32 subnormal; that is deterministic and
  identical in every phase.

**Batch invariance (the hard part).** A token's output bits depend on its own row and the weight
only. The lane count, the chunk count, the chain order, the fold tree, the intrinsics and the cast
points are all functions of `N`. Rows per CTA, threads per CTA, grid shape, the graph the call is
captured in, TP rank shapes (GDN heads per rank change the row count, not the row) and phase
(decode / prefill / trainer forward) are execution choices and never enter the arithmetic. Padding
rows are inert: the tail of the last block recomputes the last live row rather than reading beyond
the batch.

**Backward (repeatable for identical inputs and shape).** It consumes the forward's saved `rstd` and recomputes
nothing else:

```
xh = x * rstd;  gy = dy * g;  dx = rstd * (gy - xh * dot(xh, gy) / N);  dw = sum_rows dy * xh
gated:  a = silu(z), a' = s * (1 + z*(1 - s)), s = 1/(1 + exp(-z))
        dz = dy * xh * g * a';  gy = dy * a * g;  dw = sum_rows dy * a * xh
add:    dx = dresidual = dnorm + dresidual_out
```

Accumulation is fp32. Each CTA writes a disjoint band partial; a second kernel folds bands in
ascending order using explicit rounded additions. This keeps replicated weight gradients identical
without relying on CTA arrival order. The existing shape-dependent lane/band plan is retained, so
this does not promise gradient equality across different shapes or band overrides. Forward and
input-gradient arithmetic are unchanged. Partial storage is at most1024*N fp32 values (8MiB at
N=2048), and no partial buffer is allocated for a gated norm without affine weights. Grads remain
correct against float64 autograd and pass exact repeated and CUDA-graph checks (`tests/test_sm90.py`).

## Performance (H100, CUDA graph, mean of 20)

The table below is historical, measured before deterministic dW folding. Forward arithmetic is
unchanged; its backward timings do not describe the corrected implementation. The two-rank
T=20480 reproduction measured warm backward medians of0.186–0.192ms for RMS N=2048 and
0.196–0.206ms for gated N=128/hv=8, versus0.158–0.171ms and0.148–0.165ms before the fix.
Those CUDA-event measurements include the autograd call and are not this table's graph benchmark.

Against the kernel each site actually dispatches — vLLM `_C` / Inductor / FLA on the engine,
TransformerEngine and FLA `FusedRMSNormGated` on the trainer — and against the current IsoExec
binding. Full tables: `/mnt/local_storage/logs/norms-sm90-bench-20260917/final/report.md`.

| site (median of the shapes measured) | vs native | vs current IsoExec |
|---|---|---|
| trainer RMSNorm fwd+bwd (H 2048/4096/5120) | 1.01x (0.49x at H=5120) | 0.38x |
| trainer gated out-norm fwd+bwd | 1.06x | 0.15x |
| trainer MLA latent norms fwd+bwd (N 768/512) | 1.10x / 1.42x | 0.89x / 0.97x |
| engine norms, prefill | 0.62–0.72x (MLA q_a 1.01x) | 0.84–1.18x |
| engine norms, decode | 0.80–1.05x | 0.49–1.27x |
| eager host time, every site | 0.20–0.71x | 0.16–0.44x |

Eager numbers are host-bound: one pybind call replaces `F.rms_norm`'s Python dispatch or an eager op
chain. Graph numbers are device time.

## Files

`csrc/common.cuh` (lane map, loads/stores, the fold), `csrc/fwd.cuh`, `csrc/bwd.cuh`,
`csrc/plan.h` (the recipe table and the execution plans), `csrc/launch_{fwd,bwd}.cu`,
`csrc/host.cpp` (validation, allocation, C++ autograd, pybind), `_extension.py` (lazy build,
`sm_90a`, build dir outside the repo), `ops.py`, `reference.py`, `integration.py` (table bindings),
`_register.py`, `tests/`.
