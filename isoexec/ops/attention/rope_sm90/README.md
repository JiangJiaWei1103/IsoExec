# rope_sm90: SM90 RoPE and fused q/k-norm + RoPE

Hand-written CUDA C++ (PTX) kernels for H100/SM90, one extension call per op:

* `rope(q, k, positions, table, style=, out_style=, inplace=)` -- rotate-half ("neox") or interleaved pairs,
  output layout independent of input layout (GLM MLA reads the raw interleaved views and writes the
  rotate-half order the MLA core caches, with no gather copies). MiMo full rotary, Qwen partial rotary.
* `qk_norm_rope(q, k, wq, wk, positions, table, eps, zero_centered=True)` -- per-head RMSNorm with
  `1 + w` (Qwen3.5/3.6 attention) and partial neox RoPE in one kernel; `table=None` is the norm alone.
* `build_table(theta, rotary_dim, max_positions, device, mrope_section=, mrope_interleaved=)` -- the
  per-model cos/sin table.

Forward is batch invariant by construction and bit-tested; backward kernels (q, k and both norm
weights) are exact fp32 calculus without an invariance claim. Everything is CUDA-graph capturable, has
no host synchronization, and handles strided views.

The Qwen output gate is not fused: in IsoExec the gate is already a column view of the packed q|k|v|gate
GEMM, so vLLM's gate copy (needed there because its projection interleaves q and gate per head) has no
counterpart to remove.

## Numerical contract (recipe `rope_sm90` version 1)

Identity is the recipe below, not agreement with any other kernel: v1 differs from `rope.apply:eager`
(bf16 three-round chain) and from `norms.qk:eager_zero_centered`, so both hosts switch together
(`ops/_dispatch.FAMILIES["rope"]`, whose resolution is a compared switch). Any change to the recipe is a
version bump.

All arithmetic is IEEE round-to-nearest-even with explicit intrinsics (`__fmul_rn`, `__fadd_rn`,
`__fsub_rn`, `__fdiv_rn`, `__fsqrt_rn`, RN narrowing); the translation units are built with
`--fmad=false --ftz=false` and the emitted PTX contains only `mul.rn/add.rn/sub.rn/div.rn/sqrt.rn/cvt.rn`.
Inputs widen exactly (bf16/fp16 -> fp32). `h = rotary_dim / 2`.

**cos/sin.** `inv_freq_j = 1 / theta^(2j/rotary_dim)` in host IEEE double (Python `**` and `/`).
Table row `p` is `[cos_0..cos_{h-1} | sin_0..sin_{h-1}]` with
`cos_j = fp32_rn(cos_double(double(p) * inv_freq_j))` (device libm double `cos`/`sin`, CUDA 13.0
toolkit; the host glibc evaluation agrees on every tested row). The table is a cache: the in-kernel
evaluation of the same expression is bit-identical (measured), and every capacity containing `p` gives
the same row. The table is fp32 (a bf16 table, as vLLM stores, would round cos/sin to bf16 precision first).

**Position lookup** happens inside the kernel: column `j` of token `t` reads row
`positions[axis(j), t]`; `axis(j)` is 0 for 1-D positions, and for MRoPE `[3, T]` positions it follows the
checkpoint's sections (Qwen3.5 interleaved layout: T base, H/W on columns `1 + 3i` / `2 + 3i`, identical
to `common/rope.py`). Text-only `[3, T]` rows with equal axes produce the `[T]` bits. No per-forward table.

**Rotation** (pair `(x1, x2)` = `(x_j, x_{j+h})` for neox, `(x_{2j}, x_{2j+1})` for interleaved):
`y1 = rn(x1*c) - rn(x2*s)`, `y2 = rn(x2*c) + rn(x1*s)` (two RN products, one RN add/sub), then one RN
narrowing to the operand dtype. Lanes `>= rotary_dim` are bit copies.

**q/k norm + rope**, per (token, head) row `x[0..d)`, `d` a power of two in {64, 128, 256}:

1. `ss` = balanced binary tree over the `d` leaves `x_i * x_i` (RN), lower index on the left: level 0 adds
   `(x_{2u}^2, x_{2u+1}^2)`, level 1 adds adjacent level-0 sums, ... A fixed per-row fold: the same
   for any batch, head count, TP rank, block size or thread layout.
2. `inv = 1 /rn sqrt_rn(ss /rn d +rn eps32)`, `eps32 = fp32_rn(eps)`.
3. `g_i = 1 +rn w_i` (zero-centred; `w` widened exactly, fp32 precision -- not a bf16 `1+w`) or `g_i = w_i`.
4. `n_i = (x_i *rn inv) *rn g_i`.
5. Lanes `< rotary_dim`: rotation above applied to the unrounded fp32 `n`; one RN narrowing. Other lanes:
   RN narrowing of `n_i`. There is no intermediate narrowing between norm and rope.

Declined shapes (`rotary_dim % 4 != 0`, q/k `d` outside {64,128,256}) run `reference.py`, a torch fp32
transcription of the same recipe: same bits, slower.

## Execution plan (free; never changes a bit)

* Grid `(token, head group)`; a thread owns two adjacent elements (one 32-bit load/store of two bf16):
  rope threads own the pairs `(2v, 2v+1)`; q/k-norm threads own `(x_{2u}, x_{2u+1})`.
* Rows per block: rope `ceil(128 / units)` (128 threads per block), q/k norm one row per block (`d/2`
  threads).
* The sum-of-squares tree runs as a per-thread pair add, a 5-step ascending-offset warp butterfly
  (`shfl.sync.down`) per 32 threads, and a segment tree in the row leader; `inv` crosses one barrier.
* Out-of-place partial rotary copies pass-through lanes inside the kernel below 4M operand elements and
  clones the operand in bulk (then rotates the clone in place) above; `inplace=True` rotates the caller's
  tensor. The engine binding rotates its own projection views in place whenever autograd is off.
* Backward accumulates weight-gradient partials over 16 tokens with atomic float2 adds, then sums.

## Building

The first kernel call compiles the extension with `torch.utils.cpp_extension.load` (about 30 s),
`TORCH_CUDA_ARCH_LIST=9.0a`, `-gencode=arch=compute_90a,code=sm_90a`, `--fmad=false --ftz=false`.
Cache: `ISOEXEC_ROPE_SM90_BUILD_DIR` (default under `TORCH_EXTENSIONS_DIR/isoexec/rope-sm90`).
Importing the package does not build.

## Integration

Selected by `ops/_dispatch` on the arch whose `FAMILIES["rope"]` row names this package, on both hosts at
once. `integration.bind` rebinds the host tables
(`runtimes/eager/host.trainer_op_table`, `runtimes/vllm/wrapper.engine_op_table`):

* models with q/k norm: `norms.qk -> sm90_qk_norm_rope_v1`, subsuming `rope.apply`;
  `common/attention.py` calls the fused kernel once per layer and computes no angle table.
* otherwise: `rope.apply -> sm90_table_v1` (positions only); `common/mla.py` hands it the raw interleaved
  MLA views.

The table capacity is `ISOEXEC_ROPE_SM90_MAX_POSITIONS` (default 262144, bits independent of it).
Registry: `spec.py` (family `rope_sm90` in `core/registry_build._FAMILIES`). Trainer and engine
execution views digest equal where the seam selects it (`tests/test_contract_cpu.py`).

## Tests

See [tests/README.md](tests/README.md) for numerical and integration coverage.
