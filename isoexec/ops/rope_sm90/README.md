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

## Rejected alternatives (H100, CUDA-graph replay, mean ms)

| Alternative | Measurement | Why rejected |
|---|---|---|
| In-kernel double `cos/sin` from positions (no table) | MiMo q32+k8 T=10240: 0.150 vs table 0.087; T=20480: 0.296 vs 0.198; decode 0.0032 vs 0.0027 | bit-identical to the table but 1.5-1.7x slower at prefill/train |
| In-kernel fp32 `cosf/sinf` of an fp32 angle | same speed as the table (0.098 / 0.193) | 2.9% of output bits differ: fp32 `pos * inv_freq` loses angle bits at large positions |
| bf16 cos/sin table (vLLM layout) | -- | cos/sin rounded to bf16 precision before the product |
| 32 fixed lanes (8-term chains) + warp tree for `ss` | Qwen q/k T=10240: 0.065 vs tree 0.026; T=20480 4+1 heads: 0.177 vs 0.085 | 2-2.5x slower than the pair-unit tree layout |
| One element per thread, 256 threads/row, same tree | T=20480 4+1 heads: 0.263 | 3x slower than two elements per thread |
| Token blocks for q/k norm (2/4/8 rows per block) | T=20480: 0.107 / 0.155 / 0.188 vs 0.085 (1 row) | slower; the recipe is unchanged either way |
| `__frsqrt_rn` or libdevice `rsqrtf` for `inv` | 0.0871 / 0.0845 vs 0.0868; 0 of the sampled bf16 outputs changed | no speed gain; `1/sqrt` is correctly rounded in two IEEE ops and transcribes exactly into torch for the bit tests |
| Thread per element pair, 512 threads/token block (first rope kernel) | MiMo q-only T=20480: 0.172 vs 0.146 (pair units, 128 threads/block) | slower; also no b32 packing |
| Per-thread sequential loops (thread = head) | MiMo T=20480: 4.78 | ~30x slower: this architecture wants width, not chains |
| Always copy pass-through lanes in the kernel (2 or 8 elements/thread), or always clone | Qwen rope-only q2+k1: T=10240 in-kernel 0.0213 / 0.0204 vs clone 0.0179; T=2048 0.0061 / 0.0063 vs clone 0.0067; decode 0.0018 vs clone 0.0038 | neither wins everywhere: size-based plan (clone at >= 4M elements) |
| bf16 round-trip between norm and rope (vLLM kernel) | -- | an extra narrowing and lost precision; the fused op has no unfused twin to match |
| Backward weight grads from full `[T,H,d]` fp32 products + `torch.sum` | T=20480 4+1 heads: 0.185 + 0.149 ms vs 0.168 + 0.018 (16-token atomic partials) | the reduction dominated |
| Position assert removed | no measurable difference | kept: an out-of-table position is a device assert |

## Building

The first kernel call compiles the extension with `torch.utils.cpp_extension.load` (about 30 s),
`TORCH_CUDA_ARCH_LIST=9.0a`, `-gencode=arch=compute_90a,code=sm_90a`, `--fmad=false --ftz=false`.
Cache: `ISOEXEC_ROPE_SM90_BUILD_DIR` (default `/mnt/local_storage/isoexec-rope-sm90/build/<torch>-<py>`).
Importing the package does not build.

## Integration

Selected by `ops/_dispatch` on the arch whose `FAMILIES["rope"]` row names this package, on both hosts at
once. `integration.bind` rebinds the host tables
(`runtimes/eager/host.trainer_op_table`, `runtimes/vllm/wrapper.engine_fused_norm_rope`):

* models with q/k norm: `norms.qk -> sm90_qk_norm_rope_v1`, subsuming `rope.apply`;
  `common/attention.py` calls the fused kernel once per layer and computes no angle table.
* otherwise: `rope.apply -> sm90_table_v1` (positions only); `common/mla.py` hands it the raw interleaved
  MLA views.

The table capacity is `ISOEXEC_ROPE_SM90_MAX_POSITIONS` (default 262144, bits independent of it).
Registry: `_register.py` (family `rope_sm90` in `core/registry_build._FAMILIES`). Trainer and engine
execution views digest equal where the seam selects it (`tests/test_contract_cpu.py`).

## Benchmark (H100, `bench_norms_rope_isoexec_vs_vllm.py --cudagraph --rope-sm90`, 2026-09-17)

Mean of 20 CUDA-event timed calls after 5 warmups; CUDA-graph column = graph replay / reps. "native" is
the fastest kernel vLLM (engine) or TransformerEngine (trainer) dispatches at the site; "iso" is the
current IsoExec path. Trainer rows are forward + backward. Full table:
`/mnt/local_storage/logs/rope-sm90-bench-20260917/report.md`.

| site | shape | eager new / native / iso ms | graph new / native / iso ms | graph new/native | graph new/iso |
|---|---|---|---|---|---|
| Qwen3.5-35B engine qk-norm+rope, decode 1 | q[1,2,256] k[1,1,256] | 0.030 / 0.133 / 0.418 | 0.0022 / 0.0078 / 0.0109 | 0.29x | 0.21x |
| same, decode 512 | q[512,2,256] | 0.029 / 0.129 / 0.455 | 0.0032 / 0.0087 / 0.0185 | 0.37x | 0.18x |
| same, prefill 10240 | q[10240,2,256] | 0.045 / 0.146 / 0.461 | 0.031 / 0.045 / 0.073 | 0.69x | 0.43x |
| Qwen3.5-35B trainer TP4 qk-norm+rope fwd+bwd, 20480 | q[20480,4,256] k[.,1,256] | 0.336 / 0.678 / 1.479 | 0.283 / 0.341 / 0.926 | 0.83x | 0.31x |
| Qwen3.6-27B trainer TP4 qk-norm+rope fwd+bwd, 20480 | q[20480,6,256] | 0.425 / 0.737 / 1.675 | 0.380 / 0.433 / 1.237 | 0.88x | 0.31x |
| MiMo-7B engine rope, decode 64 | q[64,32,128] k[.,8,128] | 0.015 / 0.027 / 0.132 | 0.0020 / 0.0046 / 0.0033 | 0.44x | 0.62x |
| MiMo-7B engine rope, prefill 10240 | q[10240,32,128] | 0.091 / 0.137 / 0.144 | 0.088 / 0.136 / 0.090 | 0.64x | 0.97x |
| MiMo-7B trainer rope fwd+bwd, 20480 | q[20480,32,128] k[.,8,128] | 0.368 / 0.469 / 3.356 | 0.333 / 0.433 / 3.196 | 0.77x | 0.10x |
| GLM-4.7-Flash engine MLA rope, decode 256 | q_pe[256,5,64] k_pe[.,1,64] | 0.049 / 0.055 / 0.211 | 0.0018 / 0.0028 / 0.0072 | 0.65x | 0.25x |
| GLM-4.7-Flash engine MLA rope, prefill 10240 | q_pe[10240,5,64] | 0.048 / 0.051 / 0.222 | 0.0090 / 0.0137 / 0.0252 | 0.66x | 0.36x |
| GLM-4.7-Flash trainer MLA rope fwd+bwd, 10240 | q[10240,20,64] | 0.185 / 0.240 / 1.139 | 0.057 / 0.116 / 0.637 | 0.49x | 0.09x |

Not dispatched when the flag is on, reported for completeness: the norm-only op (`table=None`) is slower
than TE RMSNorm fwd+bwd at T >= 8192 (1.02-1.41x) and than vLLM Inductor forward at prefill (1.03-1.30x);
the fused op replaces both at every Qwen site.

## Tests and benchmark

See [tests/README.md](tests/README.md). Benchmark arm: `--rope-sm90` in
`/home/ray/default/bench_norms_rope_isoexec_vs_vllm.py`; results in
`/mnt/local_storage/logs/rope-sm90-bench-20260917/report.md`.
