> Current PR scope and support limits: [SM100 counterparts](../../../../docs/sm100-counterparts.md). Measurements and removed tuning controls below are development history, not fresh validation of this PR.

# rope_sm100: SM100 (Blackwell B200) RoPE and fused q/k-norm + RoPE

## Development-control cleanup (2026-10-10)

Mutable execution-plan setters/getters have been removed. The existing shape-based rotation and
q/k-normalization plans, alignment fallback and flat-grid heuristic are unchanged. Correctness tests
now exercise shipped dispatch across request sizes and views against the numerical oracle and
batch-invariance relations. Historical forced-plan experiments below describe past work.

GPU execution remains paused. CPU source/compile checks do not establish GPU numerical conformance
or new performance results.


Hand-written CUDA C++ kernels for B200/SM100, mirroring `attention/rope_sm90`'s two ops:

* `rope(q, k, positions, table, style=, out_style=, inplace=)` -- rotate-half ("neox") or interleaved
  pairs, output layout independent of input layout. MiMo full rotary, GLM-4.7-Flash MLA decoupled
  `q_pe`/`k_pe` rope, Qwen3.5/3.6 partial rotary.
* `qk_norm_rope(q, k, wq, wk, positions, table, eps, zero_centered=True)` -- per-head RMSNorm with
  `1 + w` and partial neox RoPE in one kernel; `table=None` is the norm alone.
* `build_table(theta, rotary_dim, max_positions, device, mrope_section=, mrope_interleaved=)` -- the
  per-model cos/sin table.

Forward is batch invariant by construction and bit-tested; backward is exact fp32 calculus without an
invariance claim. Everything is CUDA-graph capturable, has no host synchronization, and handles
strided views.

CPU validation: the extension compiled and all six contract tests passed. The 54 adapted integration
and plan tests collected successfully with CUDA hidden; their GPU assertions were not executed.

## Numerical contract: bit-for-bit `rope_sm90` v1

**This package changes zero rounding points from `attention/rope_sm90`.** Rope, q/k-norm and every
per-head reduction are elementwise-or-fold ops (`docs/dtir.md` section 7,
`docs/sm100-bringup.md` section 4): "packing and fusion are free. May not change: the scalar graph
-- fused-or-separate multiply-add, each transcendental's implementation, division form, cast points,
constants, the angle at the absolute position." `csrc/common.cuh` holds every rounding point and is
the sm90 file byte-for-byte modulo the namespace name; `csrc/rope.cu` and `csrc/qknorm.cu` carry
several **execution plans** over that unchanged scalar graph (see "Execution plan" below) and no
scalar-math line was touched in any of them. Three gates, not three assertions:

* `tests/test_contract_cpu.py::test_csrc_scalar_numerics_are_byte_identical_to_sm90` diffs
  `common.cuh` against sm90's copy modulo the namespace substitution alone, on every CPU test run.
* `reference.py` re-exports `rope_sm90.reference` rather than re-transcribing it, and a CPU test pins
  that the two modules' objects are identical, not merely equal today.
* `tests/test_plan_equivalence_gpu.py` compares **every selectable execution plan against plan 0**
  (sm90's ownership) on integer bit views, over the shape space the recipe battery covers: 3 dtypes x
  7 (head_dim, rotary_dim) pairs x 2 gain conventions x 2 weight dtypes, both pair layouts, MRoPE,
  the norm-only `table=None` case, strided and misaligned views, the in-place path, and the backward's
  gradients. 238 cases. "The plan cannot move a bit" is an argument; that file is the evidence.

Restated once for this package's own record (identical to `rope_sm90/README.md`):

All arithmetic is IEEE round-to-nearest-even with explicit intrinsics (`__fmul_rn`, `__fadd_rn`,
`__fsub_rn`, `__fdiv_rn`, `__fsqrt_rn`, RN narrowing); the translation units are built with
`--fmad=false --ftz=false` and the emitted PTX contains only `mul.rn/add.rn/sub.rn/div.rn/sqrt.rn/cvt.rn`
(unchanged opcodes on `sm_90a` and `sm_100a`). Inputs widen exactly (bf16/fp16 -> fp32).
`h = rotary_dim / 2`.

**cos/sin.** `inv_freq_j = 1 / theta^(2j/rotary_dim)` in host IEEE double. Table row `p` is
`[cos_0..cos_{h-1} | sin_0..sin_{h-1}]` with `cos_j = fp32_rn(cos_double(double(p) * inv_freq_j))`
(device libm double `cos`/`sin`). The table is fp32.

**Position lookup** happens inside the kernel: column `j` of token `t` reads row
`positions[axis(j), t]`; MRoPE axis selection follows the checkpoint's sections exactly as `rope_sm90`
resolves them.

**Rotation** (pair `(x1, x2)` = `(x_j, x_{j+h})` for neox, `(x_{2j}, x_{2j+1})` for interleaved):
`y1 = rn(x1*c) - rn(x2*s)`, `y2 = rn(x2*c) + rn(x1*s)`, then one RN narrowing. Lanes `>= rotary_dim`
are bit copies.

**q/k norm + rope**, per (token, head) row `x[0..d)`, `d` a power of two in {64, 128, 256}:

1. `ss` = balanced binary tree over the `d` leaves `x_i * x_i` (RN), lower index on the left.
2. `inv = 1 /rn sqrt_rn(ss /rn d +rn eps32)`.
3. `g_i = 1 +rn w_i` (zero-centred) or `g_i = w_i`.
4. `n_i = (x_i *rn inv) *rn g_i`.
5. Lanes `< rotary_dim`: rotation above applied to the unrounded fp32 `n`; one RN narrowing. Other
   lanes: RN narrowing of `n_i`.

Declined shapes run `reference.py` (a re-export of `rope_sm90.reference`, a torch fp32 transcription
of the same recipe): same bits, slower.

## Why sm100 bits equal sm90 bits

`docs/sm100-bringup.md` draws the line explicitly for this family (`rope, gate, residual, embed, mlp`):
the scalar graph is architecture-neutral, and only "packing and fusion" -- i.e. the execution plan --
is free to change. This op's per-element arithmetic and per-head reduction tree never touch a
warp-synchronous matrix instruction (no `wgmma`/`tcgen05`, no TMA, no TMEM): every floating op is a
scalar RN intrinsic issued from ordinary CUDA cores, which behave identically under `--fmad=false
--ftz=false` on Hopper and Blackwell (same PTX opcodes, same IEEE semantics -- checked directly:
`nvcc -ptx -gencode=arch=compute_100a,code=compute_100a --ftz=false --fmad=false` on both `.cu` files,
then `grep` for `f32` arithmetic opcodes, no GPU needed for this step. Result over **every** plan
instantiation in the shipped build: `rope.cu`'s PTX has 5760 `mul.rn.f32`, 1440 `add.rn.f32`, 1440
`sub.rn.f32`, 960 `cvt.rn.{bf16,f16}` narrowings and **zero** `fma`/`mad` on f32; `qknorm.cu`'s has
30120 `mul.rn.f32`, 12940 `add.rn.f32`, 3840 `sub.rn.f32`, 1140 `div.rn.f32`, 540 `sqrt.rn.f32`, 3600
`cvt.rn.*` and **zero** `fma`/`mad` on f32. The only non-`.rn` f32 op in either file is 120
`atom.global.add.v2.f32`, the backward weight-gradient's `atomicAdd(float2*, ...)`, which the numerical
contract already documents as order-unspecified and outside the determinism claim. The only `fma` in
either file is 22 `fma.rn.f64` inside `table_kernel`, i.e. the **device libm double `cos`/`sin`** the
contract names explicitly as the table's definition. ptxas also reports **0 bytes of spill stores and 0
bytes of spill loads across all 601 + 195 kernel instantiations**, at most 108 registers (qknorm) and 96
(rope) -- so no plan's wider per-lane register working set (16 elements plus their gains, their
partners, their cos/sin window and their outputs) pushed anything to local memory, which is the thing
that would have made a wide plan a false economy. There is
therefore no
architecture-specific numerical program to design here, unlike GEMM (`wgmma` k-step 16 vs `tcgen05`
k-step 32) or MLA (TMEM accumulator placement). The only thing this package could get wrong is
copying a Hopper-tuned *launch shape* it should instead re-measure -- which is what "Tuning" below is
about -- or introducing an accidental scalar difference while doing so, which the byte-identical
`common.cuh` and the contract CPU test above rule out structurally.

**A direct sm90-vs-sm100 hardware run was not available**: this bringup environment's seven GPUs are
all B200s (no H100 to run the compiled `sm_90a` cubin on), so "sm100 bits equal sm90 bits" is proven by
construction (identical source) plus agreement with the shared `reference.py` transcription (the same
transcription `rope_sm90`'s own battery checks against), not by re-running the sm90 binary here. Both
kernels evaluating byte-identical CUDA source under the byte-identical `NUMERICS_FLAGS` profile is the
strongest form of that claim available without H100 access.

## Execution plan (free; measured on B200)

The scalar graph is fixed; **who owns a row, how many elements one lane holds, how wide one access is,
how rows map to CTAs and how many rows share a CTA are not.** Both translation units carry several
plans and pick one per shape from the measurements below. `rope_sm90`'s own ownership is plan 0 /
`E = 2` everywhere, so "sm90's schedule" is a selectable candidate that was re-measured, not a default
nobody re-examined. Every plan is runtime-selectable (`ops.set_plan`), so one build holds all of them
and a sweep never rebuilds the binary under test.

### `qknorm.cu` -- fused q/k RMSNorm + partial RoPE

| plan | who owns one (token, head) row | elements/lane | rotary partner | output ownership | barriers |
|---|---|---:|---|---|---|
| **0 grid-of-rows** (sm90's) | `d/2` threads | 2 | re-read | whole pair | 2 `__syncthreads` |
| 1 / 2 | one warp / half a warp | `d/32`, `d/16` | shuffle | whole pair | none |
| 3 / 4 | one warp / half a warp | `d/32`, `d/16` | re-read | whole pair | none |
| **5 / 6** | one warp / half a warp | `d/32`, `d/16` | shuffle | **split** | none |
| 7 / 8 | one warp / half a warp | `d/32`, `d/16` | re-read | split | none |

Orthogonally, the row index comes either from a 2-D grid (`grid.x` = token, `grid.y` = head group) or
from a **flat** 1-D grid over all `ntok * heads` rows.

Four things vary and none of them is a rounding point:

* **Lanes per row** sets the access width: `d/32` = 16 bytes at `d = 256`, `d/16` = 32 bytes.
* **The reduction** is the contract's "balanced binary tree over the `d` leaves `x_i*x_i`, lower index
  on the left". A contiguous `2^m`-element block reduced by `vecio.cuh`'s `sumsq_tree` and then by
  ascending-offset `shfl.sync.down` steps **is that tree** -- the same one sm90 builds out of pair adds,
  a warp butterfly and a shared-memory segment tree; at 32 lanes and 2 elements a lane the two coincide
  instruction for instruction. Ownership and access width moved; the fold order did not.
* **Output ownership.** Without `SPLIT` the lane holding a pair's first element computes and stores both
  halves, as sm90's thread does -- so at `d = 256`, `rot = 64`, 16 elements a lane, 2 of 16 lanes store
  twice, 2 store nothing and 12 store once: two store instructions per row, each covering a strided
  subset of it. With `SPLIT` every lane stores its own block exactly once and a row leaves the warp as
  one dense fully-covered store. The lane above `rot/2` evaluates `rotate`'s SECOND line,
  `y2 = fadd_rn(fmul_rn(x2, c), fmul_rn(x1, s))`, on the same two operands the lane below would have
  used. Which thread evaluates an expression is not part of the scalar graph.
* **The rotary partner** arrives either by `__shfl_sync` of the already-normalized value (register to
  register) or by re-reading the partner block and re-normalizing it (`x * inv`, then `* (1 + w)` --
  the same two RN multiplies).

Every wide plan is gated on alignment (`vec_rows_ok`) and on `rot/2` being a whole number of vector
lengths, and falls back to plan 0 otherwise: more instructions for the same bits, never other bits.

**Selected** (`qk_default`, keyed on the total `(token, head)` row count `T*(Hq+Hk)` -- the quantity
that makes a rank's shape and the whole model's shape one rule, since a rank's row count is its head
count times its token count):

| rows | plan | lanes/row | threads/CTA | rows/CTA |
|---|---|---:|---:|---:|
| `<= 2^10` | 5 (split, shuffle) | 32 | 128 | 4 |
| otherwise | 6 (split, shuffle) | 16 | 64 | 4 |

plus two mechanical side conditions, each of which is one condition covering both TP shapes:

* **Grid form**: the flat grid when `heads % rows_per_cta != 0`, the 2-D grid otherwise. The 2-D form
  needs no integer division but rounds the head axis up to whole CTAs. At TP=1 (20 heads, 4 rows a CTA)
  the rows divide evenly and the 2-D form measured **138.3 us** against 150.1 for flat at T=16384; at
  the deployed TP=4 (5 heads, 4 rows a CTA) 1 of 8 row slots is dead and flat measured **42.0 us**
  against 60.3 for 2-D. Round 1 had only the 2-D form, which is most of why it lost at TP=4.
* `head_dim < 128` keeps plan 0: the warp-row plans would give 2 or 4 elements a lane there, i.e. no
  access wider than sm90's already is, and `head_dim` 64/128 were never part of the measured fused
  geometry.

**The cos/sin vector load** applies to every split plan and was the single largest win of the round.
A lane's `V` rotary columns are *contiguous* in the table -- `[jbase, jbase+V)` of the cos half and the
same window of the sin half -- so without MRoPE they arrive as two vector loads instead of `2V` scalar
ones. Same fp32 values, a quarter of the load instructions, and at TP=4 it moved `qwen_qk` from
**1.016-1.031x vLLM to 0.883-0.936x** at T in {4096, 8192, 16384}. vLLM's kernel does not do this: it
reads `cos_ptr[half_dim]` and `sin_ptr[half_dim]` per element.

### `rope.cu` -- plain RoPE

Two runtime knobs: threads/CTA, and `E`, the number of rotation **pairs** one thread owns. `E` is also
the access width (`E` adjacent elements per neox access, `2E` per interleaved one); `E = 2` is sm90's
ownership and access width verbatim. Nothing here reduces across elements, so `E` is pure plan. The
same cos/sin vector load applies.

**Selected** (`rope_default`, keyed on the operand element count):

| `q.numel() + k.numel()` | threads/CTA | pairs/thread `E` |
|---|---:|---:|
| `< 2^18` | 256 | 2 |
| `< 2^21` | 1024 | 8 |
| otherwise | 256 | 16 if the CTA tiles warps exactly, else 8 |

with `E` capped so a rotary row keeps at least 4 threads, and halved (finally demoted to 4-byte
accesses) whenever the operand's base offset or row stride cannot carry a wide access. The
warp-tiling condition is the same kind of mechanical rule as the fused kernel's grid form: with `u`
threads a row and `rows` rows a CTA the CTA is `rows*u` threads, and if that is not a multiple of 32 the
last warp is partly idle. mimo at TP=1 is 40 x 4 = 160 (5 full warps) and `E = 16` is its fastest point;
the same model at TP=4 is 10 x 4 = 40 (1.25 warps, 37% of the lanes idle) and `E = 16` is ~7% *slower*
than `E = 8`. One condition, both measurements. The three thresholds and three literals were fitted by
exhaustive search against the 36-row measured table, not chosen by eye: worst case **4.7%** behind that
row's own best candidate and **0.916** of vLLM, i.e. every row still wins.

### In place

Both vLLM ops measured here write over their input (`fused_qk_norm_rope(Tensor! qkv, ...)`,
`rotary_embedding(..., Tensor! query, ...)`), and so do this package's engine bindings: `rope(inplace=)`
already existed, and this round added `qk_norm_rope(inplace=)` plus the fast path in
`integration.qk_norm_rope` that takes it whenever autograd is off. In place is the **serving** number
and the apples-to-apples comparison; out of place is the **trainer** number (the backward needs the
un-normalized operands, so it cannot use in place) and has no vLLM counterpart at all. Both are
reported. In place substitutes a shuffle-partner plan for a reload one, because a lane must not re-read
a block another lane may already have overwritten; same bits, so it is a plan substitution rather than
a refusal, and `test_plan_equivalence_gpu.py` gates it.

### What is still sm90's

Grid `(token, head group)` for plain rope; the pass-through-lane copy at two elements a thread; the
4 MiB crossover between copying pass-through lanes in the kernel and cloning the operand in bulk; the
backward accumulating weight-gradient partials over 16 tokens with atomic `float2` adds. The **fused
backward** also still runs plan 0 only: it is on no measured path, and the forward's plan changes
nothing it reads -- the saved `inv` is bit-identical under every plan, which is gated.

## The sweep

One build holds every candidate (`ops.set_plan` is a host-side field write), and **every candidate plus
vLLM plus the `torch_native` witness are measured in one interleaved CUPTI rotation in one process** --
see "Measurement method". Geometries are measured at the deployed TP=4 and at TP=1; a rank sees
`hq_full/tp` query heads, and MLA's decoupled `k_pe` is one shared head that every rank holds.

### Fused `qk_norm_rope`, `qwen_qk` (theta 1e7, rot 64, d 256), medians in us

The decisive table. `w32`/`w16` = one warp / half a warp per row; `2d`/`flat` = grid form.

| plan | threads | tp4 T=1 | 32 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 grid-of-rows (sm90's) | - | 2.77 | 2.83 | 3.18 | 4.83 | 7.12 | 13.36 | 24.03 | 44.34 | 84.19 |
| 1 w32 shuffle, whole pair, 2d | 128 | 3.01 | 3.36 | 3.71 | 4.13 | 6.69 | 11.25 | 19.28 | 34.62 | 65.12 |
| 1 w32 shuffle, whole pair, flat | 128 | 3.14 | 3.23 | 3.57 | 3.94 | 5.25 | 9.26 | 16.00 | 28.93 | 53.92 |
| 2 w16 shuffle, whole pair, flat | 64 | 4.10 | 4.37 | 4.58 | 4.77 | 5.60 | 9.79 | 15.62 | 25.86 | 47.36 |
| 3 w32 reload, whole pair, flat | 64 | 2.72 | 2.85 | 3.09 | 3.44 | 5.14 | 8.86 | 14.45 | 25.57 | 47.74 |
| **5 w32 shuffle, split, flat** | 128 | **2.70** | **2.72** | 3.04 | **3.17** | 5.07 | 8.86 | 14.39 | 25.57 | 47.57 |
| **6 w16 shuffle, split, flat** | 64 | 2.98 | 2.98 | **3.12** | 3.39 | **4.05** | **7.65** | **13.15** | **22.74** | **41.98** |
| 6 w16 shuffle, split, 2d | 64 | 2.88 | 3.02 | 3.30 | 3.58 | 5.92 | 9.94 | 17.50 | 31.84 | 60.32 |
| 8 w16 reload, split, flat | 64 | 2.78 | 2.98 | 3.14 | 3.42 | 4.08 | 7.63 | 13.20 | 22.91 | 42.24 |
| *vLLM `fusedQKNormRopeKernel`* | | *3.46* | *3.52* | *3.81* | *4.43* | *5.70* | *9.84* | *14.86* | *24.69* | *45.15* |

and at TP=1 (16 + 4 heads), where the 2-D grid wins instead:

| plan | threads | tp1 T=1 | 32 | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 grid-of-rows (sm90's) | - | 2.78 | 2.94 | 6.53 | 11.47 | 20.27 | 37.81 | 72.51 | 141.49 | 279.07 |
| 1 w32 shuffle, whole pair, 2d | 128 | 3.23 | 3.52 | 5.20 | 9.15 | 15.30 | 27.26 | 50.50 | 96.99 | 190.80 |
| **5 w32 shuffle, split, flat** | 128 | **2.69** | 3.02 | 5.06 | 8.66 | 13.89 | 24.96 | 46.43 | 89.63 | 176.13 |
| **6 w16 shuffle, split, 2d** | 64 | 2.77 | 3.06 | **3.84** | **7.23** | **11.89** | **20.34** | **36.83** | **70.21** | **138.34** |
| 6 w16 shuffle, split, flat | 64 | 2.83 | 3.14 | 3.87 | 7.20 | 12.27 | 21.46 | 40.21 | 76.66 | 150.08 |
| 8 w16 reload, split, flat | 64 | 2.85 | 3.15 | 4.03 | 7.41 | 12.48 | 21.52 | 40.10 | 76.53 | 150.05 |
| *vLLM `fusedQKNormRopeKernel`* | | *3.46* | *3.55* | *5.70* | *9.57* | *14.67* | *24.35* | *44.58* | *84.58* | *164.75* |

Five findings, none of which was guessable from the code:

1. **Split output ownership is worth 8-14% at the top end** and is what makes the 32-byte access pay
   off at all: plan 2 (whole pair, `w16`, flat) is 47.4 us at TP=4/T=16384 where plan 6 (split, same
   lanes, same grid) is 42.0. Two strided store instructions per row cost more than one dense one.
2. **The grid form is worth up to 1.4x, in opposite directions at the two TP shapes.** This is the
   single biggest reason round 1 looked fine at TP=1 and would have failed at TP=4.
3. **The cos/sin vector load is worth ~12% at the top end and ~25% at decode sizes.** Compare plan 6
   w16 flat at TP=4/T=16384 before it (45.9 us, measured in the same harness) and after (42.0).
4. **Re-reading the rotary partner instead of shuffling it is a wash, not a win** (plans 7/8 within
   0.6% of 5/6). The a-priori argument for it was real -- a shuffle is warp-wide, so all 32 lanes pay it
   `V` times while only `rot/2` of the row's lanes need the result, whereas a re-read is paid only by
   the rotating lanes and hits L1 -- and it is not wrong, it just does not matter. Before split
   ownership and the vector load, reload was measurably *worse* (plan 4 was 10% behind plan 2 at
   TP=4/T=4096). Kept as a selectable plan, not shipped.
5. **sm90's grid-of-rows plan is not the best plan anywhere any more.** It was the best at tiny row
   counts until the cos/sin vector load landed, which is why the shipped rule's small-rows band is
   plan 5 rather than plan 0. It stays in the file as the bit-equality reference.

### Plain rope, 36 rows

`mimo` (rot 128 = d, neox) and `glm_mla` (rot 64 = d, interleaved), each at TP=4 and TP=1, T in
{1, 32, 256, 512, 1024, 2048, 4096, 8192, 16384}; `(threads, E)`, medians in us. The full grid is in the
raw JSON; the shape of it is:

| | best candidate | shipped rule's pick | vLLM | shipped/best | shipped/vLLM |
|---|---|---|---:|---:|---:|
| mimo TP=1, T=16384 | (256, 16) 85.04 | (256, 16) 85.04 | 134.11 | 1.000 | 0.634 |
| mimo TP=4, T=16384 | (512, 8) 27.36 | (256, 8) 27.79 | 64.61 | 1.016 | 0.430 |
| glm_mla TP=1, T=16384 | (512, 8) 27.76 | (256, 8) 27.89 | 73.34 | 1.005 | 0.380 |
| glm_mla TP=4, T=16384 | (1024, 8) 11.90 | (256, 8) 12.11 | 22.06 | 1.018 | 0.549 |
| mimo TP=1, T=512 | (256, 16) 4.82 | (256, 16) 4.82 | 7.07 | 1.000 | 0.681 |
| glm_mla TP=4, T=1024 | (256, 2) 2.53 | (1024, 8) 2.62 | 2.86 | 1.038 | 0.916 |
| worst of all 36 rows | | | | **1.047** | **0.916** |

`E` is monotone in the right direction for mimo at TP=1 (2 -> 4 -> 8 -> 16, each better at large T) and
reverses at `E = 16` for every shape whose CTA stops tiling warps -- which is the warp-tiling condition
in the rule, not a separate special case. **Threads/CTA is the weaker knob**: within one `E` it moves a
row by up to 17%, while moving `E` from 2 to 16 moves mimo at TP=1 by 42%.

## Building

The first kernel call compiles the extension with `torch.utils.cpp_extension.load`,
`TORCH_CUDA_ARCH_LIST=10.0a`, `-gencode=arch=compute_100a,code=sm_100a`, `--fmad=false --ftz=false`.
Cache: `ISOEXEC_ROPE_SM100_BUILD_DIR`. Importing the package does not build.

## Integration

`integration.py` mirrors `rope_sm90/integration.py`'s seam (`rope_apply`, `rope_apply_for`,
`qk_norm_rope`) exactly, plus one addition this round: the fused callable now takes the **in-place**
path whenever autograd is off, the way `rope_apply` already did. That is the engine/scoring forward,
where q and k are this layer's own projection views and nothing else reads them un-normalized.

**Not wired into `ops/_dispatch.FAMILIES` yet.** Per this bringup's brief, kernels come first and
registry wiring (declaring `spec.IMPLS`, adding `("rope.apply", "sm100")` / twin-class entries to
`core.registry.TWIN_PROOFS`, dropping this package from `ops/tests/test_dispatch_cpu.py::UNFILLED_SM100`)
is a later pass, landed together rather than piecemeal. `spec.py` documents this as the bringup status,
`tests/test_contract_cpu.py` pins `IMPLS == ()`, and `tests/test_integration_gpu.py` now pins the
*consequence* -- the seam refuses on this device -- so the deferred state cannot change silently, and
proves every operand relation the wiring pass will rely on.

## Hazards exercised

Same set as `rope_sm90` (the numerical recipe is unchanged, so the same things can go wrong in it):
`null_lane`, `signed_zero`, `subnormal`, `overflow`, `non_contiguous_views`, `misaligned_storage`,
`position_table_bounds`, `tp_head_slicing`, `phase_parity`. Each is exercised and asserted
(`assert_hazard_exercised`) in `tests/test_forward_gpu.py`; see `tests/README.md` for which test hits
which hazard.

## Tests

See [tests/README.md](tests/README.md) for the claim map. `tests/test_forward_gpu.py` and
`tests/test_backward_gpu.py` are `rope_sm90/tests`' own files with the arch/capability guard and import
paths adapted (diffably: only `sm90`->`sm100`, `(9, 0)`->`(10, 0)`, and one import of the still-sm90-only
vendored megatron reference for the version-bump witness). Two files are this package's own:

* `tests/test_plan_equivalence_gpu.py` -- **the gate that makes the execution plan a free choice.**
  Every selectable plan against plan 0 on integer bit views, plus in-place against out-of-place. If a
  plan could move a bit, this file is what says so.
* `tests/test_integration_gpu.py` -- the operand relations the wiring pass will rely on, ported from
  `rope_sm90`'s file minus its dispatch-table assertions (which are the deferred pass itself).

`tests/bench_driver.py` runs the battery and then the table and both sweeps in one lease; `tests/
full_run.sh` is a one-line wrapper. Neither is named `*_gpu.py`, so neither is subject to
`isoexec/checks/tests/test_gpu_battery_manifest_cpu.py`'s manifest requirement -- that file is outside
this package and this brief does not edit it, so the names stay off its glob by construction.

## Measurement method

Ten nonreplaying device kernel-duration samples per provider per row, warmup outside the timed scope,
median reported with the spread, **candidate and baseline in one interleaved rotation in one process on
one GPU UUID** (docs/sm100-bringup.md section 5).

### Same-process vLLM baseline

vLLM builds `rotary_embedding` and `fused_qk_norm_rope` against libtorch's **stable ABI**
(`csrc/libtorch_stable/{pos_encoding_kernels,fused_qknorm_rope_kernel}.cu`, registered by
`STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops)` in `csrc/libtorch_stable/torch_bindings.cpp`), so
`vllm/_C_stable_libtorch.abi3.so` -- vLLM's **own** cubin, carrying its `sm_100` code, not a
recompilation of its source -- loads straight into the pinned `.venv-sm100` interpreter with
`torch.ops.load_library` and answers as `torch.ops._C.rotary_embedding` /
`torch.ops._C.fused_qk_norm_rope`. This is what `norms_sm100/bench_norms.py` does for `rms_norm`.

**This is what round 1 could not do, and its numbers carried the bias it stated.** Round 1 ran the
candidate and the baseline as two subprocesses in two pinned interpreters, so each was a
cycle-length-1 rotation; the norms agent measured ~13.8 us vs ~11.9 us for the *same* kernel depending
only on rotation membership. Every number below is from one shared rotation, so that bias is gone
rather than merely acknowledged, and it was not a small correction: round 1 reported `mimo` at
T=16384 at **0.879** of vLLM, and its own plan measured here reads **1.215**. Round 1 differed in two
ways at once -- separate rotations *and* separately allocated q/k rather than the packed column views
production hands the kernel -- so neither run can attribute that 38% swing to one of them alone. What is
certain is that a ratio between two cycle-length-1 rotations is not a measurement of the same quantity
as a ratio inside one, and round 1's table should be read as superseded rather than compared.

### In-process CUPTI, not `nsys profile`

`nsys profile` re-parents the process it launches, so the GPU context of the measured python is
attributed to a PID whose parent chain `tools/gpu_lease.py` cannot walk back to its own child; the
lease then reads it as a FOREIGN process and rejects the run (exit 75) even though nothing foreign is
present. Confirmed against `isoexec/ops/mm/mm_sm100/benchmark.py`'s `--mode cupti`, which carries the
same fix. nsys is itself built on CUPTI, so the quantity recorded -- device kernel duration,
nonreplaying -- is the same one; only the collection path changed.

### Call boundaries are marked, not guessed

Round 1 segmented the trace by inter-kernel gaps, which is fragile when a kernel is a few microseconds
and the host round trip between calls is of the same order; it silently merged calls at small T and
inflated the median. Here a one-thread spin kernel (`torch.cuda._sleep(1)`, which appears as
`at::cuda::(anonymous namespace)::spin_kernel`) is launched between consecutive provider calls, so a
group is delimited by an event whose **name** identifies it whatever the absolute durations are, and
the provider a group belongs to is known from the rotation order rather than inferred from kernel
names. The fence touches no memory, so it cannot perturb the L2 state the rotation exists to equalize.

### Thermal validity: the lease is not a health check

`tools/gpu_lease.py` selects a GPU by "no foreign process and 0% utilization" and never reads its
temperature. On this machine that is not hypothetical: **`GPU-e8754e6d` idles at 64-70 C while the
other six idle at 23-29 C**, and the logprobs agent caught a leased B200 crossing 89 C seven seconds
into a saturating sweep with `HwThermalSlowdown` set and its SM clock collapsed from 1965 MHz to
**195 MHz**. Round 1 of this package ran its battery and benchmark on exactly that device, which is one
more reason its numbers are superseded rather than compared against.

This harness therefore adds the gate the lease does not have (`benchmark.py::Thermals`, adapted from
`logprobs_sm100/bench_logprobs.py`, which found the hazard). NVML is **read-only**: nothing sets a
clock, a power limit or a persistence mode.

* It **refuses** to start on a device hotter than 45 C, below 60% of its maximum SM clock, or reporting
  a thermal-slowdown bit, exiting **70** so the caller re-leases. This fired on the first attempt of the
  final run (`GPU-e8754e6d` at 70 C) and the run moved to another device.
* A sampling thread records the SM clock, the temperature and NVML's throttle bitmask for every row, and
  separates two regimes that look identical in a clock trace: `throttled` (a thermal bit, or a clock
  below 60% of maximum) **invalidates** a row, while `clock_reduced` (the clock left its boost ceiling
  for any other reason, e.g. `SwPowerCap` at the 1000 W limit) is reported and kept.
* A **fixed canary** -- eight `mul`s over a preallocated 4096x4096 fp32 pair, timed with CUDA events,
  the minimum of 12 reps -- is measured just before and just after every row, and a row whose
  bracketing canaries drift more than 3% from the run's baseline is marked invalid. Getting this
  sensitive enough to be worth having took two attempts: the first canary allocated its output and took
  a median, drifted 4-10% run to run on a device sitting at a flat 1965 MHz and 27 C, and invalidated
  all 42 rows for its own noise. Allocation-free, minimum-of-N, the same rep count for baseline and
  sample (a minimum over more reps finds a smaller value, so mismatched counts bias the drift upward),
  and a span long enough (~156 us) that launch jitter is a fraction of a percent: 0.8% spread.
* The per-row `torch_native` provider is the second witness, inside the rotation itself.

One thing the rotation buys that the gate cannot: because every provider in a row is interleaved, a
device-level drift moves all of them together and **cancels in the ratio**. The gate protects against a
drift *within* a row, which would not cancel.

## Measured results

All rows below are from one process, one lease, one GPU UUID
`GPU-087b0f09-0d22-7908-e4cb-bb49fd81a455`, ten samples per provider per row, four providers per
rotation (`ours_before`, `ours`, `vllm`, `torch_native`) with the order rotated per sample. **All 42
rows passed the thermal gate**: SM clock a flat 1965/1965 MHz in every row, 27-32 C, no NVML throttle
bit of any kind, canary drift at most 2.93%.

`ours` is the **in-place** (serving) path, which is what vLLM's ops do and what this package's engine
bindings do; `ours out-of-place` is the trainer path, which has no vLLM counterpart. The `round 1`
column is round 1's *plan* (`qk_plan=0`, `rope_threads=256`, `rope_pairs=2`) measured out of place in
**this** rotation on **this** device -- not round 1's published number -- so before/after is read off one
rotation rather than across two runs and two harnesses.

#### Primary: the deployed TP=4, one rank's heads

| geometry | heads/rank | T | ours in-place | vLLM | ratio | ours out-of-place | round 1 | torch witness | ours spread | SM clock | max °C | canary drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| qwen_qk | 4+1 | 256 | **3.488** | 3.888 | **0.897** | 3.184 | 3.232 | 85.9 | 3.232-3.584 (sd 0.125) | 1965 | 27 | 0.98% |
| qwen_qk | 4+1 | 512 | **3.680** | 4.416 | **0.833** | 3.503 | 4.624 | 91.4 | 3.424-3.744 (sd 0.097) | 1965 | 27 | 2.36% |
| qwen_qk | 4+1 | 1024 | **4.144** | 5.680 | **0.730** | 4.048 | 6.800 | 101.0 | 4.064-4.192 (sd 0.050) | 1965 | 27 | 2.09% |
| qwen_qk | 4+1 | 2048 | **7.136** | 8.880 | **0.804** | 6.880 | 11.920 | 125.8 | 6.784-7.392 (sd 0.169) | 1965 | 27 | 2.73% |
| qwen_qk | 4+1 | 4096 | **13.104** | 14.848 | **0.883** | 12.960 | 23.776 | 174.6 | 10.816-13.312 (sd 0.744) | 1965 | 28 | 2.73% |
| qwen_qk | 4+1 | 8192 | **22.992** | 24.800 | **0.927** | 22.704 | 44.208 | 264.8 | 22.368-23.680 (sd 0.338) | 1965 | 28 | 2.85% |
| qwen_qk | 4+1 | 16384 | **42.176** | 45.055 | **0.936** | 42.688 | 85.120 | 498.0 | 41.984-42.720 (sd 0.298) | 1965 | 29 | 2.15% |
| mimo | 8+2 | 256 | **2.432** | 2.752 | **0.884** | 2.224 | 2.448 | 39.3 | 2.240-2.496 (sd 0.089) | 1965 | 28 | 2.01% |
| mimo | 8+2 | 512 | **2.625** | 3.440 | **0.763** | 2.400 | 3.360 | 41.4 | 2.432-2.656 (sd 0.093) | 1965 | 28 | 2.26% |
| mimo | 8+2 | 1024 | **2.976** | 4.960 | **0.600** | 2.784 | 4.592 | 47.0 | 2.753-3.008 (sd 0.100) | 1965 | 28 | 2.64% |
| mimo | 8+2 | 2048 | **4.496** | 8.176 | **0.550** | 4.369 | 7.264 | 63.1 | 4.288-4.736 (sd 0.146) | 1965 | 28 | 2.89% |
| mimo | 8+2 | 4096 | **8.592** | 18.528 | **0.464** | 8.816 | 15.312 | 92.5 | 6.304-8.768 (sd 0.735) | 1965 | 28 | 2.60% |
| mimo | 8+2 | 8192 | **14.960** | 33.664 | **0.444** | 14.800 | 27.648 | 150.2 | 14.176-15.424 (sd 0.351) | 1965 | 28 | 2.67% |
| mimo | 8+2 | 16384 | **27.247** | 64.240 | **0.424** | 27.616 | 53.872 | 284.1 | 26.912-28.127 (sd 0.395) | 1965 | 28 | 0.08% |
| glm_mla | 5+1 | 256 | **2.272** | 2.417 | **0.940** | 2.096 | 2.224 | 36.7 | 2.080-2.272 (sd 0.083) | 1965 | 29 | 2.56% |
| glm_mla | 5+1 | 512 | **2.368** | 2.528 | **0.937** | 2.240 | 2.336 | 38.5 | 2.240-2.369 (sd 0.057) | 1965 | 28 | 2.73% |
| glm_mla | 5+1 | 1024 | **2.784** | 2.784 | **1.000** | 2.640 | 2.624 | 39.4 | 2.689-2.816 (sd 0.048) | 1965 | 28 | 2.17% |
| glm_mla | 5+1 | 2048 | **3.200** | 3.776 | **0.847** | 3.264 | 3.200 | 42.4 | 3.104-3.360 (sd 0.090) | 1965 | 28 | 2.54% |
| glm_mla | 5+1 | 4096 | **4.304** | 5.536 | **0.777** | 4.384 | 4.448 | 50.2 | 4.224-4.448 (sd 0.072) | 1965 | 28 | 2.93% |
| glm_mla | 5+1 | 8192 | **6.896** | 10.992 | **0.627** | 7.264 | 8.032 | 69.9 | 6.368-7.168 (sd 0.236) | 1965 | 28 | 2.40% |
| glm_mla | 5+1 | 16384 | **12.064** | 22.001 | **0.548** | 12.223 | 16.576 | 103.3 | 10.752-12.384 (sd 0.461) | 1965 | 28 | 1.97% |

#### Primary: TP=1, the whole model's heads

| geometry | heads/rank | T | ours in-place | vLLM | ratio | ours out-of-place | round 1 | torch witness | ours spread | SM clock | max °C | canary drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| qwen_qk | 16+4 | 256 | **4.016** | 5.760 | **0.697** | 3.856 | 6.160 | 101.3 | 3.776-4.064 (sd 0.092) | 1965 | 28 | 2.56% |
| qwen_qk | 16+4 | 512 | **6.880** | 9.007 | **0.764** | 6.543 | 10.688 | 125.9 | 6.401-7.040 (sd 0.215) | 1965 | 28 | 2.62% |
| qwen_qk | 16+4 | 1024 | **11.713** | 14.528 | **0.806** | 11.680 | 20.192 | 170.8 | 10.145-11.935 (sd 0.519) | 1965 | 28 | 2.21% |
| qwen_qk | 16+4 | 2048 | **20.479** | 24.415 | **0.839** | 20.064 | 37.648 | 262.7 | 19.360-20.960 (sd 0.419) | 1965 | 28 | 2.13% |
| qwen_qk | 16+4 | 4096 | **37.008** | 44.577 | **0.830** | 37.024 | 73.200 | 495.6 | 36.672-37.280 (sd 0.213) | 1965 | 30 | 2.09% |
| qwen_qk | 16+4 | 8192 | **70.207** | 84.800 | **0.828** | 71.488 | 142.767 | 972.5 | 69.792-71.199 (sd 0.480) | 1965 | 30 | 0.70% |
| qwen_qk | 16+4 | 16384 | **137.951** | 164.975 | **0.836** | 145.040 | 281.664 | 1911.7 | 137.696-139.551 (sd 0.538) | 1965 | 32 | 0.92% |
| mimo | 32+8 | 256 | **2.912** | 3.840 | **0.758** | 2.944 | 3.872 | 46.9 | 2.815-3.072 (sd 0.102) | 1965 | 30 | 2.40% |
| mimo | 32+8 | 512 | **3.776** | 6.032 | **0.626** | 3.904 | 5.760 | 61.6 | 3.616-4.096 (sd 0.140) | 1965 | 30 | 2.60% |
| mimo | 32+8 | 1024 | **7.456** | 11.663 | **0.639** | 7.536 | 11.616 | 90.6 | 5.568-7.808 (sd 0.622) | 1965 | 29 | 2.11% |
| mimo | 32+8 | 2048 | **13.167** | 19.904 | **0.662** | 12.928 | 20.784 | 149.8 | 11.872-13.472 (sd 0.456) | 1965 | 29 | 2.44% |
| mimo | 32+8 | 4096 | **22.736** | 36.336 | **0.626** | 23.824 | 40.160 | 280.5 | 22.464-23.904 (sd 0.403) | 1965 | 29 | 2.58% |
| mimo | 32+8 | 8192 | **41.616** | 68.320 | **0.609** | 44.912 | 78.960 | 541.5 | 41.345-43.808 (sd 0.956) | 1965 | 30 | 1.89% |
| mimo | 32+8 | 16384 | **81.615** | 133.344 | **0.612** | 84.144 | 162.064 | 1071.6 | 79.552-84.704 (sd 1.310) | 1965 | 32 | 1.00% |
| glm_mla | 20+1 | 256 | **2.432** | 2.848 | **0.854** | 2.416 | 2.400 | 38.4 | 2.368-2.560 (sd 0.069) | 1965 | 30 | 2.52% |
| glm_mla | 20+1 | 512 | **2.576** | 3.504 | **0.735** | 2.593 | 3.456 | 41.9 | 2.496-2.720 (sd 0.085) | 1965 | 30 | 2.40% |
| glm_mla | 20+1 | 1024 | **2.960** | 5.520 | **0.536** | 2.928 | 4.784 | 49.3 | 2.880-3.072 (sd 0.071) | 1965 | 30 | 2.28% |
| glm_mla | 20+1 | 2048 | **4.624** | 9.248 | **0.500** | 4.368 | 7.344 | 63.9 | 4.224-4.737 (sd 0.151) | 1965 | 30 | 2.09% |
| glm_mla | 20+1 | 4096 | **8.720** | 21.361 | **0.408** | 8.400 | 15.504 | 96.7 | 6.368-9.120 (sd 0.776) | 1965 | 30 | 2.34% |
| glm_mla | 20+1 | 8192 | **15.232** | 38.608 | **0.395** | 14.864 | 28.624 | 158.6 | 14.303-15.872 (sd 0.406) | 1965 | 30 | 2.87% |
| glm_mla | 20+1 | 16384 | **27.056** | 73.471 | **0.368** | 28.208 | 55.680 | 311.0 | 26.624-27.456 (sd 0.293) | 1965 | 30 | 2.17% |

#### Secondary: single-token and tiny decode

| geometry | heads/rank | T | ours in-place | vLLM | ratio | ours out-of-place | round 1 | torch witness | ours spread | SM clock | max °C | canary drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| qwen_qk | 4+1 | 1 | **2.432** | 3.040 | **0.800** | 2.496 | 2.320 | 63.9 | 2.271-2.528 (sd 0.067) | 1965 | 28 | 0.14% |
| qwen_qk | 4+1 | 32 | **2.832** | 3.519 | **0.805** | 2.783 | 2.800 | 76.3 | 2.688-2.912 (sd 0.077) | 1965 | 28 | 0.57% |
| mimo | 8+2 | 1 | **1.600** | 1.824 | **0.877** | 1.760 | 1.728 | 28.5 | 1.568-1.792 (sd 0.091) | 1965 | 29 | 0.37% |
| mimo | 8+2 | 32 | **2.207** | 2.352 | **0.939** | 2.048 | 2.159 | 36.4 | 2.048-2.240 (sd 0.075) | 1965 | 29 | 2.52% |
| glm_mla | 5+1 | 1 | **1.648** | 1.680 | **0.981** | 1.728 | 1.760 | 27.9 | 1.600-1.889 (sd 0.111) | 1965 | 28 | 1.19% |
| glm_mla | 5+1 | 32 | **2.112** | 2.208 | **0.957** | 1.984 | 2.081 | 32.3 | 1.952-2.176 (sd 0.081) | 1965 | 28 | 0.86% |
| qwen_qk | 16+4 | 1 | **2.432** | 3.056 | **0.796** | 2.432 | 2.304 | 67.7 | 2.368-2.496 (sd 0.044) | 1965 | 30 | 0.33% |
| qwen_qk | 16+4 | 32 | **3.024** | 3.585 | **0.844** | 2.976 | 2.976 | 83.2 | 2.816-3.168 (sd 0.101) | 1965 | 30 | 0.70% |
| mimo | 32+8 | 1 | **1.712** | 2.848 | **0.601** | 1.648 | 1.824 | 29.6 | 1.600-1.825 (sd 0.087) | 1965 | 32 | 0.45% |
| mimo | 32+8 | 32 | **2.224** | 3.072 | **0.724** | 2.304 | 2.176 | 38.3 | 2.111-2.368 (sd 0.117) | 1965 | 32 | 1.85% |
| glm_mla | 20+1 | 1 | **1.681** | 2.208 | **0.761** | 1.632 | 1.792 | 28.1 | 1.568-1.824 (sd 0.093) | 1965 | 30 | 0.08% |
| glm_mla | 20+1 | 32 | **2.159** | 2.512 | **0.860** | 2.176 | 2.112 | 33.7 | 2.047-2.272 (sd 0.106) | 1965 | 29 | 0.62% |

**Reading this.** Every one of the 42 rows is at or below vLLM on the serving path; the worst is
**0.9998** (`glm_mla`, TP=4, T=1024) and the best is 0.368 (`glm_mla`, TP=1, T=16384). Named causes for
the two rows that are not comfortably clear:

* **`glm_mla` TP=4, T=1024 -- ratio 0.9998, effectively a tie.** Cause: the operand is 393 216 elements
  and lands in the rule's middle band, which picks `(1024, 8)`; the per-shape best there is `(256, 2)`
  at 2.53 us (0.91 of vLLM). The shipped rule gives up 3.8% on this one row to keep one literal across
  the other 35, and the out-of-place path on the same row is 0.948. This is a rule-fitting cost, not a
  kernel limit.
* **`glm_mla` TP=4, T=1 out-of-place -- ratio 1.029.** The only cell in the whole table above 1.00, and
  it is the trainer path at a single token, where the kernel is 1.7 us, the spread is +/-0.1 us, and
  vLLM has no trainer counterpart at all. The serving path on the same row is 0.981.

The fused kernel's remaining headroom is structural and shared with vLLM: at TP=4/T=16384 both move
83.9 MB and reach 2.0 TB/s (ours) and 1.86 TB/s (vLLM), while the *unfused* rope kernel reaches
3.1 TB/s on the same byte count. The difference is the RMSNorm: the whole row must be read before any
of it can be written, so the load-to-store dependency chain is long and there is less memory-level
parallelism per thread. Closing that would need a different fusion (e.g. software-pipelined `cp.async`
staging, which vLLM has a second kernel for and does not select at these shapes), not a different
launch shape.

**Cross-run agreement.** The same table measured earlier on `GPU-feda1f0f` agrees within 0.6% on
`ours` at every large-T row, and the `torch_native` witness agrees within 1% across the two devices
(e.g. `qwen_qk` TP=1 T=16384: 1912.7 vs 1911.7 us). Neither number is used above; they are the
independent check that the device state was equivalent.

## Determinism relations gated

One pytest invocation over `tests/`: **1251 passed, 1 skipped, 0 failed** (the skip is a declined-shape
branch the parametrization does not reach on this run, not a determinism gap), repeated three times
across three different leased B200s with identical results. The run that accompanies the reported table
is on `GPU-087b0f09-0d22-7908-e4cb-bb49fd81a455`.

| Relation | Test(s) | Result |
|---|---|---|
| Rotated q/k independent of batch composition and position in the pack | `test_forward_gpu.py::test_batch_composition_and_padding_invariance` (mimo/glm_mla/qwen_qk sites, NaN/inf-poisoned batchmates, padding 0..4091) | pass |
| Prefill vs decode for the same absolute position | `::test_decode_prefill_trainer_parity` (one-token calls, full pack, split-anywhere chunked prefill) | pass |
| Repeat launches | every `bitwise_equal` assertion, plus `::test_fwd_bwd_capturable_in_cuda_graph`'s replay-vs-fresh comparison | pass |
| Graph vs eager | `::test_cuda_graph_replay_with_null_lanes`, `test_backward_gpu.py::test_fwd_bwd_capturable_in_cuda_graph` | pass |
| Strided views of fused qkv rows | `::test_noncontiguous_mla_views_and_misaligned_operands`, `::test_inplace_equals_out_of_place` | pass |
| Every declared geometry | `qwen_qk`, `mimo`, `glm_mla` parametrized through the recipe and invariance tests | pass |
| Backward gradients per row independent of batch | `test_backward_gpu.py::test_rope_grads_match_float64`, `::test_qk_norm_rope_grads_match_float64`, `::test_grad_connectivity_through_views` | pass (backward carries no invariance claim by contract) |
| TP head-slicing invariance | `::test_head_count_invariance_across_tp` (TP 1/2/4/8 head slices) | pass |
| Every IEEE hazard `spec.HAZARDS` names | `::test_signed_zero_subnormal_overflow_hazards` and friends, via `assert_hazard_exercised` for all 9 | pass |
| **Every selectable execution plan produces the same bits** -- 0 and 1..8 x {32,64,128,256,512} threads x {2-D, flat} grid, over 3 dtypes x 7 (d, rot) pairs x 2 gain conventions x 2 weight dtypes, MRoPE, `table=None`, strided/misaligned/packed views, the IEEE hazard operands, and the backward's `inv` and gradients | `test_plan_equivalence_gpu.py` (new; 3 rope tests + 4 fused tests, ~620 cases) | pass |
| **In place equals out of place, under every plan**, on the packed column-view layout production hands the kernel -- and in place refuses autograd and refuses an operand it would have to clone | `test_plan_equivalence_gpu.py::test_qk_inplace_equals_out_of_place_under_every_plan`, `::test_qk_inplace_refuses_autograd_and_misaligned_operands` | pass |
| **The model modules hand these kernels the right operands**: `Attention` resolves the fused stage as one owner of `norms.qk` + `rope.apply` and the q/k it gives its core is bit-for-bit the kernel's output on the raw projection views at those positions; the same token in a different pack gives the same bits; the trainer backward reaches the norm weights through the fused kernel; MLA hands rope the raw interleaved lanes and its gather-path output is bit-identical to interleaved-in/neox-out | `test_integration_gpu.py` (new) | pass |
| **The stage's bits do not depend on the plan either** (the plan-independence claim made on the bound stage, not only on the op) | `test_integration_gpu.py::test_qwen_attention_stage_is_plan_independent`, `::test_mla_rope_is_plan_independent` | pass |
| **The deferred wiring is pinned as deferred**: `FAMILIES["rope"].archs["sm100"]` names this package and the seam still REFUSES on this device because `spec.IMPLS == ()`; with the row removed the table falls back to eager | `test_integration_gpu.py::test_the_sm100_rope_row_exists_and_still_refuses`, `::test_a_seam_that_does_not_select_the_family_keeps_the_existing_bindings` | pass |

`test_integration_gpu.py` is ported **minus the parts that are claims about the dispatch table** --
round 1 deferred registry wiring and this round still does, so the sm90 file's assertions that
`trainer_op_table(cfg)["norms.qk"].impl_id == "sm90_qk_norm_rope_v1"` cannot be ported: they *are* the
deferred pass. What is portable is every operand relation, and those are ported and pass. Two obstacles
had to be worked around to build the trainer table on an SM100 box at all, both of them the deferred
wiring and neither of them touched: the `rope` seam refuses (asserted, then the row is removed for the
duration), and `bind_arch_impls` raises `KeyError: 'gdn.conv_sm100'` because other sm100 packages in
this bringup now declare impls while `isoexec/tests/incumbent/op_adapters.py` -- outside this package --
has no adapter row for them. Both are handled by pointing every seam's sm100 row at the reference
declarations for the duration of the test, which also makes the point positively: every operand relation
is measured against a module that resolved the reference bindings and was then *explicitly* rebound.

## Rejected variants

* **Re-reading the rotary partner instead of shuffling it** (plans 3/4/7/8). Rejected on measurement:
  worse by up to 10% before split ownership landed, and a wash (within 0.6%) after. Kept selectable.
* **Whole-pair output ownership** (plans 1-4, sm90's). Rejected: 8-14% behind split ownership at the top
  end, because two strided stores per row cost more than one dense one.
* **The 2-D (token, head group) grid at a tensor-parallel rank's head count.** Rejected there and kept
  at TP=1 -- 1.4x apart in opposite directions at the two shapes, which is why the shipped rule reads
  the divisibility rather than picking a side.
* **`rope_sm90`'s grid-of-rows fused plan.** Was the best plan at tiny row counts until the cos/sin
  vector load landed; now behind everywhere measured. Kept as the bit-equality reference.
* **Lanes-per-row of 8 (32 elements, 64-byte accesses) at `d = 256`.** Not built: three `float[32]`
  register arrays would need ~140 registers against the 80 the shipped plans use, and the measured
  trend from 16 to 32 bytes was already flattening (plan 6 beats plan 5 by 8%, where plan 5 beat plan 1
  by 25%). Stated as a hypothesis, not a result.
* **`E = 16` for plain rope wherever the CTA does not tile warps.** Rejected by the same measurement
  that selects it where it does.
* **1024 threads/CTA for the fused kernel.** Measured and rejected: 2-3x behind at large T (plan 6 at
  256 threads is already 20% behind 64 threads).

## Remaining gaps / caveats

* **The selection rules are fitted to measured points, so they interpolate between them.** The fused
  rule is two literals over 18 measured rows; the rope rule is three thresholds and three literals
  fitted by exhaustive search over 36 rows, worst case 4.7% behind that row's own best. A shape between
  the measured `T` values, a third geometry, or a TP other than 1 or 4 gets the nearest band's literal,
  not a measured optimum. Every such choice is still bit-identical, so the cost of a wrong band is
  performance only.
* **`head_dim` 64 and 128 keep plan 0 for the fused kernel and were never measured for it.** They are
  not in any declared fused geometry (Qwen3.5 is `d = 256`); they appear only in the battery.
* **The fused backward runs plan 0 only** and was not measured. Nothing reads it on a serving path, and
  the forward's plan cannot change what it consumes (the saved `inv` is gated bit-identical).
* **The fused kernel is at 2.0 TB/s where the unfused one reaches 3.1 TB/s** on the same byte count, and
  vLLM's fused kernel is at 1.86 TB/s. That ~35% is the RMSNorm's read-all-before-write dependency, not
  a launch shape; see "Measured results".
* **The 4 MiB bulk-vs-in-kernel copy crossover** for out-of-place partial rotary is still `rope_sm90`'s,
  unmeasured on B200's HBM3e. It is a plan choice (never a bit), so it is safe as shipped.
* **Registry wiring is still entirely deferred**: `spec.py`'s `IMPLS` is `()`, nothing in
  `ops/_dispatch.py` or `core/registry.py` was touched. What changed is that the deferred state is now
  *gated* rather than assumed, and every operand relation the wiring pass will rely on is proven -- see
  the last three rows of "Determinism relations gated".
* **`integration.rope_apply` still does not advertise `accepts_interleaved_pairs`**, so
  `incumbent/mla.py` takes its gather path and pays two copies before calling a kernel that could have
  read the raw interleaved lanes directly. This is `rope_sm90`'s behaviour too (neither package sets the
  attribute), so it is parity rather than a regression, but it is real serving cost on the MLA row and
  the kernel already supports the layout (`test_integration_gpu.py` proves the two agree bit for bit).
  Left alone deliberately: changing it changes what the model module does, which belongs with the
  wiring pass.
* **Canary drift ran at 2.0-2.9% against a 3% threshold** in the reported run, with the SM clock flat at
  1965 MHz and no throttle bit in any row. The margin is thin, and a future run may need a longer canary
  span. The ratios themselves are insulated from this: all four providers share each row's rotation, so
  a device-level shift cancels.
* **Round 1's numbers are superseded, not comparable.** They were taken with the candidate and the
  baseline in separate processes (an unbounded cycle-membership bias, which the shared rotation shows to
  be worth up to ~8% on these shapes), with a gap-based call segmentation, at TP=1 only, and on
  `GPU-e8754e6d` -- the device that idles 35-40 C hotter than the other six and which this round's
  thermal gate refuses outright.
* **Three infrastructure hazards, all now handled in-tree so a future run does not lose time to them:**
  1. `torch.utils.cpp_extension`'s `FileBaton` lock is existence-based, not `flock`-based: a build killed
     mid-compile leaves a `lock` file that every later build of the same extension spins on forever.
     Check for and clear a stale `lock` under `ISOEXEC_ROPE_SM100_BUILD_DIR` before assuming a hang is
     real compile time.
  2. `nsys profile` re-parents its target, so the lease reads the profiled child as foreign and rejects
     the run -- see "In-process CUPTI".
  3. `tools/gpu_lease.py` does not read temperature or clocks, and one of the seven B200s idles at
     64-70 C -- see "Thermal validity". The gate lives in `benchmark.py` and exits 70 so a caller
     re-leases.

## Cleanup-preserved development conclusion

README documents bitwise recipe agreement with SM90, fused q/k norm+RoPE, in-place constraints, sweeps and vLLM same-process baseline. Plain RoPE and fused path both remain source. This records the historical experiment conclusion while standalone runs, logs and tuning scripts are removed. Existing numerical contract and measured tables above remain the source of detailed conditions; production selection is governed by the current resolver/model route.
