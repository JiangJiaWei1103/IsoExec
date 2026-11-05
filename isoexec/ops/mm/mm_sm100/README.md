> Current PR scope and support limits: [SM100 counterparts](../../../../docs/sm100-counterparts.md). Measurements and removed tuning controls below are development history, not fresh validation of this PR.

# `mm_sm100` — deterministic dense GEMM on Blackwell (SM100)

`C[M,N] = A[M,K] @ B[N,K].T`, row-major BF16 in and out, FP32 accumulation, `alpha=1`,
`beta=0`. Both operands are K-major, which is the only layout `tcgen05` admits here, so the
mm family's convention (callers pass `b = W.t()`, a `[K,N]` view with unit stride on K) reaches
the kernel with no transpose and no copy.

This package is the sm100 half of `mm`. The sm90 providers — the vendored batch-invariant Triton
persistent matmul and the pinned non-split-K cuBLASLt algorithm — are **different recipes** under
different impl ids and are never renamed. On sm100 split-K stays enabled for decode, which is
what makes this a new recipe rather than a port: `tcgen05`'s accumulation and a K split both
change the bits by design.

---

## 1. The numerical contract

**Recipe version `sm100_tcgen05_segtree_v1`.** It names the *program*: the K consumption order, the
segment and merge structure, the accumulator precision and the rounding points — everything that is
the same for every weight. Which `S` each weight gets is not in it: that is the segment table,
versioned separately as `segments.POLICY_VERSION` and identified by `segments.table_digest()`. Both
are part of the bind-time comparison. An arithmetic change moves the recipe string; a table change
moves the policy version and the digest.

### 1.1 What is fixed

| | |
|---|---|
| **K order** | Ascending K, one `tcgen05.mma.kind::f16` per 16 elements of K, every instruction accumulating into the same FP32 tensor-memory accumulator. One accumulation history per output element. |
| **Accumulator** | FP32 in tensor memory. Never spilled, never read back at lower precision, no `tf32` substitution — the instruction descriptor is built with `bf16, bf16, float`. |
| **Segment size** | `segment_k = K / S`, with `S = S(K, N, dtype)` published per weight in [`segments.json`](segments.json). It never reads M, the token count, the phase, the grid, the CTA count, the number of segments a CTA happens to own, or the live SM count. |
| **Segment start** | Every segment starts from zero: the first UMMA of a segment is issued with the accumulate predicate clear (`(j > 0 \|\| kk > 0) ? 1u : 0u`). |
| **Merge** | One declared tree: the **balanced adjacent-pair tree** over the segment index — level 0 pairs `(0,1)`, `(2,3)`, …, an unpaired node is carried verbatim, the rule is applied again to the level's output. The same tree the MLA sm90 combine uses. Every partial is FP32. |
| **Rounding** | Exactly one: the FP32 tree root to BF16, round-to-nearest-even (`__float22bfloat162_rn`). Segments are never rounded to BF16. |
| **Atomics** | No FP atomic at any fan-in, not even two. The in-kernel fold (§2.9) uses one **integer** atomic per output tile, and it is an arrival *count*: it never holds a partial sum, it decides only which CTA evaluates the tree, and the tree is evaluated in segment-index order whoever evaluates it. |
| **Padding** | **No K is ever padded**: a weight whose K the segment alignment cannot express is declined (§1.4), so nothing adds a zero into a reduction. In M and N the tile may exceed the problem, and that is not a reduction: the TMA maps carry the true M, N and K, out-of-bounds stores are dropped, and every real output row's accumulation history is untouched by whatever the phantom rows above it compute — because `tcgen05.mma` computes each accumulator row from its own A row alone, so **what a row past M holds is free**. Three mechanisms exploit that and the contract does not distinguish them: the TMA zero-fills a box taller than M (§2.6), the prologue zeroes the rows the box does not cover, and the aliased-A families let rows `8..kBlockM` read *real* data from row `r % 8` (§2.10). None of the three can reach a real row. |
| **Toolchain** | `-gencode=arch=compute_100a,code=sm_100a`, `--fmad=false`, `--ftz=false` (`build_cache.NUMERICS_FLAGS`), CUTLASS identity + flags + source bytes folded into one digest by `_extension.profile_digest()`. `--fmad=false` is why the leaf, the on-chip merge, the combine kernel and the in-kernel fold cannot contract differently. |
| **Tile, pipeline, grid** | **Free.** Tile shape, K block, pipeline depth, warp roles, TMEM placement, **how many CTAs the UMMA spans** (`cta_group::1` or `::2`), raster order, persistent grid width, the A-fetch height, **whether a CTA whose A tile is wholly past M fetches A at all**, which CTA owns which segment and **where the tree's upper levels are evaluated** (on chip, a second kernel, or the last CTA to arrive) are all ownership and scheduling; the battery proves the bits do not read any of them. |

`merge_tree` in [`csrc/mm_sm100_merge.cuh`](csrc/mm_sm100_merge.cuh) **is** the definition — one
compile-time-unrolled level per recursion, and the only implementation. The epilogue's on-chip
merge, the combine kernel and the host reference all call it, so "the same tree" is a property of
the source and not of a comment.

### 1.2 Why every legal execution plan gives the same bits

The balanced adjacent-pair tree over `[0, S)` with `S` a power of two decomposes exactly into the
tree over its aligned subranges:

```
tree[0,8) = tree[0,4) + tree[4,8)       tree[0,4) = tree[0,2) + tree[2,4)
```

So a CTA may own any aligned run of `spc` segments, evaluate that subtree on chip, and publish
its FP32 root; a combine kernel then evaluates the remaining `log2(S/spc)` levels. Since every
segment's own chain is the same ascending 16-wide UMMA chain whatever tile shape runs it (every
configuration's mainloop K block divides `SEGMENT_ALIGN = 256`), the bits are a function of
`(A, B, K, N, dtype)` alone.

That is what makes the two production plans one program:

| Plan | Who owns what | Where the tree lives | Workspace |
|---|---|---|---|
| **cut tree, combine kernel** (`spc = 1`, `groups = S`) | one CTA per segment | FP32 partials in global memory, folded by a separate combine kernel | `S·M·N` floats |
| **cut tree, in-kernel fold** (`spc = 1`, `groups = S`) | one CTA per segment | FP32 partials in global memory, folded by the **last CTA to arrive** at the output tile, in segment-index order, in the same launch (§2.9) | `S·M·N` floats + one int per tile |
| **whole tree** (`spc = S`, `groups = 1`) | one CTA per output tile | tensor memory → registers, inside the epilogue | none |
| intermediate (`1 < spc < S`) | one CTA per aligned run of segments | the subtree on chip, the top `log2(S/spc)` levels by either device evaluator | `(S/spc)·M·N` floats |

`spc` is an execution choice, not arithmetic: any `spc` dividing `S` is legal, and so is which of
the two device evaluators finishes the tree; the battery runs all of them at every M. **Measured,
the whole-tree plan wins everywhere** — at `M = 32, N = 1152` it is 5.41 µs against the cut tree's
6.98 µs with a combine kernel and 8.93 µs with the in-kernel fold, *even though* the cut plan
busies 72 of 74 cluster slots and the whole tree only 18. §4.6 has the table. Removing the second
launch was supposed to close that gap and does not: the fold's work for one tile is done by one CTA
serially where the combine kernel spreads it over a whole launch. So production selects the whole
tree, and both cut forms stay compiled, selectable and gated.

### 1.3 The segment table

`S` is a pure function of `(K, N, dtype)` and the policy constants in
[`segments.py`](segments.py), and the rule is what measurement left standing:

> **Split a weight exactly when a decode-shaped launch leaves enough of the machine idle that the
> split lands in cluster slots already standing empty.** Formally `S` is the largest legal split
> with `decode_clusters(N) · S ≤ 74`, where `decode_clusters(N) = ceil(N/64)` is the output-tile
> count of a decode-shaped launch and 74 is the B200's cluster-slot count (148 SMs / 2 CTAs per
> pair). Legal splits are powers of two with `K % (S·256) == 0` and `K/S ≥ 512`, capped at 2.

Policy version 2. Version 1 used a wave-utilisation cost model that assumed a split multiplies a
launch's work items. That is true only of the **cut** tree (one CTA per segment); production
evaluates the whole tree on chip, where the cluster count is *identical* to the unsplit launch, so
the split is neither a gain nor a loss at decode — which is exactly what the screen measured
(`N=1152`: 0.625 / 0.623 / 0.623 at `M=1` for `S=1/2/4`). What remains is the prefill side, and
there `S=2` is free on the rows the rule selects and `S=4` costs 3–5 %. Hence the cap and the rule.

The cap at 2 is a **policy** decision, not a kernel limit: the leaf compiles 4 and 8 segments on
chip and the combine kernel compiles 8 subtree roots, and the battery gates the relations at every
one of them, so raising it is a measurement rather than a re-verification.

**The measurement that used to argue against this rule has been run out, and it now argues for it.**
§4.6 measured a cut tree 11.2 % faster than the published plan at `M=1` on `(K=14336, N=5120)`, which
§7 gap 1 carried as the largest open gain. §4.11 has since run gap 1's whole 24-probe set on all four
rows the replacement rule flips: the split is **4–12 % slower at decode** on three of them, the fourth
is a tie, and the 11.2 % itself is gone because §2.10's aliased A took the published plan on that row
from 41.5 µs to 30.9 — so the same cut tree is now 19 % *worse* than the plan it was supposed to beat.
**Policy version 2 stands on measurement, not on the absence of it.**

`segments.json` carries **83 rows** (round 5, §4.21: the 62 rows of round 4 — every bf16 dense
weight the Qwen models present at TP ∈ {1,2,4,8}, plus the TileFoundry foundation matrix — and 21
additive GLM-4.7-Flash / MiMo-7B / 9B row-parallel rows from `segments.AXIS_SITES`; 22 split
(`S=2`), 61 unsplit), and a digest over `(policy_version, rows)`. Both sides of a deployment compare that
digest; it moves if and only if some weight's `S` moves. A CPU test asserts every published row
still equals the policy. Table digest **`98452305060f4ff857ae9904`** (round 4: `c034b3598c92ca060ea35c9d`, which the 62
round-4 rows still reproduce exactly — asserted in `test_contract_cpu.py`), policy version 2.

| K | N | S | segment_k | decode tiles | why |
|---:|---:|---:|---:|---:|---|
| 2048 | 1152 | **2** | 1024 | 18 | 18·2 = 36 of 74 slots: the split is free parallelism |
| 2048 | 1024 | **2** | 1024 | 16 | 32 of 74 |
| 2048 | 2048 | **2** | 1024 | 32 | 64 of 74 |
| 4096 | 4096 | 1 | 4096 | 64 | 64·2 = 128 > 74: the split would force a second wave |
| 5120 | 14336 | 1 | 5120 | 224 | 3.03 waves already |
| 2048 | 9216 | 1 | 2048 | 144 | 144 of 148 slots — full |
| 14336 | 5120 | 1 | 14336 | 80 | 80·2 = 160 > 74 |
| 2048 | 12352 | 1 | 2048 | 193 | 2.6 waves |

### 1.4 What this package declines

Declining is deliberate: a shape it cannot express exactly falls through to the incumbent
provider rather than being served by a padded reduction or a second recipe.

* `K % 256 != 0` — a padded K is a different program. (No census weight has one; the legacy
  `(64, 2048)` row-parallel width does.)
* `N < 64` or odd `N` — narrower than one 128-byte store subtile, or not pairable for the single
  BF16 rounding.
* anything but BF16 in and BF16 out (the fp32 routers, fp16).
* a fused bias, a non-unit innermost stride, a non-contiguous row pitch, 3-D (`bmm`).
* a device whose SM count is not 148: the policy reads it as a deployment-fixed axis, so a
  different one would mean a different `S`. `ops.require_sm100()` refuses rather than serving.

---

### 1.5 `general/`: the layouts and shapes §1.4 declines (round 7)

`general/` (`csrc/gen.cu`, `ops.py`, own extension `isoexec_mmgen_sm100_cuda`) exposes additional BF16 `mm`/`bmm` programs for direct callers. The production `nn` binding and optional `install_mm_sm100` wrapper serve only their recorded segment-tree recipe and refuse unsupported shapes or bias; they do not substitute the general kernels. Two additional programs are described below:

| recipe | when | program |
|---|---|---|
| `sm100_tcgen05_chain_v1` | both operands K-major (forward `x @ W.t()` with K % 256 != 0 such as K = 128, N < 64 such as 32, weights absent from the segment table, every `bmm`) | one ascending chain of 16-wide `tcgen05.mma.kind::f16` steps from a zeroed FP32 accumulator, one RNE rounding (or the FP32 root for `bmm(..., out_dtype=float32)`). No split: invariant in M, N, batch, tile. Bit-identical to cuBLAS's unsplit kernel (measured on every audited shape). |
| `sm100_tcgen05_ksegtree_v1` | either operand MN-major: dgrad `dY @ W` (B MN-major), wgrad `dY.t() @ X` (both MN-major) | K cut into `S = split_for(K)` fixed segments of `ceil(K/64/S)` atoms (largest power of two <= 16 with `K/S >= 8192`), each one chain as above, merged in FP32 by the balanced adjacent-pair tree, one rounding. S reads K and the layout only: run-to-run deterministic and row-invariant; for wgrad K is the token count (allowed by the backward rule). |

MN-major operands are read in place (128B-swizzled MN-major UMMA descriptors, LBO = 8 KB between 64-element
atoms, SBO = 1 KB, 2 KB per 16-K step); no transpose copy. Tile width (32/64/128/256), CTA pairing
(`cta_group::1` or `::2`, M = 256), persistent grid and raster are ownership; `tests/test_general_gpu.py`
compares them bitwise, checks the split against the host fold of its own segment chains, and FP64
accuracy. `K % 64 == 0` and 16-byte-aligned strides are required (else declined). The general kernels expose BF16 matrix and batch-matrix multiplication entry points.

Kernel time vs cuBLAS on the audited shapes (T = 1024, B200): wgrad 0.99-1.07x on the large shapes
(lm_head 154880x4096x1024: 850 vs 807 us; Triton 8546), dgrad 0.98-1.18x (lm_head 1024x4096x154880,
S = 16: 916 vs 874 us; Triton 5726), bmm 0.96-1.09x (fp32-root DSA backward bmm up to 1.24x), small
shapes (< 10 us) 1.2-1.6x; every audited shape 3-10x faster than the vendored Triton kernel.

## 2. The Blackwell execution design

Written from scratch for Blackwell. The structure follows TileFoundry's `tcgen05_gemm.cu`
foundation kernel (`experiments/dtir_cuda/gemm`), which is bit-identical to cuBLAS as an unsplit
chain, and the knob names are kept so its selections transfer. Nothing was copied from the sm90
mm providers: their Hopper schedule (`wgmma`, no tensor memory, no CTA pairs) has no counterpart
here.

### 2.1 Warp roles

Seven warps, 224 threads:

| warp | role |
|---|---|
| 0 | TMA producer. One elected thread issues `KATOMS` `cp.async.bulk.tensor.2d` per operand per pipeline stage and one `arrive_and_expect_tx` on the pair leader's transaction barrier. |
| 1 | UMMA issuer. A single thread issues every `tcgen05.mma.cta_group::2`, one `umma_arrive_multicast_2x1SM` per stage, and one on the accumulator barrier when the tile's last segment closes. |
| 2 | Tensor memory. Allocates before anyone needs it and releases at the end, so neither latency is on another warp's critical path. |
| 4–7 | Epilogue warp group (128 threads). Reads the accumulators, evaluates the on-chip subtree, and either stages BF16 through shared memory for a TMA store or writes FP32 partials straight to the workspace. |

Warp 3 is deliberately absent: at 256 threads it does nothing at all, so 224 threads removes a
whole warp from every CTA's launch ramp.

### 2.2 Tensor memory

* One FP32 accumulator per segment the CTA owns, times the accumulator pipeline depth:
  `kAccPerStage = spc · kNumMWaves · kTmemN`, `kEpiStages = 2` while `2·kAccPerStage ≤ 512`.
  Depth two is what overlaps tile *i*'s epilogue with tile *i+1*'s mainloop.
* This is the constraint that bounds `spc` per tile family: 8 segments at the 128×64 pair tile
  (`kTmemN = 32`, the interleaved 2×2 atom), 4 at 256×128, 2 at 256×256.
* The accumulator is released as soon as **every thread of both CTAs** has read its share —
  before anything is staged or stored (`TG_EPI 4` ordering: read, release, acquire, stage).
* `tcgen05.alloc` is issued between `barrier.cluster.arrive.relaxed` and `barrier.cluster.wait`
  (`TG_PRO 6`). It is a per-CTA hardware latency TileFoundry priced at 0.47–0.64 µs — the whole
  remaining gap to cuBLAS on the narrow rows — and a `cta_group::2` allocation is itself a pair
  rendezvous, so issuing it *after* warp 2's own arrival merges the two rendezvous without making
  any other warp wait for it. `TG_PRO 5` (above the arrival) is rejected for exactly that reason.
* Release is by the otherwise-idle warp 2, woken by a pair rendezvous (`TG_FREE 1`). A CTA the
  scheduler hands no tile still joins the allocation rendezvous, or it would deallocate tensor
  memory that was never allocated — a fault TileFoundry hit on shapes with idle cluster slots.

### 2.3 Two-CTA pairs, and the segment mainloop

Every configuration is `cta_group::2`: a CTA pair issues one UMMA over `2·BM` rows, each CTA
holding `BM` rows of A and `BN/2` columns of B, so B is fetched once per pair. The raster is
grouped along the cluster M axis (`TG_GROUP`), which the two-CTA UMMA requires — the pair needs
two M-adjacent tiles of one N column.

The segments a CTA owns are **adjacent**, so their union is one contiguous ascending K range and
the producer is completely unchanged: it streams that range. Only the issuer changes, and only in
two compile-time-constant ways:

```
for s in 0 .. spc:                     # unrolled, spc is a template parameter
  for j in 0 .. kb_per_seg:            # runtime trip count
    accumulator = acc_base + (s·kNumMWaves + w)·kTmemN
    accumulate  = (j > 0 || kk > 0)    # clear at every segment start
```

No extra barrier, no extra traffic, no change to the pipeline. That is the whole cost of the
split at prefill, beyond the tensor-memory pressure.

### 2.4 Pipeline and epilogue

* `kStages` A/B stages behind three mbarriers per stage; one mbarrier round trip per stage
  regardless of how many UMMA instructions that stage issues.
* Descriptors advance by `base + stage · bytes_per_stage` instead of a warp-wide shuffle, and the
  stage counter advances by compare-and-select instead of `% kStages` (`TG_MAIN 3`): both replace
  a per-stage construct with integer ALU.
* The scheduler's divisions become 32×32→high multiplies by magic numbers the host **verifies
  exhaustively** over the whole index range the scheduler can produce, falling back to the
  hardware divide if verification fails (`TG_SDIV 1`).
* Epilogue `TG_EPI 4`: every `tcgen05.ld` of a subtile is issued before a single
  `tcgen05.wait::ld` (the wait is a full scoreboard drain), the accumulator is released on the
  last subtile, and the staging-slab acquire is skipped entirely while fewer than `kStoreStages`
  stores have ever been issued.
* The FP32 partial epilogue has no staging slab at all — it writes `float4` straight from
  registers, predicated on the true M and N — which frees `kStoreM·128·kStoreStages` bytes of
  shared memory for the operand pipeline.

### 2.5 The persistent grid is sized to the work

`TG_NUM_SMS` is a compile-time constant in the foundation kernel, and tuning it per shape was its
last change: 74 cluster slots divide neither 64 nor 576 tiles, so idle slots still pay a launch
ramp, a start cluster barrier, a `tcgen05.alloc` and a teardown. Here the slot count is a runtime
parameter and the host derives it:

```
waves = ceil(num_clusters / max_slots);   slots = ceil(num_clusters / waves)
```

the fewest waves the machine allows, then the fewest slots that still reach it. On the rows
TileFoundry hand-tuned this reproduces its choices (576 clusters → 72 slots → grid 144;
64 clusters → 64 slots → grid 128) and it also covers every shape it never tuned. Nothing
numerical reads it, and the battery proves that by forcing 1, 3, 8, 37 and 74 slots and comparing
bits.

**It looks wrong on a two-wave decode launch and is not.** 80 clusters over 74 slots gives two waves
of 40, so 68 of 148 SMs stand idle — and forcing the slots wider is **monotonically worse**:
`N=5120 K=14336` at `M=1` measures 41.47 µs balanced, 41.95 at 54 slots, 44.18 at 74 and 47.14 at 80,
and the same holds at `N = 6176` (8.56 → 11.97), `N = 8704` (16.48 → 19.92) and `N = 9216`
(8.77 → 12.51). §4.4 is why: the machine is contending for the TMA fill path, so more resident CTAs
buy contention rather than throughput. The idle SMs on those shapes are not recoverable by
scheduling — §4.6 recovers them by splitting K instead.

### 2.6 The A-fetch height, which is what decode turns on

A TMA load whose box exceeds the tensor's bounds does not simply skip the missing rows: it
**zero-fills them into shared memory**, and the hardware issues those writes and counts them in the
mbarrier's transaction expectation whether or not anything reads them. So a tile 64 or 128 rows tall
pays TMA bandwidth proportional to the tile height however small M is. The symptom was unambiguous:
before this axis existed, `M=1 N=14336 K=5120` measured **slower than `M=32`** on the identical
configuration, the identical grid and the identical amount of real work — 61.4 µs against 38.9.

So a configuration carries a compile-time `AROWS`: the A box is 8, 16 or 32 rows instead of the
tile's full height. Shared memory still reserves the whole tile, so every UMMA descriptor, the
swizzle and the stage stride are byte-for-byte unchanged; the rows past `AROWS` are zeroed once in
the prologue behind `fence.proxy.async.shared::cta` (the UMMA reads shared memory through the async
proxy, so an ordinary `st.shared` needs that fence before it may observe them) and the start cluster
barrier orders every zeroing thread ahead of the first UMMA.

**8 is not the floor, and the belief that it was conflated two different 8s.** `SWIZZLE_128B`
constrains the TMA box's **inner** (K) extent to 128 bytes = 64 bf16 and leaves the outer (row)
extent free, so a box of 1, 2 or 4 rows encodes and lands exactly where rows `0..AROWS-1` of the
8-row atom live — the swizzle is a function of the destination address, not of the row index inside
the box. The 8 that *is* real belongs to the UMMA **operand**: the shared descriptor's
`stride_byte_offset` is the stride between consecutive 8-row groups of the `kBlockM`-row operand,
which is why the stage still reserves the tile's full height and only the fetched volume shrinks.
`AROWS = 1, 2, 4` are therefore compiled — and **measured to be worth nothing** (§4.8), which is the
first evidence that the A box's cost is not proportional to its volume. What the operand's 8 *does*
open, once its stride is set to zero, is §2.10.

A short fetch is offered only while it covers every real row of the tile, which the host enforces,
so it changes no real row's arithmetic — rows below the height are fetched exactly as before and
rows above it are past M. Choosing it reads M, which makes it ownership, and the battery proves it:
the same operands under an 8-, 16- and 32-row fetch and the full tile height give identical bits.

**§4.4 is what this axis is actually worth, and where it is worth nothing.** The fill is charged
against a shared ~9 TB/s bandwidth, by volume, only when the machine is full, and **only while the
box has fewer than 16 in-bounds rows** — so the axis is worth 1.6–1.9x at `M ≤ 15`
(`M=1 N=4096 K=4096`: 8.50 µs against the full height's 14.94; `M=1 N=14336 K=5120`: 30.82 against
41.14) and is a small *loss* at `M ≥ 16`, where `_a_rows_for` therefore returns the tile's full
height. §2.8 is the other half: a CTA whose whole A tile is past M has zero in-bounds rows and
should not fetch A at all.

### 2.7 Compiled configurations

> **Round 7: 135 configurations** (profile `8e72e2f3a04261e5`). Added `q96d_s1` (15 stages) and `q192d_s1` (9),
> the deep-pipeline twins `plan_for` substitutes for `q96_s1` / `q192_s1` at `K >= DEEP_STAGE_MIN_K = 2048`
> (§4.30). The in-cluster merge (`cm*`) and the transposed frame (`t*`) were built, bit-gated and measured
> slower; they are not compiled here. `ptxas`: STACK 0 and LOCAL 0 in all 139 functions.
>
> **Round 6: 133 configurations** (profile `a495c74db19ed03e`). Added: `q112_s1` (14 stages), `q144_s1`
> (11), `q80_s1` (16) — cuBLAS's own 64-token pair tiles, stored through a new 8-column epilogue step on the
> 2x2 atom — the 256x112 pair `p112_s1` (8) (§4.25), and `vwide_mc1_s1` (compiled, gated, never selected,
> §4.28). `q192_s2` runs 9 stages instead of 8 (§4.26). The plan rule is the argmin of `tile_cost` over 16
> families; the four round-6 ones are offered only at `M <= ROUND6_FAMILY_M_MAX = 1024` and
> `K >= ROUND6_FAMILY_MIN_K = 1024` (§4.25). `ptxas`: STACK 0 and LOCAL 0 in all 137 functions.
>
> **Round 5: 128 configurations** (profile `06d0c31618055877`). Added to the table below: the
> tile-generality families `p144`, `p176`, `p240` (s1, s2), `p208`, `p224` (s1) and `q96`, `q192`
> (s1, s2) of §4.18 (any BN in 16-multiples, the 2x2 atom at any BN % 32 == 0); the publishing twins
> `p64_s1/s2_part`, `p192_s1/s2_part`, `vwide_s2_part`, `wide_s4_part`, `narrow_s8_part`,
> `solo_s2_part` of §4.17; and `wide_mc1_s1`, `wide_mc2_s1` back after the multicast fix of §4.16.
> Every prefill template runs WAIT 1 / FREE 3 (§4.19). The plan rule is the argmin of `tile_cost`
> over 12 families: `narrow, p64, q96, wide, p144, p176, q192, p192, p208, p224, p240, vwide`.
> `ptxas`: STACK 0 and LOCAL 0 in all 132 functions. The table below is round 4's and is kept for
> the per-family rationale.

**89 instantiations**: four tile families × the A-fetch heights each admits × the segments-per-CTA
each family's tensor memory admits × the three places the tree's upper levels can be evaluated, plus
the six aliased-A families of §2.10, a 128-deep-K-block `solo` probe, and two measurement controls.

| family | tile | CTAs | K block | stages | smem (partial) | max `spc` | A heights | use |
|---|---|---|---|---|---|---|---|---|
| `narrow` | 128×64 | **pair** | 256 (4 atoms) | 4 | 213 136 B (196 752 B) | 8 | 64, 32, 16, 8 | decode while `ceil(N/64) ≤ 148`; prefill while its own cluster count ≤ 148 |
| `solo` | 128×128 | **one** | 64 (1 atom) | 6 | 229 568 B (196 800 B) | 2 | 128, 32, 16, 8 | decode above that |
| `wide` | 256×128 | pair | 64 | 8 | 229 616 B (196 848 B) | 4 | 128, 32, 16 | prefill, `N ≤ 9472` |
| `vwide` | 256×256 | pair | 64 | 6 | 229 568 B (196 800 B) | 2 | 128, 32, 16, 8 | prefill, `N > 9472` |
| `narrow_al8` | 128×64 | pair | 256 | **8** | 180 464 B | 2 | 8 | **decode, `M ≤ 8`** (§2.10) |
| `solo_al11` | 128×128 | one | 64 | **11** | 224 568 B | 1 | 8 | **decode, `M ≤ 8`, `N > 9472`** |
| `narrow_al` / `narrow_al10` / `solo_al` / `vwide_al` | as their base | | | 4 / 10 / 6 / 6 | | | 8 | the stage-depth ablation of §4.9 |
| `solo_k2` | 128×128 | one | **128** | 3 | 213 112 B | 1 | 128, 32 | the burst-length probe of §4.10, rejected |

`narrow` is `BM=64`, the `cta_group::2` M=128 instruction: the pair owns 128 output rows, each CTA
holds 64, and the accumulator is cute's interleaved **2×2** tensor-memory atom rather than the 4×1
one — the column half is encoded in the datapath, not in the column index, so an epilogue warp's
own datapath quarter already selects one (row half, column half) block and the four warps tile the
output 2×2. `wide` and `vwide` are `BM=128` with the 4×1 atom.

`solo` is `cta_group::1`: **one SM owns one 128×128 output tile** instead of two SMs sharing one. Its
epilogue geometry is byte-for-byte `wide`'s — `BM=128` gives `kWaveM=128`, `kNumMWaves=1`,
`kSplitTmemN=false`, `kStoreM=128`, four row warps, one column warp, two store subtiles — so it is a
new instantiation and not new epilogue code. `PRO` must be 1 rather than 6, because `PRO ≥ 5` hoists
a `cta_group::2` allocation around a cluster barrier and there is no cluster; `LAUNCH` is 0, because
there is no cluster to give a scheduling policy to. Why it exists: at `M ≤ 64` a pair instruction
carries `2·BM` rows of which at most `BM` are real, so `vwide` at `M=32` computes 256 rows for 32,
and its *tensor* floor alone (~30 µs at `N=14336 K=5120`, from 671 MFLOP per pair over two SMs at the
1.67 PFLOP/s this machine actually reaches) already exceeds cuBLAS's whole time. A 1-SM M=128
instruction halves that. §4.5 has the rule and the measurements.

`ptxas`: **zero spills and zero stack frame in all 93 compiled functions** — the 89 leaf
instantiations plus the three combine kernels — 4–255 registers, re-verified on the final build. The 14 at
255 are the in-kernel fold, which adds a second pass over the tile's store subtiles; at
`__launch_bounds__(224, 1)` that is 57 120 of the SM's 65 536 registers, and 213–230 KB of dynamic
shared memory already admits exactly one CTA per SM, so the ceiling costs no occupancy.

### 2.8 A CTA whose whole A tile is past M does not fetch A

`nm = ceil(tiles_m / kClusterM)` means that at decode, where `nm == 1`, a CTA pair's rank-1 member
owns an M tile that starts at `kBlockM` and is therefore **entirely past M** for every `M ≤ kBlockM`.
Its A box has *zero* in-bounds rows, so §4.4's threshold puts it permanently on the charged side of
the cliff: the TMA delivers a full box of zeros at full bandwidth cost and the epilogue stores none
of it.

So a configuration with a short A fetch decides, once per launch, whether this CTA's A tile is
phantom — `nm == 1 && rank · kBlockM ≥ M`, which needs no scheduler state and is uniform for the
whole persistent loop because with `nm == 1` a CTA's M tile index *is* its rank — and if it is:

* the prologue zeroes rows `[0, kARows)` as well as `[kARows, kBlockM)`, so the UMMA reads exactly
  the zeros the TMA would have written;
* the producer issues no A copy at all;
* the pair leader's `arrive_and_expect_tx` counts `kFetchAPerStage · a_fetchers` instead of
  `· kMulti`, where `a_fetchers` is how many of the pair are in bounds — computed identically by the
  leader from `M` alone.

It is exact rather than approximately exact: the rows are past M, their outputs are never stored, and
the shared memory the UMMA reads holds the same zeros either way. Choosing it reads M, which makes
it ownership, and the battery proves it — the same operands with and without the skip give identical
bits. `narrow_a8_s1_noskip` and `vwide_a8_s1_noskip` are the same kernels compiled **without** it, so
§4.4's price is measured against the kernel itself and not across a rebuild.

`cta_group::1` configurations never take it: with one CTA per tile, rank 0's tile always contains
row 0.

### 2.9 The in-kernel last-arriver fold

DTIR §1 names a plan in which a split weight needs no second launch. `PART = 2` is it. A CTA that has
published its FP32 subtree root for an output tile:

1. every epilogue thread issues `__threadfence()` — a device-scope release of *its own* partial
   stores, which a named barrier (a CTA-scope fence) cannot provide for it;
2. `NamedBarrier::sync(kEpiThreads, 0)` makes those releases collective;
3. one elected thread does `atomicAdd(counter + tile, 1)` and writes `(prior + 1 == groups)` into a
   shared word; a second named barrier publishes that verdict to all 128 epilogue threads;
4. the CTA that sees it acquires (`__threadfence()`), re-reads all `groups` FP32 roots for its tile,
   folds them with `merge_tree<G>` — the same function the combine kernel and the host reference
   call — rounds once and stages the BF16 through the same slab and the same C TMA store the
   whole-tree epilogue uses;
5. and resets the word with `atomicExch(counter + tile, 0)`. It is the last of exactly `groups`
   arrivals at that tile, so nothing else touches the word until the next launch reads it as zero.
   That is why there is no per-call memset, and it is what keeps the fold CUDA-graph capturable: the
   counter buffer is allocated once per `(device, stream)` with `torch.zeros` and its pointer is
   stable.

**Why the bits cannot move.** The fold order is the segment index order of the declared tree. The
atomic decides only *which* CTA evaluates it, and no bit reads that. The atomic is an integer
arrival count and never holds a partial sum, so §1.1's "no FP atomics" stands. The battery gates it:
§3's plan relation now compares the in-kernel fold against the combine kernel and against the
on-chip whole tree, at every tile family, every A-fetch height, every compiled `spc` and every split
the kernel compiles.

**It is slower than the combine kernel it was built to replace** — §4.6 — and is therefore kept
compiled, selectable and gated rather than selected.

### 2.10 Aliased A: the operand's row-group stride set to zero

This is the pass's largest win and it costs no arithmetic at all.

A K-major 128-byte-swizzled UMMA operand is addressed as
`start + (r / 8) · stride_byte_offset + (r % 8) · 128` for instruction row `r`, and the
`Swizzle<3,4,3>` XOR is then applied to *that* address. `stride_byte_offset` is the stride between
the operand's eight 8-row groups. **Set it to zero and the eight groups alias**: instruction row `r`
reads shared row `r % 8`.

For `M ≤ 8` that is exact, and for the same reason §2.8's phantom-A skip is exact:

* rows `0..M-1` have `r % 8 == r`, so they read byte-for-byte the addresses they read without
  aliasing — the operands, the predicates and the order of every real row's UMMA chain are unchanged;
* every row from 8 up is past `M`. Its outputs are never stored — the C TMA map carries the true `M`,
  and both publish paths guard `row < p.m` — and it cannot reach a real row, because `tcgen05.mma`
  computes each accumulator row from its own A row alone. There is no cross-row data flow in the
  instruction and no program-visible sticky FP state.

So the phase comes from the address bits (that is what `base_offset_` exists for, and it is 0 here
because every atom is 1 KB aligned), the leading byte offset is unused for swizzled K-major layouts,
and a zero stride is a well-formed descriptor rather than a degenerate one. **The battery proves it
rather than the argument**: 400 bitwise comparisons of each aliased family against the same tile's
8-row streaming box over five shapes, `M ∈ {1,2,3,5,8}` and a `2²⁰`-spread population, all identical,
plus the 852-comparison plan relation.

Two things follow, and they are separate:

1. **The stage stops reserving the tile's full A height.** `kSmemARows` drops from `kBlockM` to 8, so
   `narrow`'s A stage goes from 32 768 B to 4 096 B and `solo`'s from 16 384 B to 1 024 B.
2. **The phantom-row zeroing disappears.** With nothing between `AROWS` and `kSmemARows`, rank 0
   zeroes nothing. That is 56 of every atom's 64 rows in every stage — 114 688 B of `st.shared` per
   `narrow` CTA, on the prologue's critical path ahead of the start barrier and therefore ahead of
   the producer's first TMA. **Measured at ~1.2 µs per CTA** (§4.8's one-cluster control).

The bytes (1) frees are spent on B pipeline depth: `narrow` goes from 4 stages to 8 and `solo` from
6 to 11 inside the same 227 KB, which doubles the B bytes in flight per CTA. On the long-`K` rows that
is worth much more than the zeroing.

Rank 1 of a pair is all phantom at `M ≤ 8` and issues no A load (§2.8), so with aliasing the pair
instruction would read its uninitialised 8 rows eight times. Nothing a real row computes depends on
them, but the package's own standard is that a determinism claim should not rest on that, so the
`a_all_oob` path zeroes them — 1 KB per stage instead of 32 KB — and the releasing `cluster_arrive()`
of F1 stays, because rank 0's issuer reads rank 1's shared memory through the pair instruction.

**It is exact only to `M = 8`.** `start + g · SBO` is linear, so there is no stride that wraps a
16- or 32-row region under a 64- or 128-row instruction. Above 8 the plan falls back to the 16-row
box and then to the tile's full height, which is why the `M = 32` rows of §4.2 are untouched by any
of this.

## 3. Correctness and determinism results

`tests/mm_sm100_battery_gpu.py`, four populations (`normal`, `underflow`, `signed_zero`, and a
`wide` one whose magnitudes span ~2²⁰ so the grouping of the K reduction is visible in the result),
over the TileFoundry foundation matrix plus census shapes. **Correctness gates run before any
timing**, and the split's observability is proven first so no relation can pass vacuously. The run
below is the full battery on `GPU-ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128` (B200, 148 SMs) on the
**final build of this pass** — 89 compiled configurations, `profile_digest()` `babfce502702b8fe`,
CUTLASS `cutlass-4.3.4@/home/akj2/flash-attention/csrc/cutlass/include`, `--fmad=false --ftz=false`,
`compute_100a/sm_100a`. It has passed on eight separate leases and five different GPUs, and it was
re-run in full on a clean lease after the last source change in this pass, not only the quick form.

| # | Claim | Result |
|---|---|---|
| 0 | **Non-vacuity**: every split the kernel compiles is observable — its output differs from the unsplit chain on the wide population, at every tile family and A-fetch height | pass at every (shape, split, configuration) |
| 1 | **FP64 accuracy**, gate `max(4 · cuBLAS error, 1e-6)` on the same inputs | **100 / 100 cases** (re-run this round, `GPU-feda1f0f`, build `80254dd74a60e9fc`, 106 configurations: every relation passes) |
| 2 | **Unsplit == cuBLAS bitwise** where cuBLAS is itself running an unsplit chain (`M ≥ 64`). This is the evidence that the K order the kernel consumes *is* the tensor core's canonical order | **28 / 28** |
| 3 | **Repeat launches** bit-identical | pass, every case |
| 4 | **Batch composition**: row *r* of `M=1` == row *r* inside `M=32 / 512 / 4096`, each M under its own plan (different tile family, **a different CTA-group size**, different A-fetch height, different `spc`, different grid, **A fetched or skipped on the phantom CTA**) | **24 / 24** |
| 5 | **Execution plans**: every compiled `spc` from 1 (one CTA per segment) to `S` (one CTA per tile, tree in tensor memory), across **four tile families — including the `cta_group::1` one — and four A-fetch heights**, at **all three places the tree's upper levels can be evaluated** (on chip, the combine kernel, the in-kernel last-arriver fold), **at every split the kernel compiles (1, 2 and 4)** and not only the published one, **including the six aliased-A families whose phantom rows hold real data rather than zeros** | **1124 / 1124** (852 before this round's 17 families) |
| 6 | **Persistent grid width**: 1, 3, 8, 37 and 74 cluster slots | **40 / 40** |
| 7 | **CUDA graph vs eager**, including a second replay — which is also what proves the fold's self-resetting arrival counter is capturable | **8 / 8** |
| 8 | **The device merge is the declared tree**: *both* device evaluators — the combine kernel and the in-kernel fold — against the tree folded on the host over the same FP32 subtree roots | **16 / 16** |
| 9 | **The segment table is a pure function of `(K, N, dtype)`**, the published rows equal the policy, and the digest moves only with a row or the policy version | `tests/test_contract_cpu.py`, 14 tests |

### 3.1 The baseline is not batch-invariant, and that is the point

Section 8 of the battery measures cuBLAS against itself: the same weight, the same rows, a
different batch size.

| weight | cuBLAS row bits stable across M? | ours? |
|---|---|---|
| `K=14336 N=5120` at `M=1` and `M=32` vs `M=512` | **no, both** | yes |
| `K=2048 N=12352` at `M=1` vs `M=512` | **no** | yes |
| `K=4096 N=24576` at `M=1` vs `M=512` | **no** | yes |
| the other 8 (shape, M) pairs | yes | yes |

cuBLAS picks its kernel, and its split, from the occupancy the shape leaves — exactly the choice
DTIR forbids — so on 4 of 12 (shape, M) pairs the same row comes back with different bits at a
different batch size. Ours never does, on any of the 12. This is also why the bit-equality gate in
row 2 is applied at `M ≥ 64`: below that, on some shapes, cuBLAS is not running an unsplit chain
for us to match.

## 4. Performance

> **Round 5: the primary table is §4.22** (the RL matrix re-measured on two devices under the
> clock-gated record mode of §4.18). §4.12 below is round 4's.
>
> **The primary table was §4.12, the RL matrix**: `M ∈ {256 … 16384}` × the example models' real
> weight shapes at deployed TP, under `benchmark.py --mode record` (cold L2, positional
> attribution, a same-callable control that reads 1.000 ± 0.5 %). §4.2's twelve rows are restated
> there under the same mode. §4.1–§4.11 are the history that led here, and their numbers were
> taken under older harness modes (§4.12 says how those modes differ).

### 4.1 The events screen — what selected the tile, the A fetch and the split

`benchmark.py --mode events`, 20 samples, median, on
`GPU-087b0f09-0d22-7908-e4cb-bb49fd81a455`, one lease, every compiled configuration at every legal
split. **This is a screen, not the metric of record**: the CUDA-event interval quantises to
~1.024 µs on this machine and reads several µs above the device kernel interval (`cuBLAS` on
`M=512 N=1152` reads 11.0 µs here against 5.65 µs by CUPTI), so it ranks and nothing is published
from it. The best variant per split, ratio against the cuBLAS arm of the same lease:

| N | K | split | M=1 | M=32 | M=512 | M=4096 |
|---:|---:|---:|---|---|---|---|
| 1152 | 2048 | 1 | 0.625 | 0.732 | 1.000 | 1.068 |
| 1152 | 2048 | **2** | **0.623** | 0.732 | **0.929** | **1.067** |
| 1152 | 2048 | 4 | 0.623 | 0.736 | 0.930 | 1.067 |
| 4096 | 4096 | **1** | **0.999** | **0.811** | **0.997** | **0.957** |
| 4096 | 4096 | 2 | 0.999 | 0.810 | 1.044 | 0.957 |
| 4096 | 4096 | 4 | 1.062 | 0.811 | 1.110 | 0.988 |
| 14336 | 5120 | **1** | **1.031** | **1.183** | **1.000** | **0.989** |
| 14336 | 5120 | 2 | 1.032 | 1.184 | 1.015 | 1.008 |
| 14336 | 5120 | 4 | 1.091 | 1.279 | 1.078 | 1.038 |

Three things came out of this and are in the code; §4.4 and §4.5 have since re-derived items 1 and
3 from CUPTI measurements on clean leases and the numbers below are superseded by them — the screen
is kept because it is what ranked the (shape × split × plan) grid cheaply enough to find them:

1. **The A-fetch height was the decode bottleneck.** Before the `AROWS` axis, `M=1 N=14336` ran at
   1.86x cuBLAS and, on the identical configuration and grid, was **slower than `M=32`** (61.4 µs
   against 38.9). Shortening the A TMA box to 8 rows took that row to 1.12x and
   `M=1 N=4096 K=4096` from **1.57x to 1.00x**.
2. **The split's cost and benefit.** `S=2` is free where the policy selects it (`N=1152`:
   1.067 against 1.068 at `M=4096`) and costs 1.9 % where it does not (`N=14336`: 1.008 against
   0.989). `S=4` costs 3–5 % at prefill and bought nothing measurable at decode. Hence the cap at
   2 and the "split only into slots that are already empty" rule in §1.3.
3. **The tile family per shape**, which the screen encoded as a per-weight `_TILE_OVERRIDE` and
   §4.5 has since replaced with one threshold:
   128×64 for narrow weights and for prefill while its own cluster count still fits one wave
   (`M=512 N=1152`: 0.929 against the 256×128 tile's 1.21), 256×128 above that, 256×256 for
   `N=14336` at every M.

### 4.2 The metric of record (superseded by §4.12)

> Superseded. `--mode cupti` segments by kernel name and has no exchangeability control. §4.12's
> `record/cold` reproduces its magnitudes on these rows, but not for the reason §7 gap 12
> guessed. The foundation rows are restated under the record mode in §4.12.

`benchmark.py --mode nsys`: ten nonreplaying Nsight Systems kernel-duration samples per provider per
row, candidate and baseline alternating in one process inside one lease on one GPU UUID, warmup
outside the timed scope, **a multi-kernel provider charged the SUM of its kernel durations per
logical call**, median of ten with the spread. `triton` is the vendored sm90-style batch-invariant
persistent matmul — the unsplit incumbent — run on sm100.

Every row reported has **n = 10 complete logical calls for all three providers**; a row whose trace
segmentation did not yield that is not reported at all. `kernels_per_call` is 1 for every provider on
every row below except cuBLAS's split-K GEMV pair, where it is charged for both kernels. The two
tables are two leases on two devices and are **not pooled** — each is internally paired.

**The record: one lease, one device, all twelve rows** — `GPU-feda1f0f-e1ab-30f7-dd6d-65c8ebe11acc`
(B200, 148 SMs), `--mode cupti`, on the final build of this pass (89 configurations, aliased A
selected at `M ≤ 8`), `n = 10` complete logical calls for all three providers on every row and no
segmentation warning. `kernels_per_call` is 1 for every provider on every row except cuBLAS's
split-K GEMV pairs, where it is charged for both. **`was` is the previous pass's table** on the same
device.

| M | N | K | S | plan | ours µs | cuBLAS µs | **ratio** | Triton µs | vs Triton | 2nd lease | was |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1152 | 2048 | 2 | **`narrow_al8_s2`** | **5.39** | 12.54 | **0.430** | 15.6 | **0.346** | 0.434 | 0.518 |
| 32 | 1152 | 2048 | 2 | `narrow_s2` | **5.38** | 8.38 | **0.641** | 13.8 | **0.391** | 0.655 | 0.644 |
| 512 | 1152 | 2048 | 2 | `narrow_s2` | 6.26 | 5.79 | 1.080 | 14.2 | 0.442 | 1.081 | 1.086 |
| 4096 | 1152 | 2048 | 2 | `wide_s2` | 16.14 | 15.70 | 1.029 | 27.4 | 0.589 | 1.027 | 1.028 |
| 1 | 4096 | 4096 | 1 | **`narrow_al8_s1`** | **7.76** | 7.25 | **1.071** | 47.8 | 0.162 | 1.066 | **1.208** |
| 32 | 4096 | 4096 | 1 | `narrow_s1` | **7.78** | 9.33 | **0.834** | 43.2 | **0.180** | 0.816 | 0.831 |
| 512 | 4096 | 4096 | 1 | `wide_s1` | 15.12 | 14.75 | 1.025 | 25.7 | 0.587 | 1.044 | 1.026 |
| 4096 | 4096 | 4096 | 1 | `wide_s1` | **81.57** | 83.68 | **0.975** | 198.6 | 0.411 | 0.972 | 0.983 |
| 1 | 14336 | 5120 | 1 | **`solo_al11_s1`** | **25.81** | 29.71 | **0.869** | 110.1 | 0.234 | 0.844 | 0.925 |
| 32 | 14336 | 5120 | 1 | `solo_s1` | 27.90 | 25.23 | 1.106 | 94.3 | 0.296 | 1.140 | 1.122 |
| 512 | 14336 | 5120 | 1 | `vwide_s1` | **55.57** | 56.90 | **0.977** | 157.3 | 0.353 | 0.979 | 0.978 |
| 4096 | 14336 | 5120 | 1 | `vwide_s1` | 353.01 | 351.21 | 1.005 | 963.4 | 0.366 | 0.997 | 1.003 |

**Six of twelve at or below cuBLAS** (0.430, 0.641, 0.834, 0.869, 0.975, 0.977), **three more within
3 %** (1.005, 1.025, 1.029), and **three over**: `M=1 N=4096` at 1.071, `M=512 N=1152` at 1.080 and
`M=32 N=14336` at 1.106. Against the sm90-style Triton incumbent run on sm100 the kernel is **1.7x to
6.2x faster on every single row**, which is the gain the op actually buys — Triton, not cuBLAS, is the
provider `mm` installs by default. The three `M=1` rows all moved, and all three moved for one
reason — §2.10's aliased A.

**The second lease is an independent confirmation on a different device**
(`GPU-e8754e6d-624e-e1d0-595a-f9444588960a`, the same twelve rows, the same harness, its own lease,
`n = 10` everywhere, occupancy clean) and is reported beside the record rather than pooled with it.
**The two devices agree to within 0.034 on every row**, the largest disagreements being `M=32 N=14336`
(1.106 / 1.140) and `M=1 N=14336` (0.869 / 0.844). A first attempt at the second device was rejected
for foreign GPU activity and discarded rather than retried in place, per the measurement policy.

**Census rows.** Same lease, same device, `n = 10`, `ours` and cuBLAS interleaved:

| M | N | K | plan | ours µs | cuBLAS µs | ratio | 2nd lease | was |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 9216 | 2048 | **`narrow_al8_s1`** | 7.95 | 7.33 | **1.085** | 1.095 | 1.210 |
| 32 | 9216 | 2048 | `narrow_s1` | 8.27 | 6.14 | 1.346 | 1.357 | 1.340 |
| 512 | 9216 | 2048 | `wide_s1` | 16.10 | 15.28 | 1.053 | 1.041 | 1.042 |
| 4096 | 9216 | 2048 | `wide_s1` | 94.93 | 84.78 | 1.120 | 1.121 | 1.108 |
| 1 | 12352 | 2048 | **`solo_al11_s1`** | **8.85** | 12.82 | **0.690** | 0.669 | 0.737 |
| 32 | 12352 | 2048 | `solo_s1` | 9.09 | 8.34 | 1.090 | 1.087 | 1.110 |
| 4096 | 12352 | 2048 | `vwide_s1` | 118.24 | 116.22 | 1.017 | 0.991 | 1.013 |
| 1 | 24576 | 4096 | **`solo_al11_s1`** | **34.32** | 37.97 | **0.904** | 0.906 | 1.011 |
| 32 | 24576 | 4096 | `solo_s1` | 39.76 | 34.86 | 1.140 | 1.119 | 1.129 |
| 4096 | 24576 | 4096 | `vwide_s1` | 471.82 | 452.49 | 1.043 | 1.018 | 1.009 |
| 1 | 5120 | 14336 | **`narrow_al8_s1`** | **31.07** | 27.99 | **1.110** | 1.169 | **1.445** |
| 32 | 5120 | 14336 | `narrow_s1` | 43.04 | 30.05 | **1.432** | 1.450 | 1.549 |
| 4096 | 5120 | 14336 | `wide_s1` | 381.55 | 374.09 | 1.020 | 1.013 | 1.054 |

**Five census rows moved and every one of them is an `M = 1` row taking the aliased family**: 1.210 →
1.085, 0.737 → 0.690, 1.011 → 0.904, and the package's worst row **1.445 → 1.110**. The four prefill
rows that moved (`N=9216 M=4096` 1.108 → 1.120, `N=24576 M=4096` 1.009 → 1.043, `N=5120 M=4096`
1.054 → 1.020, `N=12352 M=4096` 1.013 → 1.017) run **unchanged plans** and are session and device
spread, which §4.2's own two-device comparison prices at up to 0.03.

`N=5120 K=14336` is still the worst shape in the package, but only at `M ≥ 16`, where §2.10's aliasing
is not exact and the plan falls back to the full-height box and four pipeline stages. §4.11 is why the
segment table is not what fixes it.

**A measurement finding that supersedes a "regression".** The previous pass recorded `M=512 N=1152` at
1.037 and this one at 1.086, and the first thing this pass did was bisect it. **There is no kernel
regression.** Four historical binaries — including the one built before §4.7's two fixes — were loaded
directly out of the build cache and probed in one lease on one device against a shared cuBLAS arm:

| build | cuBLAS | `narrow_s2` | `narrow_s1` |
|---|---:|---:|---:|
| final (post-M1/M2) | 5.649 | 5.824 | 5.855 |
| pre-M2 | 5.664 | 5.839 | 5.696 |
| earlier | 5.664 | 5.904 | 5.792 |
| earlier still | 5.696 | 5.808 | 5.857 |

**All four are the same to within 0.1 µs.** What differs is the *harness mode*, and it reproduces on
two devices, each inside one lease with a shared cuBLAS arm:

| mode | `GPU-feda1f0f` | `GPU-e8754e6d` |
|---|---:|---:|
| single-provider block of ten (`--mode probe`) | 5.74 / 5.63 = **1.020** | 5.79 / 5.68 = **1.020** |
| alternating two-provider cycle (`--mode cupti`) | 6.02 / 5.71 = **1.053** | 5.98 / 5.70 = **1.051** |
| the three-provider cycle, the metric of record | 6.10 / 5.70 = **1.070** | 6.08 / 5.66 = **1.073** |

Our kernel is charged ~0.3 µs more under provider alternation and cuBLAS ~0.08 µs more, on a 6 µs
kernel, identically on both devices. So the metric of record carries a systematic **3–5 % bias
against this kernel at the sub-10 µs scale** relative to a back-to-back block, that bias is what
§4.4–§4.11's probe numbers do *not* carry, and the two must not be compared across modes. Nothing in
this package explains the asymmetry — §7 gap 12. **The previous pass's 1.037 was taken on different
devices; the 1.080 above and the 1.086 before it are the same number, and there was nothing to
restore.**

**What moved, and why.** Five plans changed and every one of them is the same rule change: at
`M ≤ ALIAS_M_MAX = 8` the decode family's **aliased-A member** is selected (§2.10, §4.9). Nothing else
in the plan table moved, no arithmetic moved, and the table digest did not move.

* `M=1 N=1152` **0.518 → 0.430**, `M=1 N=4096` **1.208 → 1.071**, `M=1 N=14336` **0.925 → 0.869**,
  and in the census `M=1 N=9216` 1.210 → 1.085, `M=1 N=12352` 0.737 → 0.690, `M=1 N=24576`
  1.011 → 0.904 and `M=1 N=5120 K=14336` **1.445 → 1.110**.
* `M=32 N=14336` 1.122 → 1.106 and `M=4096 N=4096` 0.983 → 0.975 run **unchanged plans**; those are
  session and device spread, which the second lease prices at up to 0.034.
* The `M ≥ 16` rows cannot take the aliased family at all — `stride_byte_offset = 0` aliases onto one
  8-row group and no stride wraps a wider one — so `M=32 N=5120 K=14336` is still 1.432 and is now the
  worst row in the package by a clear margin. §4.10 and §4.11 are why nothing available moves it.

### 4.3 The Fable schedule review

Requested at the first measured result, with the events screen, the kernel schedule, TileFoundry's
launch ladder and trace decomposition, and my own diagnosis of the `M=1` anomaly. It attacked the
diagnosis successfully. What it found, and what was done:

**My `M=1` explanation is wrong.** I attributed `M=1` being slower than `M=32` on the identical
configuration to the A tile's out-of-bounds zero-fill. The review's counter is decisive: **the fill
volume is M-independent.** On `narrow_s1` the A box is 64 rows at both `M=1` and `M=32` and the TMA
bytes per stage are identical (48 KB per CTA); a per-row model of OOB cost caps the ratio at
127/96 = 1.32 and any M-independent term pulls it toward 1, against a measured 1.58. Fitting a
per-SM TMA delivery rate from two families at `M=32` gives ~58 B/clk for both — a real ceiling, and
above the UMMA floor, so **the mechanism (TMA-delivery-bound decode) is right and `AROWS` is the
correct fix for `M=32`** — but at `M=1` the fitted rate *halves* at identical box bytes on two
different families. Three candidate mechanisms, each with a sharp prediction: a slower TMA path for
a **partially in-bounds 8-row swizzle atom** (predicts steps at multiples of 8, and `AROWS=8` would
not fix it), **L2 same-line hot-spotting** (at `M=1` all ~112 CTAs march through the same 80 lines
of A in lockstep; predicts monotone improvement to about `M=16`), or contention (predicts a flat
sweep). The discriminating measurement is an M sweep at `{1,2,4,7,8,9,15,16,17,32,33,64}` on one
configuration, ~2 minutes of GPU. **Not yet run** — see §8.

**A real ordering bug, now fixed (F1).** The phantom-row zeroing uses generic-proxy `st.shared`
followed by `fence.proxy.async.shared::cta`, and the CTA then joins the start barrier with
`cluster_arrive_relaxed()`. A relaxed arrive carries no release and a proxy fence is not a release
fence, so the UMMA issuer's first `tcgen05.mma` was **not formally ordered after the zeroing**. It
worked only because the allocation latency dwarfs the zeroing. Fixed: a configuration with a short
A fetch now takes the releasing `cluster_arrive()`; one that fetches its tile's full height has
nothing to publish and keeps the relaxed arrive TileFoundry selected. The barrier was already there,
so the release costs nothing.

**A redundant scoreboard drain, now fixed (F2).** `merge_subtile` issued one
`tcgen05.wait::ld` per accumulator, which serialises the on-chip merge read `spc` ways — against the
file's own comment about the wait being a full drain. Now every `tcgen05.ld` of a chunk, across all
`spc` accumulators, is in flight before a single wait.

**The prefill split penalty is a step function, not a rate (F3).** `Wide<4>` has
`kAccPerStage = 512`, so `kEpiStages` drops to 1 and the epilogue stops overlapping the next tile's
mainloop: ~0.2–0.3 µs serialised per 13.8 µs tile, which is the 2.3 % measured. `S=2` keeps two
stages and measured free. So the real rule is `2·spc·kNumMWaves·kTmemN ≤ 512` for overlap — the wide
tile tops out at `S=2` for free — and `PREFILL_SPLIT_PENALTY_PER_DOUBLING` was fitting a cliff with
a slope. The policy no longer uses that constant (version 2 is the wave rule), and the bound is now
stated in §2.7.

**The split-K accounting is wrong in a way that matters.** The cut plan loses at decode not to
`tcgen05.alloc` (a per-launch latency paid in parallel, which does not scale with 18 versus 72
clusters) but to the **per-CTA fixed cost against a very short segment**: a 512-element segment on
the narrow tile is *two* pipeline stages, ~0.55 µs of UMMA behind ~2 µs of barrier, allocation, fill
and drain — plus the combine's own launch floor. `MIN_SEGMENT_K = 512` is the symptom: a segment
should be several times `stages · kBlockK`. And **`narrow_s4` beating `narrow_s1` by 0.62 µs is
inside one event-timer quantum** — the review could construct no mechanism for it (the segment
chains are issued serially, so almost nothing escapes the accumulator dependency) and it is treated
as noise, which is why §1.3's rule does not rely on it.

**Ranked changes it recommends, in its order:** (1) settle the `M=1` mechanism before building on
`AROWS`; (2) `AROWS` plus an `AROWS=16` step, and retire `wide`/`vwide` at decode because their
*tensor* floors at `N=14336` (27.6 / 24.4 µs, from 256 phantom rows per pair instruction) already
exceed cuBLAS's total and no A-fetch change can lower a tensor floor; (3) for `M ≤ 8` make A
**resident** — one load per CTA, `8·K·2` bytes fits shared memory — so the mainloop pipelines B
only and both the per-stage fill and the same-line L2 traffic vanish; (4) the **in-kernel
last-arriver fixup** in place of the combine launch, which is what would make splitting worth having
at decode; (5) a `cta_group::1` decode family, whose real target is `33 ≤ M ≤ 128` rather than the
headline shapes; (6) F2 above; (7) re-check the `WAIT` bits in the decode regime, where the mainloop
is short and the issuer's issue slots matter more than they did on the prefill row TileFoundry
rejected them on.

It also names a structural cost I had not stated (F4): **at `M ≤ 64` every pair configuration burns
an SM.** `nm = ceil(tiles_m / kClusterM)` guarantees that CTA rank 1's whole tile is past M, so half
of every decode launch's SMs compute copies of nothing. `AROWS` bounds the damage; recommendation 5
is the fix. **§4.7 corrects this**: rank 1 is not an idle SM — it fetches half of B and its tensor
core computes its quadrant — so the defect is the *tensor* floor (`2·BM` rows per instruction) and
the wave quantisation, not the SM count, and §4.5's `cta_group::1` family is what fixes those. What
rank 1 does waste is its **A box**, which is why §2.8 skips it. And (F6) the eager-mode host cost — three tensor-map encodes and the magic verification
per call — lands inside the CUDA-event interval and is invisible to nsys, which is one more reason
the sub-15 µs event ratios are not read as results.

### 4.4 The M sweep, and what the A box actually costs

§4.3's review refuted my `M=1` diagnosis and left three candidate mechanisms. The sweep it asked
for has now been run, twice, on two leases the occupancy monitor passed **clean** (exit 0), with
cuBLAS measured in the same process as a drift control and selected points measured twice (agreeing
to within 0.5 %). `benchmark.py --mode probe` forces one configuration, one M and one cluster-slot
count at a time and times it by CUPTI; the events screen quantises to ~1.024 µs, which is a quarter
of the quantity being resolved here.

**All three candidates are wrong, and the sweep says what is right.**

`N=4096 K=4096`, one persistent iteration of 64 clusters = 128 CTAs, 16 mainloop stages. The A box
is 8 / 16 / 32 / 64 rows and **the real work, the grid, the tile, the pipeline and the B traffic are
byte-for-byte identical down every column**:

| M | cuBLAS | `a8` box 8 | `a16` box 16 | `a32` box 32 | `narrow_s1` box 64 |
|---:|---:|---:|---:|---:|---:|
| 1 | 7.36 | **8.50** | 9.15 | 11.15 | 14.94 |
| 2 | 9.98 | 8.77 | 8.58 | 10.32 | 12.69 |
| 4 | 8.32 | 8.51 | 9.26 | 11.26 | 14.10 |
| 8 | 8.29 | 8.77 | 8.48 | 9.30 | 11.86 |
| 12 | 7.36 | — | **8.46** | 9.38 | 12.18 |
| 13 | 7.44 | — | 8.46 | 9.33 | 12.21 |
| 14 | 7.49 | — | 8.77 | 10.80 | 13.89 |
| 15 | 7.44 | — | 8.74 | 10.86 | 13.94 |
| **16** | 10.96 | — | 8.21 | **7.68** | **7.65** |
| 17 | 7.42 | — | — | 7.90 | 7.44 |
| 24 | 7.44 | — | — | 8.06 | 7.65 |
| 32 | 9.38 | — | — | 7.90 | 7.84 |
| 48 | 7.54 | — | — | — | 7.57 |
| 64 | 7.58 | — | — | — | 7.86 |

1. **Not a slower TMA path for a partially in-bounds 8-row swizzle atom.** That predicts steps at
   multiples of 8. `a8` is flat from `M=1` to `M=8` — 8.50, 8.77, 8.51, 8.77, 8.51, 8.70, 8.50,
   8.77 — with no step at the point its box becomes whole, and the transition in the other three
   columns sits at **16 in-bounds rows**, which is not where any of their boxes becomes whole
   (that would be 16, 32 and 64 respectively).
2. **Not L2 same-line hot-spotting.** At `M=1` under `narrow_s1` the pair's rank-1 CTA reads
   *nothing* from memory — its box is rows 64…127, entirely past M — and costs the same as rank 0's.
   And `a8` and `narrow_s1` at `M=1` read exactly the same single real row of A and differ by
   **6.4 µs**. The cost is in the zero-**fill**, not in any memory read.
3. **Not contention from a neighbour.** Both leases were clean and the repeats agree.

**It is contention, but for the TMA's own fill path, and the sweep that shows it is the cluster-slot
sweep.** `slots` forces the persistent grid to that many cluster slots; the work and the per-CTA
byte volume are unchanged, only how many CTAs are resident at once.

| `N=4096 K=4096`, 64 clusters | slots 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| `M=1` `a8` (320 KB/CTA) | 118.48 | 61.38 | 32.98 | 18.99 | 11.94 | **8.53** |
| `M=1` `a32` (512 KB/CTA) | 118.19 | 61.26 | 32.42 | 19.46 | 14.03 | **11.18** |
| `M=1` `narrow_s1` (768 KB/CTA) | 118.29 | 61.12 | 38.50 | 26.59 | 19.20 | **14.69** |

**At 4 cluster slots the three A-box heights are indistinguishable — 61.12, 61.26, 61.38 — and at 64
they are 14.69, 11.18, 8.53.** A per-CTA cost cannot do that. A shared bandwidth can, and only when
the machine is full.

So the model is `t = t_fixed + V / R`, with `V` the total TMA→shared-memory fill volume and `R` an
aggregate fill bandwidth. Fitting the two largest boxes at `N=4096 K=4096`, `M ≤ 15`
(`a32`: 64 MB, 11.15 µs; `narrow_s1`: 98 MB, 14.94 µs) gives

> **`R ≈ 9.0 TB/s`** and **`t_fixed ≈ 4.0 µs`**,

and the fit predicts `a8` (40 MB) at 8.47 µs against 8.50 measured. **Both constants are softer than
they look, and §4.7 pushed back on both.** `R` is an **L2-warm** number, not a DRAM one: 32 MB of B
at 9 TB/s is above this machine's HBM bandwidth, so the `N ≤ 4096` decode rows — ours *and*
cuBLAS's — are running out of L2 across the ten back-to-back samples, while the `N=14336` rows
(146 MB of B) measure 4.95 TB/s, which is HBM. And `t_fixed` is not purely the issue chain: the
CUPTI interval includes the ~1.2–1.5 µs launch floor and the 0.47–0.64 µs `tcgen05.alloc`, so of the
4.0 µs only ~2.2 µs is the chain, and the 4-slot column implies ~28 clk per UMMA in steady state
rather than 34. Residuals on the fit itself: `a16` comes in ~1.1 µs *faster* at every M. **The model
is good to about ±1 µs, it is a fit and not a derivation, and it is not read more finely than that.**

**And `V` counts the out-of-bounds rows — but only below a threshold, which makes this a behavioural
step and not a bandwidth.** At `M ≥ 16` the fit only works if the 512 KB A box stops being charged
**at all**: `4.0 + 32 MB (B alone) / 9.0 = 7.6 µs` against **7.65** measured for `narrow_s1` at
`M=16`, and `a32` at `M=32` measures 7.90 where a bandwidth model that charged its 32 real rows
would predict 11.1. So below 16 in-bounds rows the entire box is charged and at 16 and above none of
it is — including the rows that are genuinely read. §4.7's best-fitting hypothesis for that is a TMA
that handles a 128-byte-swizzled box in **16-row (2 KB) units** and takes a slow path, charged at
full-box bytes on a shared resource, for a unit that is only partially in bounds; it fits all four
`narrow` heights, including `a8` always being charged and `a32` becoming free at exactly `M=16`, and
it does not fit `vwide` at `M = 14`/`15`. Unverified: a single-CTA TMA microbenchmark and `ncu`
crossbar counters would settle it, and neither is run. The same cliff is in the `N=14336 K=5120` sweep, between `M=12` and
`M=14` there rather than between 15 and 16:

| M | cuBLAS | `vwide_a8` | `vwide_a16` | `vwide_a32` | `vwide_s1` box 128 | `narrow_a16` | `narrow_a32` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 29.54 | 30.82 | 31.01 | 30.69 | 41.14 | 32.86 | 44.56 |
| 4 | 29.97 | 30.91 | 30.93 | 30.82 | 36.10 | 32.77 | 33.78 |
| 8 | 29.52 | 31.10 | 31.18 | 31.10 | 40.96 | 33.07 | 41.71 |
| 12 | 24.78 | — | 31.31 | 31.18 | 38.37 | 33.28 | 39.22 |
| **14** | 24.61 | — | 31.25 | 31.09 | **30.64** | 33.39 | **33.30** |
| 16 | 24.80 | — | 31.49 | 31.07 | 30.80 | 33.71 | 33.55 |
| 32 | 24.58 | — | — | 31.54 | 31.07 | — | 34.18 |

Two things follow and are now in the code.

* **The `AROWS` axis is the right fix and it is worth exactly what the box volume it removes is
  worth.** It is worth 1.6–1.9x on `N=4096 K=4096` at `M ≤ 15` (8.50 against 14.94) and 1.3x on
  `N=14336` (30.82 against 41.14), and **nothing at all at `M ≥ 16`**, where the full-height box is
  in fact marginally the fastest of the three because it alone skips the phantom-row zeroing and the
  releasing cluster arrive (`narrow_s1` 7.65 against `a32` 7.68 and `a16` 8.21). `_A_ROWS` therefore
  ends at 32 and `plan_for` takes the full height above `DECODE_M_MAX`; **`AROWS = 16` is added**
  because at `9 ≤ M ≤ 16` it is the shortest box that covers M and beats the 32-row box by 10 %
  (8.46 against 9.38 at `M=12`).
* **A CTA whose whole A tile is past M should not fetch A at all** (§2.8). Its box is charged in
  full — it has zero in-bounds rows, so it is always on the wrong side of the cliff — and it
  delivers nothing but zeros the epilogue never stores.

**What it does *not* buy.** Below the cliff the scatter is ±25 % (`narrow_s1` at `M=1,2,4,8` is
14.94, 12.69, 14.10, 11.86) and the cliff sits at a different M on the two shapes, so "16 in-bounds
rows" is an empirical threshold and not a hardware constant this package has isolated. The
measurement that would settle it is a base-address-controlled sweep — the probe reallocates A and
the weight at every point, so a weight base that is not 128-byte aligned would double the TMA
request count and is not ruled out — or an `ncu` counter run, and neither is done. What *is* settled
is the part the kernel acts on: the fill is charged, it is charged by volume, it is charged only
when the machine is full, and it stops being charged well before the box is whole.

**Resident A for `M ≤ 8` is rejected on this curve**, without building it. §7's gap list proposed loading
A once per CTA so the mainloop pipelines B only. The curve prices the whole remaining A term: at
`N=4096 K=4096 M=1` the step from a 16-row box to an 8-row box is 0.6 µs out of 8.50, so removing
the 8-row box entirely is worth **at most ~0.9 µs**, and at `N=14336 M=1` the 8-row and 32-row boxes
are indistinguishable (30.82 against 30.69), so removing A there is worth **~0**. The `AROWS` axis
has already taken everything resident A could take.

> **§4.8 and §4.10 supersede the two constants on this page and keep its conclusions.** The
> `t = t_fixed + V/R` fit is a fit. §4.8's N ladder shows **one cluster costs 7.94 µs at
> `N=4096 K=4096 M=1` and sixty-four cost 8.82**, so only 0.88 µs of that row is aggregate bandwidth
> and the rest is one CTA's serial latency; and §4.8's K ladder at one cluster measures the chain
> directly at 0.904 µs per 1024 K (≈ 27 clk per UMMA) where `t_fixed` had it folded in. The A-box
> *step* measured here is real and is what `AROWS` acts on, but it is **not a volume**: a 1-row box
> costs the same as an 8-row one, so `R` cannot be read as a bandwidth the box's bytes are charged
> against. And what this page cannot see, because every column on it is taken at a full machine, is
> the short box's **own** per-CTA cost: at one cluster the box-height order *reverses* and the short
> box is a 1.1 µs loss, all of it the phantom-row zeroing — which §2.10 removes. The rejection of
> resident A above stands, but §4.10 rejects it for a better reason: residency loads exactly the
> bytes streaming loads, so it removes no volume at one output tile per CTA, at any N.

---

### 4.5 The tile family, from a formula rather than a table

The previous pass carried `_TILE_OVERRIDE = {(5120, 14336): "vwide"}` — one hand-measured weight
getting its own tile. That is gone. Both regimes now select from one threshold,

> **`WIDE_N = 74 · 128 = 9472`** — the N at which the N axis alone already fills the machine's 74
> cluster slots with 128-wide tiles; equivalently `decode_clusters(N) > TARGET_SM_COUNT`, since the
> decode tile is 64 wide.

**At decode** the choice is between the 128×64 CTA **pair** and the 128×128 **single** CTA, and the
boundary is derived, not fitted. A decode launch has `ceil(N/64)` work items on the pair and half as
many on the solo tile, so the UMMA issue chains are

```
pair:  ceil(clusters / 74)  · K/16 · (17 + 17) clk        # M=128 N=64 over two SMs
solo:  ceil(clusters/2/148) · K/16 · (68 + 17) clk        # M=128 N=128 on one SM
```

(the flat ~17 clk of per-instruction issue overhead is TileFoundry's measurement; the tensor terms
are 131 072 and 524 288 FLOP per SM at 7737 FLOP/clk/SM). The pair wins at one wave (0.4 against 1)
and at two (0.8 against 1) and loses at three (1.2 against 1) — so **the pair while
`decode_clusters(N) ≤ 148`, the solo tile above it**, and `148` is the SM count rather than a fitted
constant.

Measured at `M = 1` and `M = 32` on thirteen census widths, cuBLAS in the same process, best of
`{narrow, solo, vwide}` per row. **The boundary separates all twenty-six points with no exception:**

| N | decode clusters | best at M=1 | best at M=32 | rule |
|---:|---:|---|---|---|
| 1152 | 18 | `narrow` 6.53 | `narrow` 5.30 | pair |
| 4096 | 64 | `narrow` 8.90 | `narrow` 7.76 | pair |
| 4608 | 72 | `narrow` 7.02 | `narrow` 6.00 | pair |
| 5120 | 80 | `narrow` 12.40 | `narrow` 11.73 | pair |
| 6176 | 97 | `narrow` 8.77 | `narrow` 7.97 | pair |
| 7168 | 112 | `narrow` 15.47 | `narrow` 14.59 | pair |
| 8704 | 136 | `narrow` 16.94 | `narrow` 16.35 | pair |
| 9216 | 144 | `narrow` 9.15 | `narrow` 8.34 | pair |
| **10240** | **160** | **`solo` 14.40** | **`solo` 14.02** | solo |
| 12352 | 193 | `solo` 9.82 | `solo` 9.17 | solo |
| 14336 | 224 | `solo` 28.03 | `solo` 27.94 | solo |
| 17408 | 272 | `solo` 31.89 | `solo` 31.52 | solo |
| 24576 | 384 | `solo` 38.80 | `solo` 39.44 | solo |

The crossover is between `N = 9216` (144 clusters) and `N = 10240` (160), and `148` sits between
them. At `N = 14336` the solo tile beats the pair alternatives by 11 % at `M=1` (28.03 against
`vwide`'s 31.47) and 12 % at `M=32` (27.94 against 32.05), which is the whole of §4.2's improvement
on those two rows.

**At prefill** the same threshold picks the wide-N member, and `narrow` keeps the rows where its own
cluster count still fits **two** waves:

```
narrow  while ceil(M/128)·ceil(N/64) <= 148
else    vwide if N > WIDE_N else wide
```

Measured: `M=512 N=1152` 72 clusters, `narrow` 5.63 against `wide` 8.62; `M=256 N=4096` 128
clusters, `narrow` 12.46 against `wide` 14.06; `M=512 N=4096` 256 clusters, `narrow` 21.30 against
`wide` 14.99; `M=4096 N=1152` 576 clusters, `narrow` 23.52 against `wide` 15.74. Above that,
`N=4096` keeps `wide` (`M=4096`: 84.18 against `vwide`'s 87.46) and `N=14336` takes `vwide`
(`M=512`: 56.69 against 60.61; `M=4096`: 358.59 against 377.79) — and `9472` is between them.
**The solo tile never won a prefill row** (`N=4096 M=4096` 95.28, `N=14336 M=512` 72.48,
`M=4096` 431.18): halving the SMs per tile is a decode lever and a prefill penalty.

The `33 ≤ M ≤ 128` band the review asked for is covered by the same decode rule, and the rule is
right there too — `N=4096` at `M = 48/64/96/128`: `narrow` 7.68/7.84/8.06/7.95 against `solo`
13.25/13.34/13.36/13.42; `N=14336`: `solo` 27.82/28.26/28.37/28.75 against `vwide`
30.88/31.31/31.36/31.84 and `narrow` 34.66/34.88/35.17/35.79.

**Where it is most likely wrong.** Only two census widths sit within 25 % of the boundary on the
pair side (`N = 8704`, 136 clusters, and `N = 9216`, 144) and one on the solo side (`N = 10240`,
160); the margin there is 4–9 %, so a device with a different SM count would need the boundary
re-measured, which is exactly why `TARGET_SM_COUNT` is a deployment-fixed axis `require_sm100()`
refuses to serve a different value of. The prefill branch is measured at four widths and two M each,
which is thinner than the decode branch.

### 4.6 The in-kernel fold, measured

§2.9 removes the combine kernel's launch. **It does not pay.** `N=1152 K=2048` and `N=2048 K=2048`
with `S` forced to 2, one lease, cuBLAS in the same process; `_s2` is the whole tree on chip,
`_s1_fold` the cut tree folded in kernel, `_s1_part` the cut tree with the separate combine kernel:

| N | K | M | cuBLAS | whole tree | **in-kernel fold** | combine kernel |
|---:|---:|---:|---:|---:|---:|---:|
| 1152 | 2048 | 1 | 12.08 | **7.14** | 7.76 | 8.34 |
| 1152 | 2048 | 8 | 7.66 | **5.73** | 7.41 | 7.15 |
| 1152 | 2048 | 16 | 7.82 | **5.65** | 8.35 | 7.47 |
| 1152 | 2048 | 32 | 8.06 | **5.41** | 8.93 | 6.98 |
| 1152 | 2048 | 512 | 5.50 | **5.79** | 20.27 | 10.14 |
| 2048 | 2048 | 1 | 4.80 | **8.75** | 8.80 | 9.09 |
| 2048 | 2048 | 32 | 4.80 | **5.38** | 8.99 | 6.90 |
| 2048 | 2048 | 512 | 6.88 | **8.10** | 29.60 | 13.87 |
| 2048 | 2048 | 4096 | 25.46 | **39.74** | 193.82 | 62.50 |

The fold beats the combine kernel **at `M = 1` only** (7.76 against 8.34, and 8.80 against 9.09) —
which is the launch it removes, showing up exactly where a launch is a quarter of the GEMM. From
`M = 8` up it loses, and at prefill it loses by 3x. The mechanism is not the launch and not the
fence: **one CTA does the whole tile's fold serially, where the combine kernel spreads the same work
over a launch's worth of CTAs.** At `M=4096` a `narrow` CTA owns many tiles and pays that serial
pass, plus a device-scope `__threadfence()` per tile per epilogue thread, once per tile.

And on those shapes both cut forms lose to the whole tree at every M, by 1.3x to 5x.

**Then there is one shape where the cut tree wins, and it is the package's worst row.**
`N = 5120 K = 14336`, the row-parallel fc2 — 80 decode clusters, two waves of the 74 cluster slots,
and the longest UMMA chain in the census at `K/16 = 896` instructions per cluster:

| M | cuBLAS | S=1 whole tree `narrow_a8_s1` | S=2 whole tree on chip `narrow_a8_s2` | **S=2 cut + in-kernel fold** | S=2 cut + combine kernel |
|---:|---:|---:|---:|---:|---:|
| 1 | 30.46 | 41.47 | 41.34 | **36.83** | 37.41 |
| 8 | 29.97 | 41.60 | 41.41 | **37.97** | 37.49 |
| 32 | 31.04 | 41.38 (`a32`) | — | **40.64** (`a32`) | — |

**11.2 % at `M=1`, 8.7 % at `M=8`, 2.4 % at `M=32`** against the published plan, and the fold beats
the combine kernel at `M=1` (36.83 against 37.41) exactly as designed. The mechanism is the chain,
not the parallelism: `waves · segment_k` falls from `2 · 14336` to `3 · 7168`, because halving each
CTA's K halves its 896-instruction chain and costs only one more wave.

**And the obvious alternative is refuted.** With 80 clusters the balanced grid picks two waves of 40
slots, so only 80 of 148 SMs are busy — which looks like the whole story until the slots are forced
wider. They are not: at `M=1`, `narrow_a8_s1` measures 41.47 balanced, 41.39 at 40 slots, 41.95 at
54, 42.99 at 64, 44.18 at 74 and 47.14 at 80. **More concurrent CTAs is monotonically worse**, on
this width and on `N = 6176` (8.56 → 11.97), `N = 8704` (16.48 → 19.92) and `N = 9216` (8.77 → 12.51)
— which is §4.4's contention finding again, and which means the idle SMs are not recoverable by
scheduling and the balanced grid rule is right. The split's gain is a real split gain.

**So the fold is kept, and the segment table does not move.** When this was written that was the one
decision in the package that went against a measurement; §4.11 has since measured the other three rows
and re-measured this one against a faster published plan, and the decision is no longer against
anything.

* the fold is **built, bit-gated (852 plan comparisons, §3), kept compiled and selectable, and not
  selected**, and it is now the plan that *would* make a split pay rather than the plan that could
  not;
* **table digest `c034b3598c92ca060ea35c9d`, policy version 2, unchanged** — and see §4.11, which
  re-measured this row on a build where the published plan is 30.9 µs rather than 41.5 and found the
  cut tree 19 % *behind* it. §1.3's rule
  (`decode_clusters(N) · S ≤ 74`) says `S=1` for this weight, and the measurement below said `S=2`
  would be 11 % better at `M=1` while costing **0.3–0.4 % at prefill** (`M=4096`: `wide_s2` 424.17
  against `wide_s1` 422.62; `M=512`: 75.68 against 75.94, i.e. inside the noise). The regret is
  positive. What stops it is that the *rule* would have to change, and the replacement rule —
  **split when `ceil(decode_clusters(N) · S / slots) · (K / S)` falls**, which is a formula over
  `(K, N)` and the deployment-fixed slot count and reads no M — flips **four** census rows at once:
  `(14336, 5120)`, `(4096, 24576)`, `(5120, 14336)` and `(5120, 34816)`. One of those four is
  measured. The policy's own standard is "the rule is what measurement left standing", and moving 62
  weights' arithmetic on one measured row and a model is exactly what the policy version exists to
  prevent. §7 gap 1 carried the probe set that would justify **policy version 3**; **§4.11 has run it
  and the answer is no on all four rows.**

**The phantom-A skip (§2.8) is worth about 2 % where the model says it should show and nothing
elsewhere.** `narrow_a8_s1` against `narrow_a8_s1_noskip`, the same kernel compiled without it, same
lease, `M = 1,2,4,8`: `N=4096 K=4096` +3.8 / −0.4 / +4.7 / +0.2 %; `N=9216 K=2048` −0.9 / +0.7 /
+1.1 / −1.6 %; `N=14336 K=5120` (`vwide_a8_s1`) +0.2 / +0.4 / +0.4 / −0.1 %. The model predicts
0.45 µs of 8.5 at `N=4096` — 5 %, the same order as what shows — and ~0 on the tensor-bound
`N=14336` row, which is what shows. It is kept because it is free and correct, not because it is
worth 2 %.

---

### 4.7 The second Fable review

Requested on the §4.4 sweep data and the §2.9 fold design, with the kernel, the contract and the
first review. It found **two things that must be fixed and are now fixed**, refused two of my
conclusions, and confirmed the mechanism section's negative results.

**M1 — the fold's arrival counter failed OPEN. Fixed.** The elected thread folded iff
`prior + 1 == groups` and nothing checked `prior + 1 > groups`. A counter word left nonzero — an
aborted launch, or the pool shared with another stream — would make the *first* CTA to reach
`groups` fold over roots the other groups had not written yet, silently wrong bits; the true last
arriver would then see `groups + 1`, never fold and never reset, so the word would stay poisoned for
every later call on that tile. Since total arrivals are `leftover + groups`, **some** arriver always
observes the excess, so one `__trap()` turns every stale-counter path into a synchronous failure.
That was the only hole it found in the fold's correctness argument: it confirmed by construction that
`Scheduler::tile` delivers exactly `groups` arrivals per `(mb, nb)`, that a phantom tile arrives on
its own tile id and never a real one, and that `fold_cols`'s substituted zeros can only land at
`row ≥ M` or `col ≥ N`, which the C TMA store's true-`M`/`N` map drops.

**M2 — `solo` had no allocation-completion guarantee, and no family read the TMEM base. Fixed.**
`tcgen05.alloc` is non-blocking: its only result is an *asynchronous* shared-memory write of the base
address, so the `NamedBarrier::sync(96, 1)` rendezvous proves the allocating warp **issued** the
allocation and not that it completed. The sentinel spin that proves completion existed only for
`PRO ≥ 5`, and the `cta_group::1` family must use `PRO = 1` because `PRO ≥ 5` hoists a pair
allocation around a cluster barrier it does not have. Separately, every family addressed its
accumulators from **column 0** and freed at 0, ignoring the address the allocation returned —
correct only while this CTA is the sole tensor-memory allocator on the SM, which is true today
because 213–230 KB of dynamic shared memory admits one CTA per SM, i.e. true *by environment* and
not by construction. Now: the sentinel is written and spun on for every `PRO ≥ 1`, the allocation is
bracketed by `tcgen05.fence::before/after_thread_sync`, and the issuer, the epilogue and both free
paths read the base out of the slot. One `ld.shared` per tile per warp; the bits are unchanged and
the battery re-passed.

**The memory model is right but over-strong.** The fold's release is 128 `__threadfence()`s before a
CTA-scope named barrier. The review's verdict: that is **correct**, and the cheap form — barrier
first, then one elected thread fencing and doing the atomic, which is exactly what
cooperative-groups `grid.sync()` does — would be **formally sufficient** even though the roots are
weak `st.global`/`float4` stores from 128 different threads, because PTX causality order is
cumulative: each thread's writes precede the elected thread's fence through the barrier's
synchronizes-with, the fence plus the gpu-scope atomic is a release pattern covering them, and the
last arriver's strong read plus its own fence is the acquire. The cheapest correct form is
`bar.sync; atom.acq_rel.gpu.global.add; flag; bar.sync` with no `__threadfence` at all. It is worth
≤0.3–0.5 µs per folded tile, not the ~1 µs I guessed, and it is **not applied**: the fold is not
selected (§4.6), so the conservative form ships and the cheap one is recorded here priced.

**It refused two of my conclusions.**

* *`t_fixed` is the UMMA issue chain and is irreducible.* Half wrong. The 4.0 µs includes the
  1.2–1.5 µs launch floor and the 0.47–0.64 µs allocation, so only ~2.2 µs is the chain; and the
  "irreducible" claim is unproven, because the flat ~17 clk per UMMA is reducible by precomputed
  descriptors if it is issuer SASS and hideable by two interleaved accumulator chains if it is
  dependent-issue latency. Both are now §7 gap 4, and §4.8 has since measured the chain itself.
* *Resident A is rejected on the cost curve.* Not at `N = 4096`-class shapes: the A term the model
  prices there, 0.85 µs, **is** the entire residual against cuBLAS at `M=1`. The rejection stands at
  `N=14336`, where the 8-row and 32-row boxes are indistinguishable. **§4.10 has since refused this
  half too, and for a better reason**: residency loads exactly the bytes streaming loads, so it
  removes no volume at one output tile per CTA. What survives of the suggestion is the
  `stride_byte_offset = 0` aliasing descriptor, which §2.10 applies to the *streaming* stage buffers
  and §4.9 measures as the pass's largest win.

**It confirmed** that all three of the first review's candidate mechanisms are refuted by the sweep
and that the effect is contention (61.1 / 61.3 / 61.4 at four cluster slots against 14.7 / 11.2 /
8.5 at sixty-four); that the fold is bit-identical by construction, because the integer arrivals only
decide *who* folds and `merge_tree<G>` is the one definition; that `solo`'s epilogue geometry is
byte-for-byte `wide`'s and everything about the `cta_group::1` instantiation except M2 is correct by
construction rather than by luck (the barrier counts at `kMulti = 1`, `kFreeWarp`, the
`__syncthreads` zeroing path, `a_all_oob` being false at rank 0, and the host emitting no cluster
attribute); and that **§7's old gap 3 wording was wrong** — a pair's rank-1 CTA is not an idle SM,
it fetches half of B and its tensor core computes its quadrant, so the defect `solo` fixes is the
*tensor* floor (`2·BM` rows per instruction) and the wave quantisation, not the SM count.

**Two of its findings are recorded as gaps rather than acted on** (§7 gaps 3, 5, 11): the 34-point
family probe that would pin §4.5's rule in the `N = 5120…9216` band where it is a toss-up and at
`65 ≤ M ≤ 256`, and `BN = 224` with a 32-wide store subtile, which it ranks as the largest remaining
win because prefill at `N=14336` is occupancy-limited at 112 of 148 SMs. It also found one shape I
had not measured: **`N = 2048 K = 2048` at `M=1` is 1.8x cuBLAS** (8.75 µs against 4.80), and our
`M=1` floor is 6–9 µs almost regardless of N. **§4.9 closes that one**: `N = 2048 K = 2048` at
`M=1` is 5.22 µs against cuBLAS's 4.78, i.e. 1.090x, and the `M=1` floor is now 5.2–7.8 µs on the
short-`K` widths.

---

### 4.8 The M=1 fixed-cost ladder, measured rather than fitted — and what it refutes

§4.4 fitted `t = t_fixed + V/R` with `t_fixed ≈ 4.0 µs` and `R ≈ 9.0 TB/s`. §4.7 refused half of its
interpretation. This pass measured the ladder directly, and **the fit survives as a fit and fails as
an explanation.**

Two sweeps do the work, both `--mode probe`, one lease, `GPU-ef5a8300`:

**The N ladder at fixed K separates per-launch from per-CTA cost.** `K = 4096`, `M = 1`,
`narrow_a8_s1`, `N` from 64 (one cluster, two CTAs, 1/64 of the work) to 4608:

| N | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 4608 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clusters | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 72 |
| `narrow_a8_s1` µs | **7.94** | 7.97 | 7.97 | 7.98 | 8.02 | 8.21 | **8.82** | 8.70 |
| cuBLAS µs | 5.67 | 5.73 | 5.74 | 7.47 | 8.34 | 7.10 | 7.36 | 9.92 |

**One cluster costs 7.94 µs and sixty-four cost 8.82.** The whole `N = 4096` launch is 0.88 µs more
expensive than one two-CTA cluster doing a sixty-fourth of the work. So the `M = 1 N = 4096` row is
**not an aggregate-bandwidth row at all** — it is one CTA's serial latency, and only 0.88 µs of the
8.82 is contention.

**The K ladder at ONE cluster measures the chain with no contention to confound it.** `N = 64`,
`M = 1`, so per-cluster traffic is 640 KB and bandwidth is irrelevant:

| K | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---:|---:|---:|---:|---:|
| `narrow_s1` (full box) | 4.08 | 4.51 | 5.23 | 6.82 | 10.43 |
| `narrow_a8_s1` | 4.96 | 5.44 | 6.46 | 8.00 | 11.34 |
| `narrow_a1_s1` | 4.93 | 5.38 | 6.40 | 8.34 | 11.62 |
| cuBLAS | 2.93 | 3.50 | 5.92 | 5.87 | 6.82 |

The full-box slope over `K = 4096 … 8192` is **0.904 µs per 1024 elements of K**, i.e. 64 UMMAs, i.e.
14.1 ns each, i.e. **≈ 27 SM clocks per `tcgen05.mma`** — confirming §4.4's aside that the 34 clk of
TileFoundry's issue model is ~28 in steady state, and measuring it where nothing else can be
responsible. The intercept is **3.20 µs**.

**The ladder:**

| term | µs | measured how | reducible? |
|---|---:|---|---|
| CUPTI launch floor | **1.97** | the device duration of a trivial 1-element `add_` in the same process (a 1 M-element one is 2.24) | no — cuBLAS pays it too, and §6 already found it flat in CTA count and smem |
| `tcgen05.alloc` | 0.47–0.64 | inherited (TileFoundry) | no |
| prologue + first fill + epilogue + drain | ~0.6–0.8 | the 3.20 µs one-cluster K intercept minus the two above | partly, and §2.10 took the largest piece out of it |
| UMMA issue chain | **0.904 per 1024 K** (≈ 27 clk each) | the K slope at ONE cluster | open — §7 gap 3 |
| **phantom-row zeroing** (short box only) | **≈ 1.2** at 56 rows | the one-cluster box-height sweep below, and §2.10's removal of it | **yes, and it is now removed** |
| fill contention | +0.88 (`a8`) / +8.2 (full box) at 64 clusters, `K = 4096` | the N ladder | partly |

`8.82 = 1.97 + 0.55 + 0.7 + 3.61 + 1.2 + 0.88` to within the ±0.2 µs the probe resolves.

**The box-height order reverses at one cluster, and a shared-bandwidth model cannot do that.**
`K = 4096`, `M = 1`, the same real work down every column; the one-cluster row is `N = 64` (one
cluster, two CTAs) and the 64-cluster row is `N = 4096`. Rows marked † are from the
`GPU-ef5a8300` ladder lease and everything else from the `GPU-feda1f0f` lease; the two overlap on
`narrow_s1` at one cluster (6.80 † against 6.98) and on `a8` at 64 clusters (8.77 † against 8.53),
which is the cross-lease spread to read the table against:

| rows the prologue zeroes | 0 (box 64) | 32 (box 32) | 56 (box 8) | 63 (box 1) | **0 (aliased, box 8)** |
|---|---:|---:|---:|---:|---:|
| one cluster | **6.98** / 6.80 † | 7.39 † | 7.86 | 8.16 † | **6.99** |
| 64 clusters | 14.98 | 10.91 † | 8.53 | 8.48 | **7.50** |

At 64 clusters the short box is worth 6.5 µs; **at one cluster it is a 0.9–1.1 µs loss**, and the
loss is monotone in the number of rows the prologue has to zero — 0 / 32 / 56 / 63 rows →
6.80 / 7.39 / 7.86 / 8.16, about **0.02 µs per zeroed row**. That is the term §4.4's model has no
slot for; it is a per-CTA cost the short box pays everywhere, contended or not. The last column is
what removing it is worth: `narrow_al_s1` is the identical tile with the identical four stages and
the identical 8-row box, differing only in that it has no rows to zero, and it lands on top of the
full box at one cluster (6.99 against 6.98) while keeping the short box's 64-cluster win.

**Sub-8-row A boxes are legal and worth nothing.** `AROWS = 1, 2, 4` compile and run (§2.6), and at
`M = 1` they are indistinguishable from the 8-row box on every shape probed:

| shape | `a1` | `a2` | `a4` | `a8` | `a16` | box 64 |
|---|---:|---:|---:|---:|---:|---:|
| `N=4096 K=4096` | 8.48 | 8.64 | 8.32 | 8.53 | 8.58 | 14.98 |
| `N=1152 K=2048` (`_s2`) | 6.384 | — | — | 6.415 | — | — |
| `N=9216 K=2048` | 8.77 | — | — | 8.96 | — | — |
| `N=12352 K=2048` | 11.36 | — | — | 11.14 | — | — |
| `N=14336 K=5120` (`solo`) | 27.87 | — | — | 27.66 | — | — |
| `N=5120 K=14336` | 41.38 | — | — | 41.42 | — | — |

So **the A box's cost is not proportional to its volume**: it is flat to 16 rows (8.53 / 8.58) and
then steps hard (32 rows 10.91, 64 rows 14.98). §4.4's fit worked because it was fitted to the two
largest boxes and then "predicted" the 8-row one; `a16` and `a1` land in the same place and the fit
has no point below 8 to have been tested against. The mechanism §4.7 guessed — a TMA that handles a
128-byte-swizzled box in 16-row (2 KB) units and takes a slow path for a unit that is only partially
in bounds — survives this and the volume reading does not. `_A_ROWS` therefore stays `(8, 16)`; the
three short boxes stay compiled and bit-gated so the negative result is reproducible against one
binary.

### 4.9 Aliased A, measured: the largest win in the pass

§2.10's mechanism, against the same tile's 8-row streaming box, cuBLAS in the same process, one
lease, `GPU-feda1f0f`, `n = 10`. **Bitwise identical on 400 comparisons and on the 852-comparison
plan relation.** `_al` keeps the family's own stage count and so isolates the zeroing; `_al8`,
`_al10` and `_al11` spend the freed shared memory on B pipeline depth.

| shape | M | cuBLAS | streaming `a8` | `_al` (same stages) | `_al8` / `_al11` | best ratio, was |
|---|---:|---:|---:|---:|---:|---|
| `N=4096 K=4096` | 1 | 7.23 | 8.69 (1.201x) | 7.50 | **7.39** | **1.022x**, was 1.201 |
| `N=4096 K=4096` | 8 | 8.10 | 8.56 | 7.74 | **7.60** | **0.939x** |
| `N=1152 K=2048` | 1 | 12.46 | 6.54 (0.525x) | 5.35 | **5.17** | **0.415x**, was 0.525 |
| `N=2048 K=2048` | 1 | 4.78 | 6.61 (1.381x) | 5.39 | **5.22** | **1.090x**, was 1.381 |
| `N=9216 K=2048` | 1 | 7.14 | 8.98 (1.258x) | 7.84 | **7.65** | **1.072x**, was 1.258 |
| `N=12352 K=2048` (`solo`) | 1 | 12.75 | 8.94 (0.701x) | **8.77** | 9.12 | **0.688x** |
| `N=14336 K=5120` (`solo`) | 1 | 29.76 | 27.44 (0.922x) | 27.18 | **25.55** | **0.859x**, was 0.922 |
| `N=24576 K=4096` (`solo`) | 1 | 38.58 | 38.42 (0.996x) | 37.74 | **34.48** | **0.894x**, was 0.996 |
| **`N=5120 K=14336`** | 1 | 30.58 | 41.57 (**1.360x**) | 40.22 | **30.91** | **1.008x**, was 1.360 |

**The two effects separate cleanly.** `_al` at the family's own stage count is worth 1.2–1.4 µs on
every `narrow` row and ~0.25 µs on `solo` — that is the phantom-row zeroing, and it matches the
one-cluster control in §4.8 to within 0.1 µs. The extra stages are worth nothing on the short-`K`
rows (`N=4096 K=4096`: 7.50 → 7.39) and **9.3 µs on `N=5120 K=14336`** (40.22 → 30.91), which is the
longest `K` in the census and was the package's worst row: 8 stages of a 256-deep K block hold twice
the B bytes in flight that 4 do, and that row is the one where the loaded TMA latency was not covered.
`solo` gains 1.6–3.3 µs from 6 stages to 11 on the wide rows and loses 0.35 µs on `N=12352`, which is
short-`K` and already fast.

`vwide_al_s1` gains nothing (30.93 against 30.96) and `vwide` is not a decode family, so it is
compiled and not selected. `narrow_al10` is inside the noise of `narrow_al8` everywhere (better by
0.08 µs on `N=5120 K=14336`, worse by 0.14 on `N=4096`), so **`narrow_al8` and `solo_al11` are the
selected members** and the other four stay compiled as the ablation.

**It is a scheduling change, so the digest does not move.** `_ALIAS_FAMILY` is consulted only while
`M ≤ ALIAS_M_MAX = 8`; `S` per weight, the segment table and `c034b3598c92ca060ea35c9d` are untouched.

### 4.10 The third Fable review, and the M=32 N=14336 diagnosis

Requested on the resident-A design and the fixed-cost ladder **before** the `M=32` work, with §4.4's
sweep, the kernel and both earlier reviews. It killed one design, validated another, and corrected
the ladder.

**It killed resident A, with my own accounting.** Holding the CTA's A rows for the whole K loop loads
`kARows · K · 2` bytes once; the streaming path loads `(K/kBlockK) · kKAtoms · kARows · kAtomK · 2` =
**the same bytes**. At `N = 4096` the balanced grid is 64 clusters over 64 slots — one output tile per
CTA — and at decode `nm == 1`, so a CTA's A rows never change and residency re-loads nothing.
**The predicted saving is 0.00 µs, not §4.7's 0.85.** The review added the part I had missed: the one
census shape where residency *would* remove volume is `N = 5120 K = 14336` (two tiles per CTA), and
its 224 atoms × 1 KB = 224 KB resident exceeds the 128 KB the design frees, so the design's own K cap
excludes the only row it would help. **Resident A is rejected without being built**, and §5 says so.

**It validated `stride_byte_offset = 0`** against CUTLASS 4.8's `mma_sm100_desc.hpp` — the canonical
K-major SW128 layout `Sw<3,4,3> ∘ ((8,m),(T,2)):((8T,SBO),(1,T))`, the swizzle phase taken from the
computed address with `base_offset_` as its only correction, `leading_byte_offset` unused for
swizzled K-major, and `make_umma_desc`'s only M-side assertion a size check on the cute tensor rather
than a hardware rule — and it is the review that pointed out the trick applies to the **streaming**
stage buffers and not only to a resident one, which is what §2.10 became and what §4.9 measured. It
also confirmed that `cuTensorMapEncodeTiled` constrains only the inner box extent under a swizzle,
that `SM100_TMA_2SM_LOAD_2D` does not split the box (the two-way split lives in cute's `ThrID`, which
this kernel does not use), and that the aliased phantom rows cannot reach a real row — while insisting
the `a_all_oob` rank still be zeroed, which it is.

**It corrected the ladder's arithmetic.** §4.4's `t_fixed` is "everything not `V`-proportional at
fixed K" and therefore **includes** the chain, because the chain overlaps the fill; a K intercept is
"everything not K-proportional" and **excludes** it. So the two numbers were never going to
decompose one another, and it flagged the confound §4.8's design had: a K ladder at fixed N changes
the pipeline-fill fraction as well as the chain. The fix it gave — measure at one cluster, where
contention is zero, and read the slot sweep for the per-tile cost — is what §4.8 does, and the
resulting per-CTA fixed cost (3.20 µs at one cluster) and per-tile cost (3.4–3.6 µs, flat across
`slots ∈ {2..64}` in §4.4's own data) agree.

**`M = 32 N = 14336 K = 5120`: diagnosed, and the remaining 12 % is a tile this epilogue cannot
express.** A CUPTI kernel-name capture identifies cuBLAS's kernel on every shape being chased:

| shape | cuBLAS kernel | reading |
|---|---|---|
| `M=32 N=14336 K=5120` | `nvjet_sm100_tst_128x32_64x10_4x1_v_bz_TNT` | `BN = 32`, 64-deep K, **10 stages**, 4×1 cluster, `cta_group::1`: 448 tiles, four waves, **no phantom rows at all** |
| `M=1 N=4096 K=4096` | `nvjet_sm100_tst_64x16_64x16_4x1_h_bz_TNT` | a 16-row M tile — again no phantom rows, and 16 stages |
| `M=512 N=1152 K=2048` | `nvjet_sm100_tst_64x64_64x16_2x1_2cta_v_bz_TNT` | exactly our `narrow` tile |
| `M∈{1,32} N=5120 K=14336` | `..._2x1_2cta_v_bz_**splitK**_TNT` + `splitKreduce_kernel` | **cuBLAS splits K on the row §7 gap 1 is about** |
| `M∈{1,32} N=14336 K=5120` | `..._2x1_v_bz_splitK_TNT` + `splitKreduce_kernel` | and on this one at decode |

The row is **HBM-efficiency-bound, not tensor- or chain-bound**: B is 147 MB, we move it in 27.98 µs
(5.2 TB/s) and cuBLAS in 24.64 (5.9 TB/s); the chain is `320 · 85 clk ≈ 14 µs` and the per-SM delivery
is ~25 B/clk, so neither binds. `solo` puts 112 tiles on 112 of 148 SMs in one wave, and
**`14336 = 128 · 112` makes that the best quantisation any `BN` that is a multiple of 64 admits** —
`BN = 64` gives 224 tiles, `ceil(224/148) = 2` waves and the same 75.7 % utilisation. Everything
measurable was measured and none of it moves:

| `M=32 N=14336 K=5120` | cuBLAS | `solo_s1` | `solo_k2_s1` | `solo_a32_s1` | `vwide_s1` | `narrow_s1` |
|---|---:|---:|---:|---:|---:|---:|
| µs | **24.64** | **27.98** | 28.43 | 28.11 | 30.82 | 34.30 |

and the slot sweep confirms the balanced grid: 112 slots 27.82, 148 slots 27.87, 74 slots 38.53,
56 slots 38.18. **The burst-length hypothesis is refuted**: `solo_k2` holds the same bytes in flight
(3 stages of 64 KB against 6 of 32 KB) as 256-byte pieces instead of 128-byte ones and is 1.6 %
*worse*. A 2-CTA `solo` is refuted in closed form — a 128×128 pair tile is 112 pairs, which the
balanced rule runs as two waves of 56 slots, i.e. the same 112 busy SMs — and the cut tree is refuted
by §4.11's measurement. What is left is `BM` or `BN = 32` on one CTA, which needs the accumulator
layout §7 gap 4 describes, and a deeper pipeline, which aliasing cannot buy above `M = 8`.

### 4.11 Policy version 3, decided: the split is rejected on measurement

§7 gap 1 carried a 24-probe set and called it the highest-value thing left. It has been run — one
lease, `GPU-f8a4f1df`, `--mode probe`, `n = 10`, all four rows the replacement rule flips — and
**the answer is no, on every row.**

| row | M | published | S=2 whole tree | S=2 cut + fold | S=2 cut + combine | cuBLAS |
|---|---:|---:|---:|---:|---:|---:|
| **A** `N=5120 K=14336` | 1 | **30.94** | 30.93 | 36.80 | 37.17 | 30.80 |
| | 8 | **31.62** | 31.62 | 37.97 | 37.41 | 29.95 |
| | 32 | 42.35 | 42.16 | 40.45 | **38.67** | 30.77 |
| | 512 | **75.97** | 75.97 | — | — | 48.05 |
| | 4096 | **420.5** | 423.1 | — | — | 361.1 |
| **C** `N=14336 K=5120` | 1 | **25.58** | 27.99 | 30.99 | — | 29.55 |
| | 8 | **26.29** | 27.98 | 32.50 | — | 29.60 |
| | 32 | **27.92** | 28.06 | 36.64 | — | 24.62 |
| | 512 | **56.91** | 57.60 | — | — | 59.06 |
| | 4096 | **357.8** | 365.9 | — | — | 366.5 |
| **B** `N=24576 K=4096` | 1 | **34.02** | 38.27 | 39.98 | — | 38.30 |
| | 8 | **34.58** | 38.38 | 42.77 | — | 39.79 |
| | 32 | 38.93 | **38.86** | 51.58 | — | 34.53 |
| | 512 | **68.72** | 70.38 | — | — | 68.88 |
| **D** `N=34816 K=5120` | 1 | **54.67** | 57.76 | 61.15 | — | 58.29 |
| | 8 | **55.17** | 58.10 | 63.95 | — | 59.06 |
| | 32 | **58.56** | 58.72 | 72.90 | — | 60.22 |
| | 512 | **113.1** | 114.1 | — | — | 115.2 |

**Table digest `c034b3598c92ca060ea35c9d`, policy version 2, unchanged — and now for a measured
reason on all four rows rather than for lack of one.**

* **The 11.2 % that gap 1 rested on is gone, and a scheduling change took it.** §4.6 measured the cut
  tree at 36.83 against the published plan's 41.47 on row A at `M=1`. The published plan is now
  **30.94** (§4.9), so the same cut tree is **19 % worse** than what it was supposed to beat. The gain
  was bought with no arithmetic at all.
* **On rows B, C and D the split loses at decode too**, by 4–12 % at `M ≤ 8` — which is the regime it
  was supposed to serve — and by 0.9–2.4 % at prefill. The replacement rule flips exactly these four,
  so it is refuted on three of them outright.
* **Reading `decode_clusters` off the family §4.5 selects, which gap 1 suspected it would need, fixes
  two of the three and not the third.** With `solo`'s `ceil(N/128)` tiles over 148 SMs,
  `ceil(clusters·S/slots)·(K/S)` is flat for C (5120 → 5120) and for D (10240 → 10240), so a
  family-aware rule would not split them; for B it still falls (8192 → 6144) and B measures 12 %
  worse at `M=1`. One wrong row in four is not a rule.
* **The one place a split would still pay is row A at `M = 32`**, where a cut tree with the *combine
  kernel* is 38.67 against 42.35 (8.7 %) — and `S` may not read `M`, so buying that costs 30.93 → also
  free at `M ≤ 8`, 0.6 % at `M = 4096`, and a rule that flips three rows measured worse. It is
  recorded in §7 gap 1 as the one open lever with a positive regret and no rule to justify it.

Along the way this run also confirms §4.6's ordering for the third time: the in-kernel fold beats the
combine kernel at `M = 1` (36.80 against 37.17 on row A) and loses above it (40.45 against 38.67 at
`M = 32`).

### 4.12 The metric of record, re-derived, and the RL matrix — round 4's primary table (superseded by §4.22)

**This section supersedes §4.2 as the record.** §4.2's twelve rows were measured on three `(N, K)`
that turned out to be unrepresentative: across the example models' real weight shapes at their
deployed TP degrees, at the token counts an RL deployment actually runs, the kernel is behind
cuBLAS on most rows. §4.2 is kept for the decode rows (`M ≤ 32`) and for history.

#### The harness: `--mode record`

§7 gap 12 said the three-provider CUPTI cycle charges our kernel ~0.3 µs more than a
single-provider block. Before trusting any ratio this round built a mode whose fairness can be
checked, not argued (`benchmark.py`, "record mode"):

* **Attribution is positional, not by kernel name.** A fixed torch witness kernel runs before
  *every* call, and the schedule is known, so the kernels between two witnesses are one call of a
  known provider. That makes the **control** possible: two labels bound to the *same* callable
  must read 1.000. No kernel can fake that.
* **Single-provider blocks** of `inner` calls, block order rotated every round and reversed on odd
  rounds, over a rotation whose membership is fixed.
* **Three witness forms, differing in one variable.** `warm`: a one-element `add_`, so L2 survives.
  `cold`: a 253 MiB `add_` (twice the 126 MiB L2), so the call starts cold and the L2 is full of
  *dirty* lines. `coldclean`: a 253 MiB read-only `max`, cold with clean lines.
* **Device-health gates** (after the hazard report that a B200 was leased at 67 C with its SM
  clock collapsed to 195 MHz): NVML is read before anything is timed, and the run refuses a
  thermal-throttle bit or a temperature above 45 C *at entry*. Mid-sweep only the throttle bit and
  a 75 C ceiling refuse; `SwPowerCap` at 48–55 C is the card's real operating point and is
  recorded, not refused. The first version used 45 C mid-sweep and wrongly refused 72 of 271 rows
  on a card whose clock never left 1965 MHz. In the cold modes, **every call whose bracketing
  witness moved more than 3 % from the run's median is dropped**, for every provider alike. The
  review's caveat applies: the 253 MiB witness reads HBM bandwidth, which is clock-fixed, so this
  gate catches thermal and neighbour excursions and not an SM-clock step. The before/after NVML
  clock is recorded on every row for that.

**Validation.** Controls, n = 60 per label, three devices: `warm` 1.0054, 0.9989, 1.0000, 1.0055,
1.0000; `cold` 0.9956, 0.9983, 1.0022, 0.9955, 1.0026, 0.9956; `coldclean` 0.9950, 1.0001,
1.0042, 0.9979. Every mode is exchangeable to **±0.5 %**, which is the noise floor of a
sub-10 µs ratio here. One false start is on the record: before a witness preceded every call (one
marker per block only), `warm` read 1.019, so a block-only design is *not* unbiased.

**The bias, per mode** (`M=512 N=1152 K=2048`, ours ÷ cuBLAS, same lease unless noted):

| mode | ratio |
|---|---:|
| old `cupti`, three-provider cycle | 1.080 |
| old `cupti`, two-provider cycle | 1.073 |
| `record/warm`, blocks of 10 | 1.043 – 1.051 |
| `record/warm`, strict alternation (`inner = 1`) | 1.028 (blocks 1.029, same lease) |
| `record/coldclean` | 1.015 – 1.036 |
| **`record/cold`** — two-member and three-member rotations | **1.071 – 1.088** (1.0835 vs 1.0875: membership does not matter) |

What this settles and what it does not:

1. **Alternation costs nothing once attribution is positional.** Strict alternation and blocks
   read 1.028 and 1.029 in one lease. The old `cupti` mode's extra ~0.3 µs belongs to that mode —
   it segments by a change of kernel name and synchronises differently — not to alternation.
   **Gap 12 is closed** in the sense that the record mode no longer carries it. The review's point
   stands that the old cycle was *not* L2-cold (all providers share one 8 MB working set against a
   126 MB L2), so the cycle and `cold` happen to agree in magnitude and not by mechanism.
2. **The cache condition moves a sub-10 µs ratio by up to 5 %, and it is two variables.** Cold
   against warm is first-touch: it is 21 % of both providers' time at `M = 256`, 3 % at
   `M = 16384`, and symmetric between them (the median difference of the two providers' deltas is
   ≤ 0.044 at every M). Dirty against clean L2 costs *us* 2–3 % more than cuBLAS at `M=512 N=1152`
   and nothing at `N=4096`.
3. **The record is `record/cold`, with `warm` reported beside it.** A served layer's weight is
   never L2-resident (a 7B model at TP4 streams ~1.75 GB through 126 MB per forward). Its L2 does
   hold the previous op's output dirty, which `cold` over-states, so on sub-10 µs rows the truth
   is between `cold` and `coldclean`. The record chooses the harsher bound, and that is stated as
   a bias against this kernel of up to ~3 % on those rows.

**`1.08x` at `M=512 N=1152` is real.** It reads 1.05–1.09 cold, 1.03–1.05 warm and 1.02–1.04
clean. It is above cuBLAS under every mode.

#### The RL matrix

`M ∈ {256, 512, 1024, 2048, 4096, 8192, 16384}` × every bf16 dense weight the example models present
at a deployed TP (`benchmark.RL_CENSUS`, 40 sites, 39 served). "Deployed" is not one number in
this tree: Qwen3.5-35B-A3B has trainer TP4 and vLLM engine TP8
(`examples/production/run_verl_qwen35_dapo.py` as of `e789fd0e`); MiMo-7B TP4 (its README); GLM-4.7-Flash TP1 and TP2
qualified (TP8 is impossible, 20 MLA heads); Qwen3.5-9B declares none, so TP1 and TP4 bracket it.
Row-parallel sites (`attn.o`, `*.fc2`) are included. `mimo.mlp.fc2@tp4` (`K = 2752`) is declined by
§1.4 and served by the incumbent.

**Before this round's changes** (`GPU-f8a4f1df`, the old plan rule): **22 of 273 rows at or below
cuBLAS under `cold`, median 1.093; 44 under `warm`, median 1.078.** Worst 1.50
(`M=1024 N=2560 K=4096`, `qwen9b.attn.qkv@tp4`).

**After** (the cost-model rule of §4.14 and the families of §4.13). Record lease
`GPU-e56ad157-72b3-2e86-4cd9-5769dc1f229c`, exit 0, not contaminated, n = 40 per provider per mode,
271 calls of ~22 000 dropped on witness drift, 27–52 C, `SwPowerCap` only. The second-device
confirmation (`GPU-feda1f0f`, its own clean lease, `cold`, 218 calls dropped) is the value after the
slash in each cell:

Each cell: cold ratio (warm ratio) / second-device cold ratio. Ratio = ours ÷ cuBLAS kernel time. **Bold** = above 1.00 under `cold`.

| model.site@TP | N | K | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
|---|---:|---:|---|---|---|---|---|---|---|
| `qwen35b.attn.qkv@tp4` | 2304 | 2048 | **1.096** (1.029) / 1.106 | **1.268** (1.213) / 1.277 | 1.000 (0.965) / 1.015 | **1.059** (1.058) / 1.059 | **1.061** (1.074) / 1.069 | **1.077** (1.102) / 1.077 | **1.091** (1.091) / 1.091 |
| `qwen35b.gdn.in_proj@tp4` | 3088 | 2048 | **1.194** (1.106) / 1.196 | **1.035** (1.045) / 1.054 | **1.070** (1.075) / 1.088 | **1.098** (1.080) / 1.113 | **1.070** (1.067) / 1.076 | **1.081** (1.090) / 1.084 | **1.084** (1.045) / 1.087 |
| `qwen35b.shexp.fc1@tp4` | 256 | 2048 | **1.099** (1.045) / 1.117 | **1.060** (1.042) / 1.082 | **1.065** (1.061) / 1.083 | **1.094** (1.086) / 1.104 | **1.177** (1.095) / 1.168 | **1.104** (1.056) / 1.097 | **1.058** (1.039) / 1.058 |
| `qwen35b.attn.o+gdn.out@tp4` | 2048 | 1024 | **1.057** (1.120) / 1.059 | **1.149** (1.115) / 1.180 | **1.111** (1.112) / 1.120 | **1.063** (1.074) / 1.077 | **1.107** (1.102) / 1.118 | **1.130** (1.085) / 1.142 | **1.160** (1.180) / 1.161 |
| `qwen35b.lm_head@tp4` | 62080 | 2048 | **1.012** (1.007) / 1.016 | **1.033** (1.005) / 1.041 | 0.983 (0.966) / 0.986 | **1.029** (1.000) / 1.030 | **1.014** (0.995) / 1.017 | **1.022** (1.024) / 1.019 | **1.047** (1.035) / 0.942 |
| `qwen35b.attn.qkv@tp8` | 1152 | 2048 | **1.097** (1.025) / 1.109 | **1.064** (1.053) / 1.086 | **1.266** (1.222) / 1.274 | 0.991 (0.984) / 1.004 | **1.060** (1.031) / 1.052 | **1.030** (1.023) / 1.025 | 0.954 (1.020) / 0.952 |
| `qwen35b.gdn.in_proj@tp8` | 1544 | 2048 | **1.059** (1.015) / 1.076 | **1.303** (1.258) / 1.315 | **1.114** (1.047) / 1.121 | **1.090** (1.064) / 1.100 | **1.141** (1.102) / 1.151 | **1.183** (1.163) / 1.184 | **1.196** (1.196) / 1.195 |
| `qwen35b.shexp.fc1@tp8` | 128 | 2048 | 0.713 (0.776) / 0.733 | **1.093** (1.039) / 1.091 | **1.094** (1.029) / 1.090 | **1.097** (1.064) / 1.106 | **1.099** (1.020) / 1.083 | **1.208** (1.161) / 1.230 | **1.059** (1.007) / 1.049 |
| `qwen35b.attn.o+gdn.out@tp8` | 2048 | 512 | **1.126** (1.230) / 1.137 | **1.149** (1.156) / 1.144 | **1.120** (1.110) / 1.155 | **1.068** (1.102) / 1.104 | **1.017** (1.020) / 1.039 | **1.119** (1.063) / 1.132 | **1.049** (1.026) / 1.048 |
| `qwen35b.lm_head@tp8` | 31040 | 2048 | 0.967 (0.968) / 0.979 | 0.981 (0.993) / 0.988 | **1.019** (1.019) / 1.024 | 0.930 (0.925) / 0.939 | **1.008** (0.993) / 1.007 | 0.992 (1.003) / 0.980 | **1.014** (0.930) / 1.025 |
| `qwen9b.attn.qkv@tp1` | 10240 | 4096 | **1.217** (1.218) / 1.189 | **1.184** (1.255) / 1.190 | 0.942 (0.937) / 0.945 | 0.981 (0.970) / 0.987 | **1.011** (0.992) / 1.013 | **1.020** (1.009) / 1.016 | **1.024** (1.012) / 1.018 |
| `qwen9b.gdn.in_proj@tp1` | 12352 | 4096 | **1.023** (1.027) / 1.049 | 0.972 (0.984) / 0.986 | **1.013** (1.002) / 1.018 | **1.021** (1.012) / 1.024 | **1.016** (0.991) / 1.012 | **1.024** (1.005) / 1.016 | 0.997 (1.030) / 1.027 |
| `qwen9b.mlp.fc1@tp1` | 24576 | 4096 | **1.029** (1.014) / 1.027 | **1.027** (1.010) / 1.024 | 0.973 (0.966) / 0.973 | **1.025** (1.008) / 1.029 | **1.004** (0.994) / 1.002 | 0.940 (1.008) / 1.049 | 0.935 (0.909) / 0.940 |
| `qwen9b.attn.o+gdn.out@tp1` | 4096 | 4096 | **1.229** (1.238) / 1.229 | 0.997 (1.028) / 1.020 | **1.018** (1.008) / 1.021 | **1.004** (1.006) / 1.031 | **1.014** (0.978) / 1.017 | **1.022** (1.005) / 1.022 | **1.017** (1.012) / 1.016 |
| `qwen9b.mlp.fc2@tp1` | 4096 | 12288 | **1.067** (1.100) / 1.074 | 0.979 (0.978) / 0.984 | **1.009** (0.997) / 1.011 | **1.022** (1.031) / 1.020 | **1.052** (1.073) / 1.053 | 0.985 (1.004) / 0.993 | **1.050** (1.014) / 1.054 |
| `qwen9b.lm_head@tp1` | 248320 | 4096 | 0.931 (0.943) / 0.929 | **1.049** / 1.020 | **1.150** (1.029) / 1.041 | **1.034** (1.031) / 1.047 | **1.042** (1.020) / 1.038 | **1.068** (1.075) / 1.039 | **1.101** (1.177) / 1.102 |
| `qwen9b.attn.qkv@tp4` | 2560 | 4096 | **1.336** (1.301) / 1.359 | **1.178** (1.214) / 1.198 | **1.203** (1.206) / 1.213 | **1.226** (1.216) / 1.218 | **1.179** (1.127) / 1.180 | **1.009** (1.008) / 1.010 | **1.018** (1.015) / 1.022 |
| `qwen9b.gdn.in_proj@tp4` | 3088 | 4096 | **1.201** (1.101) / 1.206 | **1.022** (1.015) / 1.028 | **1.105** (1.063) / 1.106 | **1.104** (1.080) / 1.111 | **1.062** (1.074) / 1.060 | **1.006** (0.985) / 1.010 | **1.003** (0.993) / 1.013 |
| `qwen9b.mlp.fc1@tp4` | 6144 | 4096 | **1.147** (1.139) / 1.144 | **1.008** (0.974) / 1.015 | 0.986 (0.968) / 1.002 | **1.012** (1.008) / 1.024 | 0.960 (0.948) / 0.962 | **1.023** (1.009) / 1.018 | **1.011** (1.018) / 1.030 |
| `qwen9b.attn.o+gdn.out@tp4` | 4096 | 1024 | **1.199** (1.186) / 1.218 | **1.109** (1.122) / 1.126 | **1.052** (1.048) / 1.062 | **1.057** (1.026) / 1.075 | **1.088** (1.010) / 1.099 | **1.050** (1.043) / 1.064 | **1.041** (1.022) / 1.042 |
| `qwen9b.mlp.fc2@tp4` | 4096 | 3072 | **1.235** (1.195) / 1.244 | **1.017** (1.039) / 1.050 | **1.018** (1.014) / 1.031 | **1.012** (1.021) / 1.034 | **1.014** (0.977) / 1.025 | **1.020** (1.007) / 1.020 | **1.019** (1.008) / 1.014 |
| `qwen9b.lm_head@tp4` | 62080 | 4096 | 0.996 (0.981) / 0.999 | **1.010** (0.982) / 1.010 | 0.998 (0.977) / 0.997 | **1.008** (1.006) / 1.038 | 0.883 (1.024) / 1.050 | **1.064** (0.980) / 1.030 | 0.987 (1.020) / 1.029 |
| `glm.mla.q_down@tp1/2` | 768 | 2048 | **1.096** (1.065) / 1.100 | **1.014** (0.971) / 1.037 | **1.251** (1.261) / 1.278 | **1.150** (1.178) / 1.157 | **1.031** (1.003) / 1.064 | **1.028** (1.014) / 1.041 | **1.038** (1.070) / 1.050 |
| `glm.mla.kv_down@tp1/2` | 576 | 2048 | **1.123** (1.069) / 1.136 | **1.085** (1.050) / 1.087 | **1.018** (0.987) / 1.037 | **1.184** (1.211) / 1.193 | **1.327** (1.276) / 1.336 | **1.457** (1.348) / 1.473 | **1.041** (1.046) / 1.044 |
| `glm.mla.q_up@tp1` | 5120 | 768 | **1.218** (1.251) / 1.246 | **1.161** (1.230) / 1.167 | **1.165** (1.222) / 1.186 | **1.130** (1.081) / 1.135 | **1.167** (1.075) / 1.169 | **1.068** (1.061) / 1.068 | **1.063** (1.069) / 1.065 |
| `glm.mlp.fc1@tp1` | 20480 | 2048 | **1.227** (1.237) / 1.231 | **1.004** (1.017) / 1.005 | **1.023** (0.992) / 1.041 | **1.024** (1.006) / 1.032 | **1.016** (0.988) / 1.016 | **1.016** (1.007) / 1.016 | **1.019** (1.009) / 0.996 |
| `glm.shexp.fc1@tp1` | 3072 | 2048 | **1.282** (1.295) / 1.303 | **1.142** (1.117) / 1.163 | **1.018** (1.011) / 1.023 | 0.997 (0.982) / 1.010 | **1.025** (1.008) / 1.040 | 0.989 (0.957) / 0.993 | **1.056** (1.032) / 1.058 |
| `glm.attn.o@tp1` | 2048 | 5120 | **1.081** (0.949) / 1.097 | **1.126** (1.084) / 1.133 | **1.018** (1.024) / 1.027 | **1.009** (1.010) / 1.023 | **1.003** (1.019) / 1.012 | **1.043** (1.042) / 1.042 | **1.049** (1.040) / 1.047 |
| `glm.mlp.fc2@tp1` | 2048 | 10240 | **1.067** (0.907) / 1.061 | **1.089** (1.085) / 1.100 | 0.980 (1.012) / 0.986 | **1.009** (1.001) / 1.017 | **1.008** (1.008) / 1.011 | **1.047** (1.054) / 1.049 | **1.021** (1.023) / 1.027 |
| `glm.lm_head@tp1` | 154880 | 2048 | **1.061** (1.064) / 1.065 | **1.033** (0.959) / 1.022 | **1.033** (1.003) / 1.022 | **1.037** (1.040) / 1.018 | 0.973 (0.898) / 0.958 | **1.023** (1.028) / 1.028 | **1.008** (1.047) / 1.032 |
| `glm.mla.q_up@tp2` | 2560 | 768 | **1.177** (1.226) / 1.210 | **1.201** (1.262) / 1.228 | **1.168** (1.226) / 1.178 | **1.207** (1.229) / 1.215 | **1.261** (1.189) / 1.275 | **1.108** (1.094) / 1.116 | **1.084** (1.085) / 1.085 |
| `glm.mlp.fc1@tp2` | 10240 | 2048 | **1.190** (1.241) / 1.210 | **1.236** (1.233) / 1.237 | **1.009** (0.991) / 1.011 | **1.007** (0.982) / 1.016 | **1.015** (0.999) / 1.020 | **1.018** (0.998) / 1.031 | **1.020** (1.007) / 1.019 |
| `glm.shexp.fc1@tp2` | 1536 | 2048 | **1.042** (0.988) / 1.061 | **1.280** (1.275) / 1.297 | **1.142** (1.183) / 1.181 | **1.019** (1.006) / 1.034 | **1.065** (1.046) / 1.074 | **1.064** (1.073) / 1.080 | **1.005** (0.996) / 1.009 |
| `glm.attn.o@tp2` | 2048 | 2560 | **1.105** (0.985) / 1.112 | **1.134** (1.107) / 1.153 | **1.059** (1.073) / 1.076 | **1.028** (1.028) / 1.040 | **1.037** (1.041) / 1.054 | **1.067** (1.021) / 1.080 | **1.074** (1.057) / 1.077 |
| `glm.mlp.fc2@tp2` | 2048 | 1536 | **1.101** (1.040) / 1.126 | **1.150** (1.087) / 1.170 | **1.082** (1.084) / 1.093 | **1.043** (1.057) / 1.063 | **1.084** (1.083) / 1.095 | **1.090** (1.052) / 1.102 | **1.120** (1.144) / 1.115 |
| `glm.lm_head@tp2` | 77440 | 2048 | **1.085** (1.115) / 1.082 | **1.115** (1.022) / 1.113 | **1.031** (0.986) / 1.024 | **1.026** (0.996) / 1.027 | 0.954 (0.995) / 1.011 | 0.943 (0.979) / 1.003 | **1.037** (1.032) / 1.047 |
| `mimo.attn.qkv@tp4` | 1536 | 4096 | **1.088** (0.969) / 1.089 | **1.355** (1.291) / 1.377 | **1.137** (1.160) / 1.149 | 0.996 (0.982) / 1.004 | **1.063** (1.019) / 1.074 | **1.034** (1.040) / 1.041 | 0.991 (0.988) / 0.989 |
| `mimo.mlp.fc1@tp4` | 5504 | 4096 | **1.130** (1.173) / 1.110 | 1.000 (1.049) / 0.995 | 0.956 (1.052) / 0.962 | 0.927 (0.925) / 0.925 | **1.009** (0.993) / 1.019 | **1.015** (0.999) / 1.017 | 0.944 (0.954) / 0.944 |
| `mimo.lm_head@tp4` | 37920 | 4096 | **1.004** (0.986) / 0.999 | **1.092** (1.038) / 1.085 | **1.030** (0.988) / 1.027 | **1.023** (1.012) / 1.026 | **1.017** (1.006) / 1.000 | **1.019** (1.008) / 0.964 | **1.001** (1.020) / 1.014 |

**Count, `cold` (the record): 38 of 273 at or below 1.00; median 1.043.** `warm`: 62 of 272, median 1.028.
Second device `GPU-feda1f0f-e1ab-30f7-dd6d-65c8ebe11acc`, 273 rows, `cold`: 30 at or below 1.00; per-row |difference| median 0.008, p90 0.024, max 0.167; 26 rows at or below 1.00 on both devices.


#### The 12-row foundation matrix and the census rows, restated under the record mode

Same lease as the RL matrix (`GPU-e56ad157`), n = 40. `old cupti` is §4.2's mode, measured this round on `GPU-feda1f0f`.

| M | N | K | plan | ours µs (cold) | cuBLAS µs | **cold** | warm | vs Triton (cold) | old `cupti` |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 1152 | 2048 | `narrow_al8_s2` | 6.53 | 12.58 | 0.519 | 0.444 | 0.288 | 0.431 |
| 32 | 1152 | 2048 | `narrow_s2` | 6.75 | 8.70 | 0.776 | 0.642 | 0.316 | 0.648 |
| 512 | 1152 | 2048 | `narrow_s2` | 7.20 | 6.72 | **1.071** | 1.043 | 0.356 | 1.080 |
| 4096 | 1152 | 2048 | `wide_s2` | 17.49 | 16.74 | **1.045** | 1.028 | 0.492 | 1.030 |
| 1 | 4096 | 4096 | `narrow_al8_s1` | 11.73 | 11.28 | **1.040** | 1.038 | 0.207 | 1.077 |
| 32 | 4096 | 4096 | `narrow_s1` | 12.51 | 11.33 | **1.104** | 0.772 | 0.234 | 0.832 |
| 512 | 4096 | 4096 | `wide_s1` | 18.21 | 18.06 | **1.008** | 1.016 | 0.467 | 1.032 |
| 4096 | 4096 | 4096 | `p192_s1` | 86.18 | 84.96 | **1.014** | 0.987 | 0.426 | 0.979 |
| 1 | 14336 | 5120 | `solo_al11_s1` | 33.73 | 37.28 | 0.905 | 0.862 | 0.307 | 0.856 |
| 32 | 14336 | 5120 | `solo_s1` | 36.64 | 32.57 | **1.125** | 1.123 | 0.377 | 1.125 |
| 512 | 14336 | 5120 | `vwide_s1` | 60.13 | 62.51 | 0.962 | 0.984 | 0.343 | 0.968 |
| 4096 | 14336 | 5120 | `vwide_s1` | 344.29 | 354.96 | 0.970 | 0.973 | 0.351 | 1.000 |
| 1 | 9216 | 2048 | `narrow_al8_s1` | 12.05 | 11.23 | **1.073** | 1.130 | — | — |
| 32 | 9216 | 2048 | `narrow_s1` | 12.35 | 10.82 | **1.142** | 1.309 | — | — |
| 512 | 9216 | 2048 | `vwide_s1` | 17.63 | 16.96 | **1.040** | 1.036 | — | — |
| 4096 | 9216 | 2048 | `vwide_s1` | 87.94 | 86.51 | **1.016** | 1.011 | — | — |
| 1 | 12352 | 2048 | `solo_al11_s1` | 14.78 | 17.95 | 0.824 | 0.656 | — | — |
| 32 | 12352 | 2048 | `solo_s1` | 15.68 | 14.00 | **1.120** | 1.065 | — | — |
| 4096 | 12352 | 2048 | `vwide_s1` | 117.78 | 115.97 | **1.016** | 0.996 | — | — |
| 1 | 24576 | 4096 | `solo_al11_s1` | 44.26 | 48.02 | 0.922 | 0.890 | — | — |
| 32 | 24576 | 4096 | `solo_s1` | 49.92 | 44.91 | **1.111** | 1.106 | — | — |
| 4096 | 24576 | 4096 | `vwide_s1` | 486.59 | 477.97 | **1.018** | 0.995 | — | — |
| 1 | 5120 | 14336 | `narrow_al8_s1` | 38.56 | 39.20 | 0.984 | 1.049 | — | — |
| 32 | 5120 | 14336 | `narrow_s1` | 52.03 | 37.89 | **1.373** | 1.364 | — | — |
| 4096 | 5120 | 14336 | `p192_s1` | 368.77 | 348.59 | **1.058** | 1.056 | — | — |

Foundation: **5 of 12 at or below cuBLAS under `cold`**: M=1 N=1152 0.519, M=32 N=1152 0.776, M=1 N=14336 0.905, M=512 N=14336 0.962 and M=4096 N=14336 0.970. The kernel is 2.0x–4.8x faster than the Triton incumbent on every row. Two rows moved with the new rule: `M=4096 N=4096` went from `wide` to `p192` (cold 1.014; the sweep had `wide` at 0.991, a model misrank, §4.14). `M=4096 N=5120 K=14336` went from `wide` to `p192` (1.058). `M=32 N=4096` is 0.772 warm and 1.104 cold, the largest cache sensitivity on the table: our decode tile gains far more than cuBLAS from an L2-resident weight.

**What causes the rows above 1.00** (all from measurements already in the record):

* **Not split-K.** cuBLAS launches exactly one kernel on 272 of 273 RL rows. The one split-K row
  (`M=256 N=128 K=2048`) is one we win at 0.71. Everywhere else cuBLAS beats us with a single
  unsplit chain in the same numerical class, so **the whole gap is schedule**, and closing it is
  not forbidden by the contract.
* **Quantisation, confirmed by a staircase.** At `N=2560 K=4096` on the 256×128 tile, `M = 768`
  takes 14.64 µs and `M = 1024` takes 24.72 µs, a 1.69x step for 33 % more work, then it is flat
  (25.10 at 1280, 26.03 at 1536). The 256×192 tile steps where its own count crosses a wave (19.46
  → 19.79 → 20.64, then 34.69 at 1536). The cost model predicts both staircases. The ratio tracks
  modelled utilisation: median 1.030 on rows above 90 %, 1.042 at 75–90 %, 1.167 at 60–75 %.
* **A residual ~3 % at full utilisation** that no tile touches. It matches the per-UMMA issue
  overhead (§4.8: ~27 clk per instruction against ~17 of tensor time on the narrow tile; 11 % of a
  256×256 instruction). Gap 4's dependent-issue hypothesis is not supported: `tall`, the only
  configuration with two interleaved accumulator chains, is 1.4–1.9x *slower* than `wide` at equal
  wave count. That comparison is confounded (4 stages against 8, twice the A bytes per stage), so
  the microbenchmark gap 4 names remains the clean test.
* **Short-K fill.** GLM `q_up` (`K = 768`) is 1.06–1.26 at every M. The cost model is blind to it
  because K cancels out of the argmin (§4.14).

### 4.13 The quantisation families

The epilogue's store subtile is 128 bytes, so BN must be a multiple of 64. `kSplitTmemN` (the
interleaved 2×2 accumulator atom `BM = 64` needs) is asserted to `BN == 64`. So a 128×128 **pair**
tile is new epilogue code, not an instantiation. Within those constraints this round compiled 17
new whole-tree configurations; all are bit-gated by the plan relation (1124/1124):

| config | tile | what it is for | verdict (best of 20 candidates on 275 RL rows) |
|---|---|---|---|
| `p64_s1/s2` | 256×64 pair, 8 stages | half of `wide`'s N granularity | best on 20 rows; **selected** by the rule |
| `p192_s1/s2`, `p192_st4_s1` | 256×192 pair, 6 / 4 stages | three store subtiles; N = 2560, 5504, 3088, 1536 quantise better | best on 72 rows, the most of any family; **selected** |
| `tall_s1/s2` | 512×128 pair, `kNumMWaves = 2` | the only two-accumulator configuration | **rejected**: 1.4–1.9x slower than `wide` at equal wave count, and dominated in closed form (`ceil(2t/74) ≤ 2·ceil(t/74)`) |
| `s256_s1/s2` | 128×256 single CTA | `vwide`'s tile on one SM | **rejected**: best on 1 row; dominated in closed form on the CTA count |
| `wide_k2_s1/s2`, `wide_st4_s1/s2` | 256×128, 128-deep K or 4 stages | the K = 768 fill | best on 1 row; not selectable by a K-blind rule (gap 14) |
| `wide_g2/g4_s1`, `vwide_g2/g4_s1` | raster group 2 / 4 against 16 | raster order per N | best on 54 rows, but worth a **median 0.1–0.2 %** and up to 15.6 % on a tail with many M tiles. Kept compiled and **not selected**: a rule would cover 2 of 5 families (gap 15) |
| `wide_mc1_s1` (2×2, A multicast), `wide_mc2_s1` (4×1, B multicast) | the cluster shape | re-measuring TileFoundry's rejection | **removed: they produce different bits** (below) |

**The cluster-shape axis is closed for a correctness reason.** Both multicast configurations give
**different bits** from the published plan at `M=1 N=1152 K=2048`, and `wide_mc2_s1` fails to launch
at `M=1 N=4096 K=4096`. They are bit-identical at `M ≥ 32`, which is luck, not proof. The cause: a
multicast cluster spans `kClusterM × kClusterN` tiles and overhangs the tile grid whenever the tile
counts do not divide. `Scheduler::tile` decides per *cluster*, so an out-of-range CTA still joins
the multicast transaction count. These paths were in the leaf all along. §6's "rejected on
performance" understated it: as written they are not correct. Gap 13.

### 4.14 The plan-selection rule

`_prefill_family` (M > 128) is now **argmin of `segments.tile_cost`** over
`{narrow, p64, wide, p192, vwide}`, with a fixed tie-break:

```
tiles = ceil(M / (BM·CTAs)) · ceil(N / BN);   waves = ceil(tiles / (148 / CTAs))
cost  = waves · (K/16) · (BM·CTAs·BN·32 / (CTAs · 7737) + 17)          # SM clocks
```

It reads only `(M, N)` and the split (K cancels) and has no per-weight entry. **The segment table
is untouched**: every candidate runs the published S as a whole tree, and the battery's
batch-composition relation proves a row's bits do not change with M.

Measured against the best of twenty compiled candidates on all 275 sweep rows (every row's
candidates paired in one lease; rows split over `GPU-087b0f09` and `GPU-e56ad157`): the rule
picks the measured-best family on **226 / 275**, is within 3 % of the oracle on **89 %** (the
review's bar was 90 %), and moves the sweep's median from 1.086 to 1.046 (oracle 1.038). Rejected
alternatives, with numbers: a max- or sum-traffic term at any physical HBM bandwidth (3–9 TB/s)
*lowers* agreement to 123–209 / 275. The old two-threshold rule gets 169 / 275, 69 % and 1.058. A
generated per-`(N, K, M-bucket)` table would fit better, but it says nothing about a weight nobody
measured.

**Where the rule is wrong** (7 of 156 changed rows got more than 3 % worse): it prefers `p192` at
`N = 4096`, where `4096 / 192` leaves a third-empty last tile. It costs 1.5 % at `M=4096 N=4096`
and **9 % at `M=8192 N=4096 K=4096`** (`qwen9b.attn.o@tp1`: `p192` 1.161 against `vwide` 1.073 in
the sweep). The decode rule (`M ≤ 128`) is unchanged.


### 4.15 Nsight Compute on the headline rows

This is `ncu --set full` under the lease, with `TMPDIR=$HOME/.ncu-tmp` (`docs/sm100-profiling.md`),
each row a separate process with no CUPTI profiler, a 256 MiB flush before each profiled call, and
clocks locked to base by ncu's default. Two rows profiled, ours against cuBLAS in the same process.

| row | provider | kernel | ncu µs | TMEM/tensor pipe busy | issue slots busy | L2 hit | DRAM thpt |
|---|---|---|---:|---:|---:|---:|---:|
| `M=1024 N=2560 K=4096` | ours | `p192_s1` (256×192 pair, 6 stages) | 24.03 | 45.7 % | 3.02 % | 75.9 % | 16.0 % |
| | cuBLAS | `nvjet_sm100_tst_144x128_64x8_1x2_2cta_h_bz_TNN`, 144 CTAs | 20.51 | 54.9 % | 3.69 % | 66.4 % | 18.7 % |
| `M=16384 N=24576 K=4096` | ours | `vwide_s1` (256×256 pair, 6 stages, persistent) | 2000.1 | 96.1 % | 4.08 % | 80.4 % | 17.6 % |
| | cuBLAS | `nvjet_sm100_tst_256x256_64x4_2x1_2cta_v_bz_TNT`, 6144 CTAs | 1940.1 | 93.1 % | 2.53 % | 75.8 % | 16.7 % |

What the counters say:

* **Memory is not the limiter on either row.** Our L2 hit rate is higher than cuBLAS's on both,
  and DRAM throughput is under 20 % for both providers.
* **On the quantisation row, cuBLAS has a tile we cannot express.** Its M tile is 144 rows on a
  144-CTA grid, a non-power-of-two height that fills the machine. Its tensor pipe is 55 % busy
  against our 46 %. That is §4.12's quantisation mechanism read off the hardware, and it bounds
  what any BN-only change can buy there (gap 16).
* **On the full-utilisation row, cuBLAS runs our exact tile** (256×256 pair, 2×1 cluster) and is
  3 % faster. Our tensor pipe is *busier* (96.1 % against 93.1 %) and we issue 61 % more
  instruction slots. So the residual ~3 % of §4.12 lives in the mainloop's instruction stream,
  not in quantisation, the pipeline depth or memory. This fits gap 4's issuer-SASS hypothesis
  (per-stage descriptor, barrier and scheduler instructions) better than the dependent-issue one.
  cuBLAS's 4 stages against our 6 also say depth is not what it spends.
* Per-warp-role stall reasons were not separable with `--set full`: warp roles are not a
  counter dimension. It needs source-level PC sampling, which is not taken this round.

**A fault under instrumentation, recorded rather than explained.** Kernel replay of `narrow_s2`
(`M=512 N=1152`), `wide_s1` (`M=512 N=4096`) and `wide_s2` (`M=4096 N=1152`) fails in the SW-counter
pass with `cudaErrorMisalignedAddress` (716). Application replay of the same three fails on its
first pass. `p192_s1` and `vwide_s1` profile cleanly under both. The same configurations pass
1124/1124 bitwise plan comparisons, 100/100 accuracy cases and graph replay uninstrumented, so this
is either ncu's SASS patching or a latent misalignment the instrumentation exposes. Gap 18.

### 4.16 Round 5, step 0: compute-sanitizer, and the two latent bugs (gaps 18 and 13), fixed

**Nothing else in round 5 started before this section's gate passed.** Driver:
`torch.cuda.synchronize()`, and with `--check` a bitwise comparison against another compiled plan at
the same split. No CUPTI, no profiler. (It is not named `*_gpu.py` because
`checks/tests/test_gpu_battery_manifest_cpu.py` requires every such file to be a registered battery.)
`/usr/local/cuda-13.2/bin/compute-sanitizer`, lease outside the tool, thermal gate at entry.

#### The sanitizer table

| tool | config | M, N, K | before the fix (lease `0357d9ba`, `GPU-ef5a8300`, 23–25 C; `narrow_s2` on `GPU-51c31609`) | after (lease `10877a78`, `GPU-f8a4f1df`, 24–27 C) |
|---|---|---|---|---|
| memcheck | `narrow_s2` | 512, 1152, 2048 | 0 errors, bit-identical | 0 errors, bit-identical |
| memcheck | `wide_s1` | 512, 4096, 4096 | 0 errors | 0 errors |
| memcheck | `wide_s2` | 4096, 1152, 2048 | 0 errors | 0 errors |
| memcheck | `p192_s1` (control) | 1024, 2560, 4096 | 0 errors | 0 errors |
| memcheck | `vwide_s1` (control) | 512, 14336, 5120 | 0 errors | 0 errors |
| synccheck | all five | as above | 0 errors | not re-run (no barrier was added on the pair path) |
| racecheck | all five | as above | 4 hazards each, identical on all five | the same 4 |
| memcheck + synccheck | `wide_mc1_s1`, `wide_mc2_s1` | 1, 1152, 2048 and (mc2) 1, 4096, 4096 | (not compiled) | 0 errors, bit-identical (lease `ab823bbc`, `GPU-feda1f0f`, 27–30 C) |

The racecheck reports are not this kernel's: two are inside the `tcgen05.alloc` lowering (SASS:
`UTCATOMSWS.2CTA.FIND_AND_SET` plus a protocol on the driver-reserved shared window at 0x40–0x400;
the dynamic shared memory starts at 0x400), and two are the allocation's write of the tensor-memory
base into our slot against the epilogue's read of it, which is ordered through a `tcgen05.commit` →
mbarrier chain racecheck does not model. They are the same on the two configurations that never
faulted, so they discriminate nothing.

#### Gap 18: the ncu `cudaErrorMisalignedAddress` was a real race, in the prologue

The sanitizer was clean, so the fault was read off the SASS of `narrow_s2`. The `PRO 6` prologue did
this, per CTA of a pair:

1. warp 2 stores a 0xffffffff **sentinel** into the tensor-memory-address slot (`STS` at 0x450);
2. `barrier.cluster.arrive` (0x4b0);
3. warp 2 runs the `cta_group::2` allocation **between the arrive and the wait** (0x610) — the
   hoisting that `TG_PRO 6` measured at 0.47–0.64 µs;
4. `barrier.cluster.wait`; the issuer spins until the slot is not the sentinel.

The 2-CTA allocation is lowered to a pair protocol in which the **first** CTA to allocate writes
**both** CTAs' slots: its own with `STS` and its peer's with a remote `STAS` (0x7b0). Nothing orders
that remote write after the peer's own sentinel store: the peer may not have reached step 1 yet.
A late peer then overwrites the address it was just given with the sentinel. Its own,
second-arriver half of the protocol reads 0xffffffff back (`LDS` at 0x8a0) and stores 0xffffffe0 as
its tensor-memory base, and its epilogue's first `tcgen05.ld` faults as misaligned. The non-leader
CTA has no issuer spin, so nothing hangs first. ncu's per-instruction instrumentation skews the two
CTAs' prologues by far more than hardware co-scheduling does, which is why it showed up there and
nowhere else.

**Proof by construction, not by argument.** Two scratch builds of the same sources with one change,
`-DISOEXEC_MM_SM100_SKEW_PROBE`, which spins the odd CTA of a pair for 200 000 clocks (~100 µs) at
the top of warp 2, before its arrive (lease `c9c08165` / `ab823bbc`, `GPU-f8a4f1df` / `GPU-feda1f0f`):

| prologue | `narrow_s2` | `wide_s1` | `wide_s2` | `p192_s1` | `vwide_s1` | `narrow_al8_s1` (M=1) |
|---|---|---|---|---|---|---|
| round 4 (sentinel) | 3/3 misaligned | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| round 5 (fixed) | 3/3 clean, bit-identical | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |

So the two "clean controls" of §4.15 were not immune, only luckier, and the decode workhorse was
exposed too. Uninstrumented it needs a peer that starts late by more than the arrive→alloc gap, which
co-scheduled cluster launch makes rare. Rare is not impossible on a shared machine.

**The fix** (`csrc/mm_sm100_leaf.cuh`, prologue): no sentinel. What remains is CUTLASS's own
protocol: `tcgen05.alloc` returns with the slot written (both halves of the lowering end in a
synchronous `STS` by the calling warp), then `tcgen05.fence::before_thread_sync`, the named barrier
the issuer already shares with warp 2, and the issuer's `tcgen05.fence::after_thread_sync` before it
reads the slot. The hoisting of `PRO 6` is kept.

**ncu, before and after.** One ncu invocation per lease. ncu's start-up helper appears as a foreign
GPU PID that is already gone from `/proc`, so two invocations in one lease are flagged 75. Before
(round-4 build): `narrow_s2` faulted under `--set full` (LaunchFailed), `--section SourceCounters`
(LaunchFailed) and `--replay-mode application` (misaligned address, pass 1), and completed under
`--set basic` (9 passes, though it failed it in an earlier, contaminated run) and
`--cache-control none --clock-control none` (40 passes). `wide_s1` faulted under `--set basic` and
completed `--set full` and `SourceCounters`. A fault that comes and goes with the instrumentation is
a race, not a patching artifact. After: **27 of 27** runs clean — `narrow_s2`, `wide_s1` and
`wide_s2` × {`--set full`, `--set basic`, `--section SourceCounters`} × 3, all passes completing.

#### Gap 13: the multicast configurations, fixed and back under the plan relation

`wide_mc1_s1` (2×2 cluster, A multicast) and `wide_mc2_s1` (4×1, B multicast) are re-added to the
`ENTRY` table and to `segments._CONFIGS`. They are not members of `_TILE_GEOM`, so the plan rule
never chooses them. The defect was not the transaction count. A TMA box that is wholly out of bounds
still completes its full byte count, so an out-of-range CTA's `expect_tx` was always right. The
defect was the **exit**. In a four-CTA cluster each pair's issuer multicasts its stage-release
`tcgen05.commit` onto the empty barriers of all four CTAs. Nothing kept a pair that finished first
from exiting while the other pair's last commit was still in flight towards its shared memory, which
the SM may already have handed to the next CTA. The pair configurations have no such traffic: their
only cross-CTA writes are ordered by the dealloc rendezvous. Fixes, all in the leaf and the runner:

* one releasing cluster barrier at the end of the kernel, compiled only when `kClusterCTAs > kMulti`;
* a per-CTA `tile_live` predicate (`mb·BM < M && nb·BN < N`) on the epilogue's store, multicast
  configurations only (the TMA would drop the box, but this makes it a property of the kernel);
* `Runner::run` caps a four-CTA cluster's persistent slots at `cudaOccupancyMaxActiveClusters`, so
  a grid never asks for more clusters than one GPC-constrained wave can hold.

Result (lease `ab823bbc`): bit-identical to the reference plan on **20 of 20** probes, 2 repeats
each of `mc1`/`mc2` at `(1, 1152, 2048)`, `(1, 4096, 4096)` (mc2 used to fail to launch here),
`(32, 1152|4096, ·)`, `(512, 4096, 4096)`, `(4096, 1152, 2048)` and `(16384, 24576, 4096)`, plus the
battery's plan relation below. Speed (step 0's single record-mode probe) is not measured.
§6 records TileFoundry's rejection on performance, and this round spends its measurement budget on
steps 2–6. They stay compiled, gated and unselected.

#### The gate

Full battery on the step-0 build (lease `365ff9d2`, `GPU-51c31609`, 30–33 C, not contaminated,
108 configurations, profile `a590a19e6b68b7a2`): **100/100** accuracy, **28/28** unsplit ==
cuBLAS bitwise, batch composition **24/24**, plan relation **1156/1156** (1124 + 32 multicast
comparisons), grid **40/40**, graph **8/8**, merge **16/16**. `test_contract_cpu.py` 20/20.
`ptxas`: STACK 0 and LOCAL 0 on all 112 functions.

### 4.17 Round 5, step 1: the four entry points the collectives track is owed (pik README §3.6)

All four are **execution modes**. None of them moves the tree, a segment chain, the published table or
its digest (`c034b3598c92ca060ea35c9d` before and after). The relations below prove the values they
expose are exactly the tree's own nodes.

```python
ops.run_plan(a, b, plan, *, out=None, workspace=None, slots=0,
             root_dtype=torch.bfloat16,   # float32: the [M, N] fp32 root of the whole tree
             combine=True,                # False: publish only, returns [groups, M, N]
             leaf_dtype=torch.float32)    # bfloat16 (with combine=False, spc == 1): bf16 leaves
ext.run(config_id, a, b, c, workspace, counter, segment_k, groups, slots_override=0,
        combine=True, publish_bf16=False)
segments.EXECUTION_ALIGN == 16;  segments.execution_supported(K, N, segment_k)
segments.publishing_twin(plan);  segments.root_plans(M, K, N, split)
```

* **(a) fp32 root.** `root_dtype=torch.float32` runs `segments.publishing_twin(plan)`: the same tile
  at PART 1 with `spc == split` and `groups == 1`, else that family's base, else any whole-tree
  publisher, since every legal plan has the same bits. No combine kernel runs, and the `[1, M, N]`
  workspace *is* the root. `ext.run` now admits `groups == 1` for PART 1 when `combine=False`. Eight
  publishing twins were added so a root exists wherever a whole tree does: `p64_s1/s2_part`,
  `p192_s1/s2_part`, `vwide_s2_part`, `wide_s4_part`, `narrow_s8_part`, `solo_s2_part`. The last
  three give pik's `m_leaves ∈ {4, 8}` a one-kernel form. A cut plan (`spc < split`) is refused:
  its root is not on one CTA.
* **(b) publish only.** `combine=False` on a COMBINE-mode plan: no `launch_combine`, C is neither
  read nor written (the binding accepts any tensor for it), and the call returns the
  `[groups, M, N]` workspace. FOLD plans are refused in this mode.
* **(c) bf16 leaves.** `leaf_dtype=torch.bfloat16, combine=False` sets `Params::publish_bf16`. The
  PART-1 epilogue rounds each published root with the recipe's own `__float22bfloat162_rn` and
  stores 8 bf16 per `uint4`, into a bf16 workspace. `spc > 1` is refused in `run_plan` *and* in the
  binding: the published root would be an internal tree node.
* **(d) segments below 256, both levels (d1 and d2).** An execution segment is any multiple of 16,
  the UMMA K. The leaf takes `seg_k`, `kb_full = seg_k / kBlockK` and
  `tail_ummas = (seg_k % kBlockK) / 16`. The producer fetches each segment from its *own* first K
  element, so a tail block's extra columns are the next segment's real data, or TMA zero-fill past
  K. The issuer multiplies only the `tail_ummas` UMMAs of the tail block (a separately unrolled
  branch, so the whole-block path is unchanged). The chain is exactly `seg_k / 16` UMMAs in
  ascending K. `plans_at_split` filters on `EXECUTION_ALIGN` and on `groups ∈ {1, 2, 4, 8}`; the
  `kBlockK` per configuration no longer constrains it. `SEGMENT_ALIGN = 256` and
  `MIN_SEGMENT_K = 512` are untouched: `supported(5504, 4096)` is still `False` (policy), and
  `execution_supported(5504, 4096, 1376)` is `True` (execution).

**The relations** (`tests/mm_sm100_battery_gpu.py` sections 9–12; full battery, lease `0dbc8dc0`,
`GPU-51c31609`, 29–36 C, not contaminated, 116 configurations, profile `70c7594f56d8720c`):

| # | relation | comparisons | failed |
|---|---|---:|---:|
| 9 | `bf16_rne(root) == run_plan(a, b, plan)` and the root plan-invariant (every twin, A height, slots 0/1/37), 4 shapes × M ∈ {1, 32, 512, 4096} × {normal, wide}, plus the production plan's twin | 338 | 0 |
| 10 | publish-only workspace == combine=True workspace bitwise, a sentinel-filled C untouched, the host tree over it == the combined output (M ≤ 512), every COMBINE plan at S = 2, 4 | 400 | 0 |
| 11 | `bf16_leaf[g] == bf16_rne(fp32_leaf[g])` for every g, plan-invariant across families, S = 1, 2, 4 | 420 | 0 |
| 12 | segment_k ∈ {1376 (K 5504 and 2752), 1040 (= 16·65: a tail on every K block, 64/128/256), 64 (K 128), 16 (K 256)}: plan invariance over every compiled plan (K blocks 64 and 256 have different tails), the fp32 root, and **leaf g == the unsplit chain of the contiguous slice [g·seg_k, (g+1)·seg_k)** (tail = next segment's data vs TMA zero-fill, neither multiplied); split observable at some M | 491 | 0 |

The rest of the battery: plan relation **1284/1284** (the twins at S = 2/4 enter the cut-tree
comparisons), 100/100 accuracy, 28/28 cuBLAS bit-equality, 24/24, 40/40, 8/8, 16/16.
`test_contract_cpu.py` **25/25**: 5 new tests, among them the ENTRY ↔ `_CONFIGS` mirror parsed from
the `.cu`, the execution-alignment split from policy, publishing twins for every prefill family and
every production plan, and the `run_plan` signature. `integration.record()` digest unchanged.
Not timed here: the collectives track times it inside pik.

### 4.18 Round 5, step 2: tile generality — BN in 16-multiples, the 2x2 atom at any BN

#### 2.1 cuBLAS's tile at `M=1024 N=2560 K=4096`, read off the hardware

ncu launch statistics (lease on `GPU-ef5a8300`, 25 C) of
`nvjet_sm100_tst_144x128_64x8_1x2_2cta_h_bz_TNN`: grid **144 × 256 threads**, cluster size **2**
(`PolicySpread`), **213.33 KB** dynamic shared memory, 255 registers, 0.97 waves, 19.46 µs. Its SASS
issues `UTCHMMA.2CTA` with the immediate instruction descriptor **`0x10240490`**, which decodes
(`UMMA::InstrDescriptor`) to c_format F32, a/b BF16, both K-major, **N = 144, M = 256**. So it is a
256×144 **pair** tile, BM 128 per CTA, BN 144. `ceil(2560/144) = 18` N tiles × 4 pair rows =
72 pairs = 144 CTAs, one wave, `18·144 = 2592` (1.25 % phantom columns). 144 is a legal UMMA N for
`cta_group::2` (`N % 16 == 0`, CUTLASS `SM100_MMA_F16BF16_2x1SM_SS`). What stopped this package
expressing it was its own epilogue (128-byte store subtiles) and a `BN % 32` pair assert, not the
ISA. The coordinator's counter review (`docs/sm100-profiling-review.md` §1) independently found the
same tile on `M=512 N=5120 K=14336`, where `p192` puts 108 CTAs on 148 SMs and the whole 22 % gap
is idle SMs.

#### 2.2 The epilogue and the TMA store, generalised (`csrc/mm_sm100_leaf.cuh`, `mm_sm100_gemm.cu`)

* One epilogue warp's datapath quarter holds `kHalfN` output columns: the whole tile on the 4×1 atom,
  one column half on the interleaved 2×2 atom of the BM = 64 pair. CUTLASS
  `tmem_frg<…, 2>::make`, `M_MMA == 64`: rows → DPs 0–63, columns `[0, N/2)` there and `[N/2, N)` on
  DPs 64–127, for any N. The epilogue walks the quarter in **steps** of W ∈ {64, 32, 16} columns,
  as many 64s as fit and then at most one 32 and one 16, so every BN that is a multiple of 16 is
  expressible. A step of W columns is one TMA store box W bf16 wide, i.e. 128 / 64 / 32 bytes a row
  under `SWIZZLE_128B / 64B / 32B` (`bits[4, 4+b) ^= bits[7, 7+b)`). On the 2×2 atom a step is two
  boxes, one per column half, except when a whole half is one step of at most 32 columns: then both
  halves are one contiguous box, which is exactly the 64-wide box `narrow` always stored.
* One C tensor map per box width the tile uses (`kNeedCd64/32/16`, slot 0 the widest).
  `ParamsFor<C>` adds the extra maps only for tiles with more than one width, so every older
  configuration keeps its parameter block, its shared-memory map (`narrow_s1` 213 136 B, `wide_s1`
  229 616 B, unchanged) and its store schedule.
* Accumulator column stride `kAccN = round_up(kTmemN, 32)`: unchanged for every older tile (all
  multiples of 32), and keeps a 144- or 176-wide accumulator 32-column aligned.
* The pair assert is now `BN % 16 == 0` (each CTA's B half is whole 8-row swizzle atoms). The PART 1
  publish path, the bf16 leaf and the PART 2 fold all walk the same steps; `combine_kernel` is
  untouched.

#### 2.3 The family set, from coverage

`s2/coverage.py` (CPU, before compiling): candidate grid BM ∈ {64, 128} pairs × BN ∈ {32, 48, …, 256}
(BN % 32 for BM 64), TMEM `≤ 512` columns at `spc ≤ 2` and ≥ 4 stages in 227 KB. That is 74
candidates over the 273 RL rows. Single-CTA and BM 256 tiles were left out because §4.13 measured
them as prefill losses (`s256` best on 1/275, `tall` 1.4–1.9× slower), and the model has no B-traffic
term to know it. **A pure ≥ 90 %-utilisation cover is degenerate**: it greedily picks 128×32 pairs
(45 rows), because utilisation ignores the flat 17-clk per-UMMA cost. So the cover is by the cost
model: a member within 3 % of the best candidate's `tile_cost`. Greedy picks, in order (rows newly
covered): **p240 (38), p176 (26), p144 (16), q32 (11), q96 (9), q192 (8), p224 (6), p208 (4)**
(`pN` = 256×N pair, BM 128; `qN` = 128×N pair, BM 64). The five old families left 128 rows
uncovered, the eight new ones 10. Utilisation of the cost-argmin member is below 90 % on 75 rows.
Those rows are small (`M·N` < 74 tiles of any non-degenerate size: M = 256 at N ≤ 3088, the N = 128
and 256 shared-expert rows), or the model trades utilisation for a bigger instruction. Compiled at
`s1` and `s2` wherever an S = 2 RL row uses the family (p144, p176, p240, q32, q96, q192), `s1` only
for p208 and p224: **14 instantiations, 130 configurations in all**. Stage depth is the most that
fits beside the C slab: p144/p176 7, p208/p224/p240 6, q* 8.

#### 2.4 Bits, then the first measurement: the best-of-candidates sweep

**Bits.** Full battery on the step-2 build (130 configurations, profile `34e3d65b716de805`,
`GPU-ef5a8300`, 26–28 C, not contaminated): plan relation **1508/1508** (every new family against
every old one at four shapes × four M × splits 1/2/4), all other relations green. No spills in 134
functions; `narrow_s1` and `wide_s1` keep their round-4 shared-memory maps byte for byte.

**Sweep.** `benchmark.py --mode record --flush cold --shapes rl --candidates`, n = 40 per label.
All 273 rows, every compiled whole-tree candidate of the published split (~25 a row): M ≤ 2048 on
`GPU-51c31609` (31–38 C), M ≥ 4096 on `GPU-e56ad157` (29 C at entry); clean leases; 8 093 of ~280 000
calls dropped on witness drift.

| rule (on the same data) | rows ≤ 1.00 | median | p90 | max | picks oracle-best | within 3 % of oracle |
|---|---:|---:|---:|---:|---:|---:|
| round-4 rule (5 families) | 64 | 1.055 | 1.199 | 1.487 | 81/273 | 56.0 % |
| cost model over 13 families (proposed) | 90 | 1.039 | 1.192 | 1.391 | 190/273 | 83.9 % |
| **cost model over 12 families (`q32` out) — shipped** | **90** | **1.039** | **1.157** | **1.335** | **201/273** | **87.9 %** |
| oracle (best of every compiled candidate) | 105 | 1.030 | 1.140 | 1.335 | — | — |

Oracle wins by family: p240 49, p176 37, narrow 29, p224 24, vwide 23, p144 15, p208 14, p192 13,
wide 12, q192 12, p64 10, q96 9, vwide_g4 9, others ≤ 4. `q32` wins **0**, and on the 11 rows the
model gave it (small N, K = 2048, S = 2) it loses 20–28 % to `narrow_s2`, whose 256-deep K block it
lacks. A 25- or 34-clock UMMA overhead fits worse (198 and 189 picks of the oracle-best).

#### 2.5 The Fable review of this measurement, and what was applied

Verbatim verdicts, each applied:
1. **Accept the 12-family rule** (`q32` out of `_TILE_GEOM` now, its two instantiations deleted in
   step 3's rebuild). Done.
2. **The agreement gate (≥ 226/275, ≥ 90 %) is not met and is not meetable from this data.** The
   same kernel under its two labels (`ours` and `cfg:<plan>`, same rotation) disagrees by median
   0.3 % on rows under 50 µs, and by 6.8 % (p90 18.9 %, max 27 %) on rows of 200–1000 µs, where the
   card ran at 982–1650 MHz under `SwPowerCap`. The 253 MiB HBM-bound witness is blind to SM-clock
   capping. On the 216 rows whose same-kernel disagreement is under 3 %: **176/216 (81.5 %) picks
   oracle-best, 95.8 % within 3 %**. On per-provider minima over all rows: 204/273, 91.6 %.
3. **No new cost-model term.** An epilogue-store term, a per-tile term, a fill term and a
   `kEpiStages = 1` penalty each move agreement by at most ±2 rows. The "vwide on huge N" misranks
   are those same noisy rows. Two reliable residual rows are logged as a gap (`M=4096 N=31040`,
   `M=16384 N=20480`, `vwide` 7–9 % behind p224/p240).
4. **Step 4's fill term: do not add.** `wide_st4_s1` is 12–30 % slower than `wide_s1` on all 14
   K = 768 rows, `p192_st4` 5–12 % slower, `wide_k2` ±2 %. Re-scoped to per-tile fixed cost (§4.20).
5. No GROUP variants, extra stages or new families before step 3.
6. **Fix the harness** (done, below) before step 3's and step 6's numbers.

**The harness fix** (`benchmark.py`, `ClockSampler`, `CLOCK_GATE_FRACTION = 0.97`): a background
NVML thread samples the SM clock while each single-provider block runs. A block whose minimum
sampled clock is below 97 % of the card's maximum is **dropped for every provider alike**, and
rounds extend (up to 3×) until every label has its n. Rows whose cuBLAS call exceeds 200 µs run as
10 rounds of 4 calls with a 20 ms idle before each block. A label left with n < 20 flags the row
unclean, so resume re-measures it. **Validation**, same-callable control on the eight heaviest rows
(`GPU-ef5a8300`): **0.998–1.002**, against up to 27 % same-kernel disagreement before. One row stays
power-capped and is flagged rather than reported: `M=16384 N=154880 K=2048`, 6 ms a call, n = 10.

### 4.19 Round 5, step 3: the mainloop instruction stream — measured, cut 36 %, and not the residual

**PC sampling** (`ncu --set full --import-source yes --page source --print-source sass`, which now
completes on this kernel, §4.16) on `vwide_s1` and on cuBLAS at `M=16384 N=24576 K=4096`. SASS
classified by opcode, per `UTCHMMA`:

| class | ours (round 4 form) | ours, WAIT 1 + FREE 3 | cuBLAS |
|---|---:|---:|---:|
| branch | 23.20 | — | 12.32 |
| ALU / other | 19.74 | — | 7.28 |
| mbarrier try_wait | 19.00 | — | 10.77 |
| uniform datapath | 12.20 | — | 10.01 |
| F2FP pack | 4.08 | — | 4.00 |
| TMA loads | 1.00 | 1.00 | 0.50 |
| `st.shared` | 1.00 | 1.00 | 1.00 |
| **total warp-instructions per UMMA** | **83.60** | **53.83** | **49.05** |

Where the extra 61–70 % lived: two `TRYWAIT / NANOSLEEP.SYNCS / PHASECHK / BRA` loops of **idle
warps**, not the issuer. The four epilogue warps all poll `tmem_full` for the whole mainloop
(barrier offset 0x38060; 11.1 M iterations = 34 % of everything issued), and the TMEM-release warp
polls the dealloc mbarrier for the whole kernel (0x38080; 3.2 M iterations, 10 %). The issuer's
descriptor arithmetic, the producer and the epilogue per subtile are at cuBLAS's count. Without
those two loops we issue ~47 per UMMA. cuBLAS has the same loop shape (6.1 M iterations), with
fewer waiters.

**The change, one build, battery between:** WAIT 1 (one epilogue warp waits on `tmem_full`, a named
barrier holds the other three; the knob existed) and a new FREE 3 (the release warp parks in a
hardware `bar.sync` with the last epilogue warp, issuing nothing, and only then waits on the dealloc
mbarrier). Adopted for every prefill template (`Wide`, `Vwide`, `P64`, `P192`, `Tall`, `WideK`,
`WideG`, `VwideG`, `WideMc`, `PairN`, `QuadN`). The decode families keep WAIT 0 / FREE 1, since
nothing was measured at decode. Issued instructions: **83.6 → 53.8 per UMMA, +9.7 % over cuBLAS**,
inside the gate's 15 %.

**What it bought in time: nothing measurable, and that is the finding.** Record mode, clock-gated,
variant / base on 16 rows (N ∈ {24576, 9216, 4096, 2560} × M ∈ {512 … 16384}, `GPU-ef5a8300`):
WAIT 1 alone median 1.000 (0.996–1.003), FREE 3 alone 1.000 (0.983–1.002), both 0.999
(0.996–1.003); the same on `p144` (1.000, 0.993–1.010), `wide` (1.000, 0.994–1.002) and
`narrow_s2` (1.000, 0.995–1.006). The issue slots were never the limiter: issue utilisation is 3–5 %.
Rejected on the same lease: **4 pipeline stages on `vwide`** (cuBLAS's depth) 1.017–1.172 slower;
**STOREST 4** (costs one pipeline stage to fit) 1.004–1.163 slower; **TLOAD 32** 0.985–1.011.

**The "3 % residual at full utilisation" of §4.12/§4.15 was mostly the harness.** Under the
clock-gated harness `vwide_s1` at `M=16384 N=24576 K=4096` measures **1932.5 µs against cuBLAS's
1932.2 µs (1.000)**, and 0.995–1.000 on later leases. Step 3's gate: instruction slots within 15 %
**met** (+9.7 %); that row ≤ 1.00 **met on both step-6 devices** (0.998 on A, 1.000 on B, §4.22); battery green (step-3
build, 128 configurations, profile `06d0c31618055877`, `GPU-f8a4f1df`: plan relation 1476/1476,
every relation 9–12 green). Tensor-pipe utilisation of the WAIT 1/FREE 3 build was not re-read on
ncu. With the time unchanged it cannot have moved, but it is not measured.

### 4.20 Round 5, step 4: K = 768 — the fill term refuted, the per-wave cost measured, and blocked

The plan's step 4 (a fill term `stages · kBlockK / K` in the rule) is **refuted by the sweep of
§4.18**: fewer stages are 5–30 % *slower* at K = 768 (`wide_st4`, `p192_st4`), a 128-deep K block is
±2 % (`wide_k2`), and cuBLAS's own K = 768 kernels run 6–8 stages. The rule stays K-blind and gap 14
closes as refuted.

**What the K = 768 loss is.** A K-slope fit, `time = a + b·K` over K ∈ {768, 1536, 2304, 3072,
4096} (record, cold, `GPU-ef5a8300`):

| N, M | cuBLAS a (µs) | cuBLAS b (µs / 1024 K) | best ours a | best ours b |
|---|---:|---:|---:|---:|
| 2560, 1024 (1 wave) | 4.47 | 3.29 | 4.97 (`p144`) | 3.40 |
| 2560, 4096 (4 waves) | 5.41 | 11.85 | 7.15 (`p240`) – 7.49 (`p144`) | 12.47 |
| 5120, 1024 | 5.14 | 6.34 | 5.61 (`p144`) | 6.86 |
| 5120, 4096 (8 waves) | 5.17 | 25.47 | 9.47 (`p240`) | 23.24 |

At equal work per K we are at parity, slightly better at N = 5120. The loss is the **intercept, a
fixed ~0.5–0.8 µs per wave of tiles**, which 12 K blocks cannot amortise. Tried, one build each,
none adopted:

* **one tile per cluster** (`slots = 10⁶`, cuBLAS's own non-persistent launch shape): 1.53–1.80
  against 1.08–1.20 persistent, so a CTA's prologue is our dearer fixed cost and the persistent
  hand-off already works;
* **STOREST 4** 1.004–1.163 slower; **TLOAD 32** 0.985–1.011;
* the second Fable review's one build, **EPI 5, register-direct C** (the same RNE pack stored from
  registers, no staging, no TMA store), to test whether the store path contends with the next
  tile's loads: worse everywhere (K = 768 1.22–1.77 against 1.05–1.26; K = 4096 +1–4 %). The
  uncoalesced row stores cost more than any contention they remove.

Per the plan, one review and one re-dispatch: **blocked**, recorded as gap 14′ (§7). The K = 768 rows
at step 6 are 1.05–1.26 (§4.22).

### 4.21 Round 5, step 5: GLM-4.7-Flash and MiMo-7B in `segments.json` (gap 17, closed)

`segments.AXIS_SITES` lists every deployed weight `CENSUS_SITES` did not name, as
`(K, N, axis, tp_set)` at TP = 1. Axis `column` divides N, `row` divides K, `none` is replicated.
The entries: the 9B row-parallel `mlp.fc2` (K 12288, TP 1/2/4/8); GLM at TP {1, 2} (`mla.q_down`
and `kv_down` replicated, `q_up` K 768, dense `fc1`/`fc2`, shared-expert `fc1`/`fc2`, `attn.o`,
`lm_head`; TP8 impossible, TP4 not qualified); MiMo at TP4 (`qkv`, `fc1`, `fc2`, `lm_head`). The
same policy, `POLICY_VERSION` 2, computes each new row's S.

* **62 → 83 rows; 21 added, 9 of them S = 2; no round-4 row moved.** Asserted in
  `test_contract_cpu.py::test_round5_rows_are_additive_and_no_round4_row_moved`, which recomputes
  the digest of the round-4 weight set and compares it with the frozen `c034b3598c92ca060ea35c9d`.
  **New digest `98452305060f4ff857ae9904`**. `integration.record()` carries it.
* Every `benchmark.RL_CENSUS` weight the policy serves now has a row
  (`test_every_deployed_census_weight_has_a_published_row_unless_the_policy_declines_it`).
* `mimo.mlp.fc2@tp4` (K = 2752) **stays declined by the published policy**: `SEGMENT_ALIGN = 256` is
  policy and does not move this round. §4.17's execution alignment lets a caller that chooses its
  own split (`execution_supported(2752, 4096, 1376)`) run it; the table does not.
* No measured regret, and nothing changes in what any served call computes: before this step these
  weights already got the policy's S through `segment_count`'s fallback.

### 4.22 Round 5, step 6: the RL matrix re-measured — round 5's primary table (superseded by §4.29)

Final build: 128 configurations, profile `06d0c31618055877`, table digest `98452305060f4ff857ae9904`.
Clock-gated record mode (§4.18), `--flush both`, n = 40 per provider per mode, two devices, each on
its own clean lease run fresh. **A**: `GPU-e56ad157-72b3-2e86-4cd9-5769dc1f229c`, lease `d0f1d88d`,
27 C at entry, 54 C peak, not contaminated, battery re-run on the same build first (PASS, plan
relation 1476/1476, relations 9–12 green). **B**: `GPU-ef5a8300-fa8a-64f7-b6a5-ca2d0dbb6128`,
lease `bf84ed63`, 23 C at entry, 52 C peak, not contaminated. `SwPowerCap` was the only throttle
reason seen on either device. No `HwSlowdown` or thermal bit.

Each cell: device-A cold ratio (device-A warm ratio) / device-B cold ratio. Ratio = ours ÷ cuBLAS
kernel time. **Bold** = above 1.00 cold on A.

| model.site@TP | N | K | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
|---|---:|---:|---|---|---|---|---|---|---|
| `qwen35b.attn.qkv@tp4` | 2304 | 2048 | **1.100** (1.000) / 1.109 | **1.282** (1.265) / 1.290 | 0.996 (0.981) / 1.010 | **1.055** (1.047) / 1.066 | **1.066** (1.078) / 1.066 | **1.076** (1.107) / 1.075 | **1.093** (1.091) / 1.089 |
| `qwen35b.gdn.in_proj@tp4` | 3088 | 2048 | **1.179** (1.120) / 1.177 | 0.983 (0.994) / 1.012 | **1.029** (1.028) / 1.036 | **1.045** (1.027) / 1.046 | **1.030** (1.019) / 1.035 | **1.040** (1.039) / 1.040 | **1.021** (0.982) / 1.019 |
| `qwen35b.shexp.fc1@tp4` | 256 | 2048 | **1.102** (1.059) / 1.156 | **1.077** (1.035) / 1.101 | **1.072** (1.043) / 1.110 | **1.103** (1.055) / 1.115 | **1.168** (1.162) / 1.179 | **1.098** (1.043) / 1.096 | **1.059** (1.031) / 1.054 |
| `qwen35b.attn.o+gdn.out@tp4` | 2048 | 1024 | **1.072** (1.169) / 1.080 | **1.159** (1.153) / 1.178 | **1.112** (1.098) / 1.121 | **1.040** (1.044) / 1.066 | **1.084** (1.082) / 1.104 | **1.104** (1.130) / 1.100 | **1.167** (1.183) / 1.162 |
| `qwen35b.lm_head@tp4` | 62080 | 2048 | 0.949 (0.930) / 0.946 | **1.012** (0.977) / 1.013 | 0.945 (0.933) / 0.942 | **1.013** (1.006) / 1.015 | **1.017** (1.009) / 1.012 | **1.024** (1.014) / 1.019 | **1.010** (1.004) / 1.012 |
| `qwen35b.attn.qkv@tp8` | 1152 | 2048 | **1.099** (1.031) / 1.106 | **1.076** (1.035) / 1.055 | **1.293** (1.278) / 1.303 | 1.000 (0.982) / 1.003 | **1.062** (1.024) / 1.054 | **1.041** (1.023) / 1.032 | 0.936 (1.009) / 0.934 |
| `qwen35b.gdn.in_proj@tp8` | 1544 | 2048 | **1.071** (1.052) / 1.085 | **1.289** (1.316) / 1.299 | **1.070** (0.996) / 1.062 | **1.050** (1.039) / 1.071 | **1.083** (1.062) / 1.083 | **1.110** (1.116) / 1.106 | **1.124** (1.140) / 1.120 |
| `qwen35b.shexp.fc1@tp8` | 128 | 2048 | 0.719 (0.759) / 0.769 | **1.082** (1.044) / 1.131 | **1.106** (1.031) / 1.106 | **1.099** (1.041) / 1.116 | **1.105** (1.037) / 1.092 | **1.215** (1.210) / 1.212 | **1.066** (1.023) / 1.067 |
| `qwen35b.attn.o+gdn.out@tp8` | 2048 | 512 | **1.127** (1.173) / 1.132 | **1.162** (1.180) / 1.181 | **1.105** (1.125) / 1.150 | **1.060** (1.066) / 1.086 | 0.999 (0.988) / 1.036 | **1.069** (1.033) / 1.062 | **1.049** (1.023) / 1.050 |
| `qwen35b.lm_head@tp8` | 31040 | 2048 | 0.956 (0.937) / 0.961 | 0.912 (0.914) / 0.904 | **1.018** (1.021) / 1.017 | 0.931 (0.923) / 0.925 | **1.013** (1.009) / 1.015 | **1.021** (1.008) / 1.012 | **1.021** (1.015) / 1.018 |
| `qwen9b.attn.qkv@tp1` | 10240 | 4096 | **1.055** (1.045) / 1.059 | **1.049** (1.091) / 1.053 | 0.943 (0.937) / 0.949 | 0.929 (0.928) / 0.929 | **1.007** (0.988) / 1.008 | **1.014** (1.012) / 1.014 | **1.028** (1.029) / 1.017 |
| `qwen9b.gdn.in_proj@tp1` | 12352 | 4096 | 0.972 (1.000) / 0.975 | 0.907 (0.914) / 0.905 | 0.974 (0.952) / 0.969 | 0.976 (0.968) / 0.968 | 0.993 (0.986) / 1.004 | **1.017** (1.019) / 1.010 | **1.020** (1.019) / 1.021 |
| `qwen9b.mlp.fc1@tp1` | 24576 | 4096 | 0.961 (0.951) / 0.963 | 0.991 (0.940) / 0.979 | 0.943 (0.945) / 0.937 | 0.994 (0.991) / 0.999 | **1.012** (0.998) / 1.015 | **1.028** (1.030) / 1.027 | 0.998 (0.993) / 1.000 |
| `qwen9b.attn.o+gdn.out@tp1` | 4096 | 4096 | **1.239** (1.285) / 1.228 | **1.001** (1.020) / 1.001 | 0.985 (0.973) / 0.979 | 0.968 (0.970) / 0.971 | 0.978 (0.961) / 0.969 | **1.021** (0.993) / 1.022 | **1.021** (1.020) / 1.018 |
| `qwen9b.mlp.fc2@tp1` | 4096 | 12288 | **1.079** (1.115) / 1.080 | 0.980 (0.974) / 0.976 | 0.974 (0.960) / 0.968 | 0.977 (1.004) / 0.974 | 0.968 (0.967) / 0.994 | 0.966 (0.985) / 0.973 | **1.084** (1.089) / 1.069 |
| `qwen9b.lm_head@tp1` | 248320 | 4096 | 0.918 (0.915) / 0.919 | **1.049** (1.026) / 1.026 | **1.068** (1.054) / 1.041 | **1.025** (1.017) / 1.024 | **1.014** (1.012) / 1.012 | **1.078** / 1.016 | — / — |
| `qwen9b.attn.qkv@tp4` | 2560 | 4096 | **1.343** (1.355) / 1.344 | **1.132** (1.085) / 1.147 | **1.054** (1.032) / 1.055 | **1.043** (1.025) / 1.048 | **1.087** (1.042) / 1.092 | 0.971 (0.972) / 0.967 | **1.012** (1.020) / 1.017 |
| `qwen9b.gdn.in_proj@tp4` | 3088 | 4096 | **1.207** (1.139) / 1.201 | 0.989 (0.961) / 0.984 | **1.033** (1.017) / 1.029 | **1.029** (1.029) / 1.030 | **1.016** (1.018) / 1.015 | 0.958 (0.941) / 0.958 | 0.936 (0.936) / 0.938 |
| `qwen9b.mlp.fc1@tp4` | 6144 | 4096 | **1.174** (1.050) / 1.145 | 0.931 (0.919) / 0.931 | 0.904 (0.912) / 0.912 | 0.968 (0.957) / 0.971 | 0.961 (0.951) / 0.955 | **1.004** (1.001) / 1.005 | **1.024** (1.015) / 1.022 |
| `qwen9b.attn.o+gdn.out@tp4` | 4096 | 1024 | **1.219** (1.185) / 1.231 | **1.113** (1.129) / 1.131 | **1.027** (1.024) / 1.031 | **1.036** (0.996) / 1.039 | **1.036** (0.968) / 1.036 | **1.052** (1.039) / 1.058 | **1.041** (1.019) / 1.044 |
| `qwen9b.mlp.fc2@tp4` | 4096 | 3072 | **1.251** (1.233) / 1.237 | **1.022** (1.027) / 1.020 | 0.991 (0.983) / 0.986 | 0.975 (0.973) / 0.973 | 0.973 (0.965) / 0.970 | **1.017** (1.007) / 1.021 | **1.012** (1.012) / 1.014 |
| `qwen9b.lm_head@tp4` | 62080 | 4096 | 0.959 (0.942) / 0.955 | 0.988 (0.946) / 0.980 | 0.940 (0.937) / 0.938 | **1.017** (1.012) / 1.022 | **1.019** (1.015) / 1.003 | **1.020** (1.017) / 1.010 | **1.033** (1.026) / 1.017 |
| `glm.mla.q_down@tp1/2` | 768 | 2048 | **1.101** (1.061) / 1.123 | **1.024** (1.018) / 1.054 | **1.251** (1.282) / 1.250 | **1.097** (1.053) / 1.106 | **1.045** (1.008) / 1.045 | **1.031** (1.014) / 1.033 | **1.039** (1.070) / 1.029 |
| `glm.mla.kv_down@tp1/2` | 576 | 2048 | **1.133** (1.071) / 1.138 | **1.088** (1.054) / 1.091 | **1.023** (1.025) / 1.046 | **1.206** (1.238) / 1.215 | **1.047** (1.034) / 1.044 | **1.081** (1.056) / 1.081 | **1.044** (1.051) / 1.029 |
| `glm.mla.q_up@tp1` | 5120 | 768 | **1.154** (1.193) / 1.162 | **1.061** (1.054) / 1.079 | **1.080** (1.081) / 1.076 | **1.126** (1.089) / 1.132 | **1.107** (1.021) / 1.116 | **1.106** (1.082) / 1.108 | **1.097** (1.092) / 1.096 |
| `glm.mlp.fc1@tp1` | 20480 | 2048 | **1.086** (1.090) / 1.086 | **1.005** (1.014) / 1.003 | 0.955 (0.939) / 0.956 | **1.025** (1.011) / 1.028 | **1.010** (1.011) / 1.014 | **1.020** (1.003) / 1.018 | **1.025** (1.024) / 1.025 |
| `glm.shexp.fc1@tp1` | 3072 | 2048 | **1.268** (1.318) / 1.276 | **1.065** (1.057) / 1.096 | 0.978 (0.971) / 0.986 | 0.948 (0.931) / 0.948 | 0.985 (0.961) / 0.987 | 0.987 (0.963) / 0.984 | **1.039** (1.015) / 1.036 |
| `glm.attn.o@tp1` | 2048 | 5120 | **1.101** (0.939) / 1.107 | **1.139** (1.144) / 1.138 | **1.022** (1.022) / 1.014 | 0.975 (0.981) / 0.978 | 0.975 (0.992) / 0.981 | **1.003** (1.014) / 0.994 | **1.036** (1.044) / 1.042 |
| `glm.mlp.fc2@tp1` | 2048 | 10240 | **1.073** (0.901) / 1.066 | **1.095** (1.154) / 1.092 | 0.984 (1.013) / 0.986 | 0.971 (0.969) / 0.965 | 0.981 (0.990) / 0.978 | 0.989 (0.985) / 0.985 | **1.022** (1.021) / 1.027 |
| `glm.lm_head@tp1` | 154880 | 2048 | **1.036** (1.029) / 1.037 | **1.037** (1.017) / 1.039 | **1.029** (1.004) / 1.022 | **1.035** (1.022) / 1.034 | **1.002** (0.994) / 1.000 | **1.012** (1.005) / 1.012 | 0.989 / 1.016 |
| `glm.mla.q_up@tp2` | 2560 | 768 | **1.140** (1.183) / 1.163 | **1.147** (1.236) / 1.178 | **1.062** (1.077) / 1.080 | **1.098** (1.072) / 1.090 | **1.195** (1.101) / 1.206 | **1.086** (1.053) / 1.089 | **1.083** (1.080) / 1.082 |
| `glm.mlp.fc1@tp2` | 10240 | 2048 | **1.076** (1.047) / 1.087 | **1.097** (1.053) / 1.087 | **1.009** (0.984) / 1.015 | 0.947 (0.935) / 0.950 | **1.018** (1.008) / 1.021 | **1.015** (1.014) / 1.016 | **1.024** (1.010) / 1.020 |
| `glm.shexp.fc1@tp2` | 1536 | 2048 | **1.051** (1.015) / 1.066 | **1.276** (1.282) / 1.311 | **1.103** (1.102) / 1.111 | 0.996 (0.995) / 1.011 | **1.015** (1.010) / 1.018 | **1.043** (1.050) / 1.036 | **1.010** (0.998) / 1.005 |
| `glm.attn.o@tp2` | 2048 | 2560 | **1.111** (0.990) / 1.134 | **1.157** (1.168) / 1.164 | **1.066** (1.052) / 1.074 | 0.999 (1.003) / 1.015 | **1.009** (1.017) / 1.008 | **1.030** (1.042) / 1.018 | **1.078** (1.058) / 1.076 |
| `glm.mlp.fc2@tp2` | 2048 | 1536 | **1.114** (1.046) / 1.136 | **1.157** (1.115) / 1.171 | **1.068** (1.075) / 1.094 | **1.022** (1.024) / 1.040 | **1.069** (1.065) / 1.073 | **1.066** (1.085) / 1.055 | **1.118** (1.150) / 1.118 |
| `glm.lm_head@tp2` | 77440 | 2048 | **1.032** (1.055) / 1.033 | **1.055** (0.967) / 1.051 | **1.028** (1.024) / 1.031 | **1.025** (1.005) / 1.023 | **1.013** (1.009) / 1.013 | **1.013** (1.004) / 1.010 | **1.012** (1.005) / 1.012 |
| `mimo.attn.qkv@tp4` | 1536 | 4096 | **1.093** / 1.098 | **1.323** (1.336) / 1.358 | **1.076** (1.063) / 1.079 | 0.946 (0.944) / 0.947 | **1.006** (0.982) / 1.002 | **1.004** (1.006) / 1.006 | 0.994 (0.984) / 0.984 |
| `mimo.mlp.fc1@tp4` | 5504 | 4096 | **1.144** (1.071) / 1.101 | 0.929 (0.996) / 0.918 | 0.884 (0.997) / 0.878 | 0.857 (0.868) / 0.852 | 0.961 (0.947) / 0.962 | 0.958 (0.961) / 0.964 | 0.914 (0.919) / 0.907 |
| `mimo.lm_head@tp4` | 37920 | 4096 | 0.950 (0.929) / 0.938 | **1.006** (0.951) / 0.999 | **1.004** (0.970) / 1.011 | **1.014** (1.012) / 1.014 | **1.019** (1.017) / 1.017 | **1.027** (1.022) / 1.022 | **1.021** (1.018) / 1.009 |

| | device A (`e56ad157`) | device B (`ef5a8300`) | both |
|---|---|---|---|
| rows measured (cold) | 272 | 272 | 272 |
| **at or below 1.00, cold** | **70** | **65** | **62** |
| median / p90 / max, cold | 1.029 / 1.139 / 1.343 | 1.029 / 1.147 / 1.358 | — |
| at or below 1.00, warm | 83 of 269 (median 1.019) | 76 of 270 (median 1.025) | — |
| per-row \|A − B\| (cold) | median 0.005, p90 0.022, max 0.062 | | |

Against round 4 (§4.12: 38 of 273, median 1.043, second device 30, 26 on both): **+32 / +35 rows on
the two devices, +36 on both; median 1.043 → 1.029.** The 273rd row, `qwen9b.lm_head@tp1` at
M = 16384 (N = 248320, 20 ms a call), is power-capped on both devices: every block fell under the
clock gate. Measured once ungated: 1.111 on A and 1.186 on B, same-callable control 0.961 / 0.983,
so it is good to about ±4 % and is not counted.

**The bar (every row at or below cuBLAS) is not met.** 210 row-device pairs are above 1.00 on at
least one device. Every one, with its plan and cause, is in the table below. Causes, in order of
count:
* **per-tile efficiency residual (117)**: the chosen tile is at ≥ 90 % modelled utilisation and
  still behind. Median 1.025 on device A, max 1.167; 75 of the 117 are M ≥ 4096. Not the
  instruction stream (§4.19) and
  not the store path (§4.20). Most plausibly what cuBLAS's per-CTA and per-wave fixed costs save
  (§4.20's intercept), and not attributed further this round.
* **quantisation (68)**: the chosen tile is below 90 % modelled utilisation at that (M, N). Median
  1.101, max 1.343. 53 of the 68 are M ≤ 1024: 23 at M = 256, 19 at 512, 11 at 1024. The most
  frequent N are 2048 (17), and 256, 4096 and 768 (7 each). At these sizes 74 cluster slots cannot be
  filled by any non-degenerate tile.
* **K = 768 (14)**: the per-wave fixed cost of §4.20, blocked (median 1.102, max 1.195).
* **sub-10 µs rows (7)**: where §4.12's dirty-L2 first-touch bias of up to ~3 % against us applies,
  plus the per-CTA fixed cost (median 1.100, max 1.293).
* **power-capped, flagged n < 20 (4)** (median 1.024, max 1.078): too few clock-valid calls to
  trust; re-measure on a cooler or less loaded device.

| site | M | N | K | cold A | cold B | plan | cause |
|---|---:|---:|---:|---:|---:|---|---|
| `glm.mla.q_up@tp1` | 256 | 5120 | 768 | 1.154 | 1.162 | `q192_s1` | K=768 per-wave fixed cost (sec 4.20) |
| `glm.mla.q_up@tp1` | 512 | 5120 | 768 | 1.061 | 1.079 | `p144_s1` | K=768 per-wave fixed cost (sec 4.20) |
| `glm.mla.q_up@tp1` | 1024 | 5120 | 768 | 1.080 | 1.076 | `p144_s1` | K=768 per-wave fixed cost (sec 4.20) |
| `glm.mla.q_up@tp1` | 2048 | 5120 | 768 | 1.126 | 1.132 | `p192_s1` | K=768 per-wave fixed cost (sec 4.20) |
| `glm.mla.q_up@tp1` | 4096 | 5120 | 768 | 1.107 | 1.116 | `p224_s1` | K=768 per-wave fixed cost (sec 4.20) |
| `glm.mla.q_up@tp1` | 8192 | 5120 | 768 | 1.106 | 1.108 | `p224_s1` | K=768 per-wave fixed cost (sec 4.20) |
| `glm.mla.q_up@tp1` | 16384 | 5120 | 768 | 1.097 | 1.096 | `p224_s1` | K=768 per-wave fixed cost (sec 4.20) |
| `glm.mla.q_up@tp2` | 256 | 2560 | 768 | 1.140 | 1.163 | `q96_s1` | K=768 per-wave fixed cost (sec 4.20) |
| `glm.mla.q_up@tp2` | 512 | 2560 | 768 | 1.147 | 1.178 | `q192_s1` | K=768 per-wave fixed cost (sec 4.20) |
| `glm.mla.q_up@tp2` | 1024 | 2560 | 768 | 1.062 | 1.080 | `p144_s1` | K=768 per-wave fixed cost (sec 4.20) |
| `glm.mla.q_up@tp2` | 2048 | 2560 | 768 | 1.098 | 1.090 | `p144_s1` | K=768 per-wave fixed cost (sec 4.20) |
| `glm.mla.q_up@tp2` | 4096 | 2560 | 768 | 1.195 | 1.206 | `p144_s1` | K=768 per-wave fixed cost (sec 4.20) |
| `glm.mla.q_up@tp2` | 8192 | 2560 | 768 | 1.086 | 1.089 | `p240_s1` | K=768 per-wave fixed cost (sec 4.20) |
| `glm.mla.q_up@tp2` | 16384 | 2560 | 768 | 1.083 | 1.082 | `vwide_s1` | K=768 per-wave fixed cost (sec 4.20) |
| `qwen35b.lm_head@tp4` | 512 | 62080 | 2048 | 1.012 | 1.013 | `p240_s1` | per-tile efficiency residual at 100% util (p240_s1) |
| `qwen35b.lm_head@tp4` | 2048 | 62080 | 2048 | 1.013 | 1.015 | `p240_s1` | per-tile efficiency residual at 100% util (p240_s1) |
| `qwen35b.lm_head@tp4` | 4096 | 62080 | 2048 | 1.017 | 1.012 | `p240_s1` | per-tile efficiency residual at 100% util (p240_s1) |
| `qwen35b.lm_head@tp4` | 8192 | 62080 | 2048 | 1.024 | 1.019 | `p240_s1` | per-tile efficiency residual at 100% util (p240_s1) |
| `qwen9b.lm_head@tp1` | 512 | 248320 | 4096 | 1.049 | 1.026 | `p240_s1` | per-tile efficiency residual at 100% util (p240_s1) |
| `qwen9b.lm_head@tp1` | 1024 | 248320 | 4096 | 1.068 | 1.041 | `p240_s1` | per-tile efficiency residual at 100% util (p240_s1) |
| `qwen9b.lm_head@tp4` | 2048 | 62080 | 4096 | 1.017 | 1.022 | `p240_s1` | per-tile efficiency residual at 100% util (p240_s1) |
| `qwen9b.lm_head@tp4` | 4096 | 62080 | 4096 | 1.019 | 1.003 | `p240_s1` | per-tile efficiency residual at 100% util (p240_s1) |
| `qwen9b.lm_head@tp4` | 8192 | 62080 | 4096 | 1.020 | 1.010 | `p240_s1` | per-tile efficiency residual at 100% util (p240_s1) |
| `glm.lm_head@tp1` | 4096 | 154880 | 2048 | 1.002 | 1.000 | `vwide_s1` | per-tile efficiency residual at 100% util (vwide_s1) |
| `glm.lm_head@tp1` | 8192 | 154880 | 2048 | 1.012 | 1.012 | `vwide_s1` | per-tile efficiency residual at 100% util (vwide_s1) |
| `qwen9b.lm_head@tp1` | 2048 | 248320 | 4096 | 1.025 | 1.024 | `vwide_s1` | per-tile efficiency residual at 100% util (vwide_s1) |
| `qwen35b.attn.o+gdn.out@tp8` | 4096 | 2048 | 512 | 0.999 | 1.036 | `p240_s1` | per-tile efficiency residual at 92% util (p240_s1) |
| `qwen35b.attn.o+gdn.out@tp8` | 8192 | 2048 | 512 | 1.069 | 1.062 | `p240_s1` | per-tile efficiency residual at 92% util (p240_s1) |
| `qwen9b.attn.o+gdn.out@tp4` | 1024 | 4096 | 1024 | 1.027 | 1.031 | `p240_s1` | per-tile efficiency residual at 92% util (p240_s1) |
| `qwen9b.attn.o+gdn.out@tp4` | 2048 | 4096 | 1024 | 1.036 | 1.039 | `p240_s1` | per-tile efficiency residual at 92% util (p240_s1) |
| `qwen9b.attn.o+gdn.out@tp4` | 4096 | 4096 | 1024 | 1.036 | 1.036 | `p240_s1` | per-tile efficiency residual at 92% util (p240_s1) |
| `glm.attn.o@tp1` | 8192 | 2048 | 5120 | 1.003 | 0.994 | `p240_s2` | per-tile efficiency residual at 92% util (p240_s2) |
| `glm.attn.o@tp2` | 2048 | 2048 | 2560 | 0.999 | 1.015 | `p240_s2` | per-tile efficiency residual at 92% util (p240_s2) |
| `glm.attn.o@tp2` | 4096 | 2048 | 2560 | 1.009 | 1.008 | `p240_s2` | per-tile efficiency residual at 92% util (p240_s2) |
| `glm.attn.o@tp2` | 8192 | 2048 | 2560 | 1.030 | 1.018 | `p240_s2` | per-tile efficiency residual at 92% util (p240_s2) |
| `glm.mlp.fc2@tp2` | 2048 | 2048 | 1536 | 1.022 | 1.040 | `p240_s2` | per-tile efficiency residual at 92% util (p240_s2) |
| `glm.mlp.fc2@tp2` | 4096 | 2048 | 1536 | 1.069 | 1.073 | `p240_s2` | per-tile efficiency residual at 92% util (p240_s2) |
| `glm.mlp.fc2@tp2` | 8192 | 2048 | 1536 | 1.066 | 1.055 | `p240_s2` | per-tile efficiency residual at 92% util (p240_s2) |
| `qwen35b.attn.o+gdn.out@tp4` | 2048 | 2048 | 1024 | 1.040 | 1.066 | `p240_s2` | per-tile efficiency residual at 92% util (p240_s2) |
| `qwen35b.attn.o+gdn.out@tp4` | 4096 | 2048 | 1024 | 1.084 | 1.104 | `p240_s2` | per-tile efficiency residual at 92% util (p240_s2) |
| `qwen35b.attn.o+gdn.out@tp4` | 8192 | 2048 | 1024 | 1.104 | 1.100 | `p240_s2` | per-tile efficiency residual at 92% util (p240_s2) |
| `qwen35b.gdn.in_proj@tp4` | 4096 | 3088 | 2048 | 1.030 | 1.035 | `p240_s1` | per-tile efficiency residual at 93% util (p240_s1) |
| `qwen35b.gdn.in_proj@tp4` | 8192 | 3088 | 2048 | 1.040 | 1.040 | `p240_s1` | per-tile efficiency residual at 93% util (p240_s1) |
| `qwen9b.gdn.in_proj@tp4` | 4096 | 3088 | 4096 | 1.016 | 1.015 | `p240_s1` | per-tile efficiency residual at 93% util (p240_s1) |
| `glm.shexp.fc1@tp2` | 2048 | 1536 | 2048 | 0.996 | 1.011 | `p176_s2` | per-tile efficiency residual at 94% util (p176_s2) |
| `glm.shexp.fc1@tp2` | 4096 | 1536 | 2048 | 1.015 | 1.018 | `p176_s2` | per-tile efficiency residual at 94% util (p176_s2) |
| `glm.shexp.fc1@tp2` | 8192 | 1536 | 2048 | 1.043 | 1.036 | `p176_s2` | per-tile efficiency residual at 94% util (p176_s2) |
| `mimo.attn.qkv@tp4` | 4096 | 1536 | 4096 | 1.006 | 1.002 | `p176_s2` | per-tile efficiency residual at 94% util (p176_s2) |
| `mimo.attn.qkv@tp4` | 8192 | 1536 | 4096 | 1.004 | 1.006 | `p176_s2` | per-tile efficiency residual at 94% util (p176_s2) |
| `qwen35b.lm_head@tp8` | 1024 | 31040 | 2048 | 1.018 | 1.017 | `vwide_s1` | per-tile efficiency residual at 94% util (vwide_s1) |
| `qwen35b.gdn.in_proj@tp4` | 1024 | 3088 | 2048 | 1.029 | 1.036 | `p176_s1` | per-tile efficiency residual at 95% util (p176_s1) |
| `qwen35b.gdn.in_proj@tp4` | 2048 | 3088 | 2048 | 1.045 | 1.046 | `p176_s1` | per-tile efficiency residual at 95% util (p176_s1) |
| `qwen9b.gdn.in_proj@tp4` | 1024 | 3088 | 4096 | 1.033 | 1.029 | `p176_s1` | per-tile efficiency residual at 95% util (p176_s1) |
| `qwen9b.gdn.in_proj@tp4` | 2048 | 3088 | 4096 | 1.029 | 1.030 | `p176_s1` | per-tile efficiency residual at 95% util (p176_s1) |
| `qwen35b.gdn.in_proj@tp8` | 2048 | 1544 | 2048 | 1.050 | 1.071 | `p176_s2` | per-tile efficiency residual at 95% util (p176_s2) |
| `qwen35b.gdn.in_proj@tp8` | 4096 | 1544 | 2048 | 1.083 | 1.083 | `p176_s2` | per-tile efficiency residual at 95% util (p176_s2) |
| `qwen35b.gdn.in_proj@tp8` | 8192 | 1544 | 2048 | 1.110 | 1.106 | `p176_s2` | per-tile efficiency residual at 95% util (p176_s2) |
| `qwen35b.gdn.in_proj@tp8` | 16384 | 1544 | 2048 | 1.124 | 1.120 | `p176_s2` | per-tile efficiency residual at 95% util (p176_s2) |
| `glm.mlp.fc1@tp1` | 256 | 20480 | 2048 | 1.086 | 1.086 | `p144_s1` | per-tile efficiency residual at 96% util (p144_s1) |
| `glm.mlp.fc1@tp2` | 256 | 10240 | 2048 | 1.076 | 1.087 | `p144_s1` | per-tile efficiency residual at 96% util (p144_s1) |
| `glm.mlp.fc1@tp2` | 512 | 10240 | 2048 | 1.097 | 1.087 | `p144_s1` | per-tile efficiency residual at 96% util (p144_s1) |
| `qwen9b.attn.qkv@tp1` | 256 | 10240 | 4096 | 1.055 | 1.059 | `p144_s1` | per-tile efficiency residual at 96% util (p144_s1) |
| `qwen9b.attn.qkv@tp1` | 512 | 10240 | 4096 | 1.049 | 1.053 | `p144_s1` | per-tile efficiency residual at 96% util (p144_s1) |
| `qwen9b.attn.qkv@tp4` | 1024 | 2560 | 4096 | 1.054 | 1.055 | `p144_s1` | per-tile efficiency residual at 96% util (p144_s1) |
| `qwen9b.attn.qkv@tp4` | 2048 | 2560 | 4096 | 1.043 | 1.048 | `p144_s1` | per-tile efficiency residual at 96% util (p144_s1) |
| `qwen9b.attn.qkv@tp4` | 4096 | 2560 | 4096 | 1.087 | 1.092 | `p144_s1` | per-tile efficiency residual at 96% util (p144_s1) |
| `glm.mlp.fc1@tp1` | 512 | 20480 | 2048 | 1.005 | 1.003 | `p192_s1` | per-tile efficiency residual at 96% util (p192_s1) |
| `glm.mlp.fc1@tp2` | 1024 | 10240 | 2048 | 1.009 | 1.015 | `p192_s1` | per-tile efficiency residual at 96% util (p192_s1) |
| `qwen9b.attn.qkv@tp4` | 16384 | 2560 | 4096 | 1.012 | 1.017 | `vwide_s1` | per-tile efficiency residual at 96% util (vwide_s1) |
| `glm.lm_head@tp1` | 256 | 154880 | 2048 | 1.036 | 1.037 | `p240_s1` | per-tile efficiency residual at 97% util (p240_s1) |
| `glm.lm_head@tp2` | 512 | 77440 | 2048 | 1.055 | 1.051 | `p240_s1` | per-tile efficiency residual at 97% util (p240_s1) |
| `qwen35b.lm_head@tp8` | 4096 | 31040 | 2048 | 1.013 | 1.015 | `vwide_s1` | per-tile efficiency residual at 97% util (vwide_s1) |
| `qwen35b.attn.qkv@tp4` | 2048 | 2304 | 2048 | 1.055 | 1.066 | `vwide_s2` | per-tile efficiency residual at 97% util (vwide_s2) |
| `qwen35b.attn.qkv@tp4` | 4096 | 2304 | 2048 | 1.066 | 1.066 | `vwide_s2` | per-tile efficiency residual at 97% util (vwide_s2) |
| `qwen35b.attn.qkv@tp4` | 8192 | 2304 | 2048 | 1.076 | 1.075 | `vwide_s2` | per-tile efficiency residual at 97% util (vwide_s2) |
| `qwen35b.attn.qkv@tp4` | 16384 | 2304 | 2048 | 1.093 | 1.089 | `vwide_s2` | per-tile efficiency residual at 97% util (vwide_s2) |
| `qwen35b.attn.qkv@tp4` | 1024 | 2304 | 2048 | 0.996 | 1.010 | `wide_s2` | per-tile efficiency residual at 97% util (wide_s2) |
| `qwen35b.attn.qkv@tp8` | 2048 | 1152 | 2048 | 1.000 | 1.003 | `wide_s2` | per-tile efficiency residual at 97% util (wide_s2) |
| `qwen35b.attn.qkv@tp8` | 4096 | 1152 | 2048 | 1.062 | 1.054 | `wide_s2` | per-tile efficiency residual at 97% util (wide_s2) |
| `qwen35b.attn.qkv@tp8` | 8192 | 1152 | 2048 | 1.041 | 1.032 | `wide_s2` | per-tile efficiency residual at 97% util (wide_s2) |
| `glm.shexp.fc1@tp1` | 16384 | 3072 | 2048 | 1.039 | 1.036 | `p208_s1` | per-tile efficiency residual at 98% util (p208_s1) |
| `qwen9b.mlp.fc1@tp4` | 8192 | 6144 | 4096 | 1.004 | 1.005 | `p208_s1` | per-tile efficiency residual at 98% util (p208_s1) |
| `glm.lm_head@tp1` | 512 | 154880 | 2048 | 1.037 | 1.039 | `p224_s1` | per-tile efficiency residual at 98% util (p224_s1) |
| `glm.lm_head@tp2` | 1024 | 77440 | 2048 | 1.028 | 1.031 | `p224_s1` | per-tile efficiency residual at 98% util (p224_s1) |
| `glm.lm_head@tp2` | 256 | 77440 | 2048 | 1.032 | 1.033 | `p176_s1` | per-tile efficiency residual at 99% util (p176_s1) |
| `glm.shexp.fc1@tp2` | 16384 | 1536 | 2048 | 1.010 | 1.005 | `p192_s2` | per-tile efficiency residual at 99% util (p192_s2) |
| `mimo.lm_head@tp4` | 512 | 37920 | 4096 | 1.006 | 0.999 | `p208_s1` | per-tile efficiency residual at 99% util (p208_s1) |
| `mimo.lm_head@tp4` | 1024 | 37920 | 4096 | 1.004 | 1.011 | `p208_s1` | per-tile efficiency residual at 99% util (p208_s1) |
| `mimo.lm_head@tp4` | 2048 | 37920 | 4096 | 1.014 | 1.014 | `p208_s1` | per-tile efficiency residual at 99% util (p208_s1) |
| `qwen35b.gdn.in_proj@tp4` | 16384 | 3088 | 2048 | 1.021 | 1.019 | `p208_s1` | per-tile efficiency residual at 99% util (p208_s1) |
| `qwen9b.gdn.in_proj@tp1` | 4096 | 12352 | 4096 | 0.993 | 1.004 | `p208_s1` | per-tile efficiency residual at 99% util (p208_s1) |
| `qwen9b.gdn.in_proj@tp1` | 8192 | 12352 | 4096 | 1.017 | 1.010 | `p208_s1` | per-tile efficiency residual at 99% util (p208_s1) |
| `glm.mlp.fc1@tp1` | 2048 | 20480 | 2048 | 1.025 | 1.028 | `p224_s1` | per-tile efficiency residual at 99% util (p224_s1) |
| `glm.mlp.fc1@tp1` | 4096 | 20480 | 2048 | 1.010 | 1.014 | `p224_s1` | per-tile efficiency residual at 99% util (p224_s1) |
| `glm.mlp.fc1@tp2` | 4096 | 10240 | 2048 | 1.018 | 1.021 | `p224_s1` | per-tile efficiency residual at 99% util (p224_s1) |
| `glm.mlp.fc1@tp2` | 8192 | 10240 | 2048 | 1.015 | 1.016 | `p224_s1` | per-tile efficiency residual at 99% util (p224_s1) |
| `mimo.lm_head@tp4` | 4096 | 37920 | 4096 | 1.019 | 1.017 | `p224_s1` | per-tile efficiency residual at 99% util (p224_s1) |
| `qwen9b.attn.qkv@tp1` | 4096 | 10240 | 4096 | 1.007 | 1.008 | `p224_s1` | per-tile efficiency residual at 99% util (p224_s1) |
| `qwen9b.attn.qkv@tp1` | 8192 | 10240 | 4096 | 1.014 | 1.014 | `p224_s1` | per-tile efficiency residual at 99% util (p224_s1) |
| `qwen9b.gdn.in_proj@tp1` | 16384 | 12352 | 4096 | 1.020 | 1.021 | `p240_s1` | per-tile efficiency residual at 99% util (p240_s1) |
| `glm.lm_head@tp1` | 1024 | 154880 | 2048 | 1.029 | 1.022 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `glm.lm_head@tp1` | 2048 | 154880 | 2048 | 1.035 | 1.034 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `glm.lm_head@tp2` | 2048 | 77440 | 2048 | 1.025 | 1.023 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `glm.lm_head@tp2` | 4096 | 77440 | 2048 | 1.013 | 1.013 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `glm.lm_head@tp2` | 8192 | 77440 | 2048 | 1.013 | 1.010 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `glm.lm_head@tp2` | 16384 | 77440 | 2048 | 1.012 | 1.012 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `glm.mlp.fc1@tp1` | 8192 | 20480 | 2048 | 1.020 | 1.018 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `glm.mlp.fc1@tp1` | 16384 | 20480 | 2048 | 1.025 | 1.025 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `glm.mlp.fc1@tp2` | 16384 | 10240 | 2048 | 1.024 | 1.020 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `mimo.lm_head@tp4` | 8192 | 37920 | 4096 | 1.027 | 1.022 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `mimo.lm_head@tp4` | 16384 | 37920 | 4096 | 1.021 | 1.009 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `qwen35b.attn.o+gdn.out@tp8` | 16384 | 2048 | 512 | 1.049 | 1.050 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `qwen35b.lm_head@tp4` | 16384 | 62080 | 2048 | 1.010 | 1.012 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `qwen35b.lm_head@tp8` | 8192 | 31040 | 2048 | 1.021 | 1.012 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `qwen35b.lm_head@tp8` | 16384 | 31040 | 2048 | 1.021 | 1.018 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `qwen9b.attn.o+gdn.out@tp1` | 8192 | 4096 | 4096 | 1.021 | 1.022 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `qwen9b.attn.o+gdn.out@tp1` | 16384 | 4096 | 4096 | 1.021 | 1.018 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `qwen9b.attn.o+gdn.out@tp4` | 8192 | 4096 | 1024 | 1.052 | 1.058 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `qwen9b.attn.o+gdn.out@tp4` | 16384 | 4096 | 1024 | 1.041 | 1.044 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `qwen9b.attn.qkv@tp1` | 16384 | 10240 | 4096 | 1.028 | 1.017 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `qwen9b.mlp.fc1@tp1` | 4096 | 24576 | 4096 | 1.012 | 1.015 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `qwen9b.mlp.fc1@tp1` | 8192 | 24576 | 4096 | 1.028 | 1.027 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `qwen9b.mlp.fc1@tp4` | 16384 | 6144 | 4096 | 1.024 | 1.022 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `qwen9b.mlp.fc2@tp1` | 16384 | 4096 | 12288 | 1.084 | 1.069 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `qwen9b.mlp.fc2@tp4` | 8192 | 4096 | 3072 | 1.017 | 1.021 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `qwen9b.mlp.fc2@tp4` | 16384 | 4096 | 3072 | 1.012 | 1.014 | `vwide_s1` | per-tile efficiency residual at 99% util (vwide_s1) |
| `glm.attn.o@tp1` | 16384 | 2048 | 5120 | 1.036 | 1.042 | `vwide_s2` | per-tile efficiency residual at 99% util (vwide_s2) |
| `glm.attn.o@tp2` | 16384 | 2048 | 2560 | 1.078 | 1.076 | `vwide_s2` | per-tile efficiency residual at 99% util (vwide_s2) |
| `glm.mlp.fc2@tp1` | 16384 | 2048 | 10240 | 1.022 | 1.027 | `vwide_s2` | per-tile efficiency residual at 99% util (vwide_s2) |
| `glm.mlp.fc2@tp2` | 16384 | 2048 | 1536 | 1.118 | 1.118 | `vwide_s2` | per-tile efficiency residual at 99% util (vwide_s2) |
| `qwen35b.attn.o+gdn.out@tp4` | 16384 | 2048 | 1024 | 1.167 | 1.162 | `vwide_s2` | per-tile efficiency residual at 99% util (vwide_s2) |
| `glm.lm_head@tp1` | 16384 | 154880 | 2048 | 0.989 | 1.016 | `vwide_s1` | power-capped row, flagged n<20 (harness) |
| `qwen9b.lm_head@tp1` | 4096 | 248320 | 4096 | 1.014 | 1.012 | `vwide_s1` | power-capped row, flagged n<20 (harness) |
| `qwen9b.lm_head@tp1` | 8192 | 248320 | 4096 | 1.078 | 1.016 | `vwide_s1` | power-capped row, flagged n<20 (harness) |
| `qwen9b.lm_head@tp4` | 16384 | 62080 | 4096 | 1.033 | 1.017 | `vwide_s1` | power-capped row, flagged n<20 (harness) |
| `qwen35b.attn.o+gdn.out@tp8` | 256 | 2048 | 512 | 1.127 | 1.132 | `narrow_s1` | quantisation: narrow_s1 at 86% modelled util |
| `qwen35b.shexp.fc1@tp4` | 256 | 256 | 2048 | 1.102 | 1.156 | `narrow_s2` | quantisation: narrow_s2 at 11% modelled util |
| `qwen35b.shexp.fc1@tp8` | 512 | 128 | 2048 | 1.082 | 1.131 | `narrow_s2` | quantisation: narrow_s2 at 11% modelled util |
| `qwen35b.shexp.fc1@tp4` | 512 | 256 | 2048 | 1.077 | 1.101 | `narrow_s2` | quantisation: narrow_s2 at 22% modelled util |
| `qwen35b.shexp.fc1@tp8` | 1024 | 128 | 2048 | 1.106 | 1.106 | `narrow_s2` | quantisation: narrow_s2 at 22% modelled util |
| `glm.mla.kv_down@tp1/2` | 256 | 576 | 2048 | 1.133 | 1.138 | `narrow_s2` | quantisation: narrow_s2 at 24% modelled util |
| `glm.mla.q_down@tp1/2` | 256 | 768 | 2048 | 1.101 | 1.123 | `narrow_s2` | quantisation: narrow_s2 at 32% modelled util |
| `qwen35b.shexp.fc1@tp4` | 1024 | 256 | 2048 | 1.072 | 1.110 | `narrow_s2` | quantisation: narrow_s2 at 43% modelled util |
| `qwen35b.shexp.fc1@tp8` | 2048 | 128 | 2048 | 1.099 | 1.116 | `narrow_s2` | quantisation: narrow_s2 at 43% modelled util |
| `glm.mla.kv_down@tp1/2` | 512 | 576 | 2048 | 1.088 | 1.091 | `narrow_s2` | quantisation: narrow_s2 at 49% modelled util |
| `qwen35b.attn.qkv@tp8` | 256 | 1152 | 2048 | 1.099 | 1.106 | `narrow_s2` | quantisation: narrow_s2 at 49% modelled util |
| `glm.mla.q_down@tp1/2` | 512 | 768 | 2048 | 1.024 | 1.054 | `narrow_s2` | quantisation: narrow_s2 at 65% modelled util |
| `glm.shexp.fc1@tp2` | 256 | 1536 | 2048 | 1.051 | 1.066 | `narrow_s2` | quantisation: narrow_s2 at 65% modelled util |
| `mimo.attn.qkv@tp4` | 256 | 1536 | 4096 | 1.093 | 1.098 | `narrow_s2` | quantisation: narrow_s2 at 65% modelled util |
| `qwen35b.gdn.in_proj@tp8` | 256 | 1544 | 2048 | 1.071 | 1.085 | `narrow_s2` | quantisation: narrow_s2 at 65% modelled util |
| `glm.attn.o@tp1` | 256 | 2048 | 5120 | 1.101 | 1.107 | `narrow_s2` | quantisation: narrow_s2 at 86% modelled util |
| `glm.attn.o@tp2` | 256 | 2048 | 2560 | 1.111 | 1.134 | `narrow_s2` | quantisation: narrow_s2 at 86% modelled util |
| `glm.mlp.fc2@tp1` | 256 | 2048 | 10240 | 1.073 | 1.066 | `narrow_s2` | quantisation: narrow_s2 at 86% modelled util |
| `glm.mlp.fc2@tp2` | 256 | 2048 | 1536 | 1.114 | 1.136 | `narrow_s2` | quantisation: narrow_s2 at 86% modelled util |
| `qwen35b.attn.o+gdn.out@tp4` | 256 | 2048 | 1024 | 1.072 | 1.080 | `narrow_s2` | quantisation: narrow_s2 at 86% modelled util |
| `qwen35b.shexp.fc1@tp4` | 2048 | 256 | 2048 | 1.103 | 1.115 | `narrow_s2` | quantisation: narrow_s2 at 86% modelled util |
| `qwen35b.shexp.fc1@tp8` | 4096 | 128 | 2048 | 1.105 | 1.092 | `narrow_s2` | quantisation: narrow_s2 at 86% modelled util |
| `glm.mla.kv_down@tp1/2` | 4096 | 576 | 2048 | 1.047 | 1.044 | `p144_s2` | quantisation: p144_s2 at 86% modelled util |
| `glm.mla.kv_down@tp1/2` | 8192 | 576 | 2048 | 1.081 | 1.081 | `p144_s2` | quantisation: p144_s2 at 86% modelled util |
| `glm.mla.kv_down@tp1/2` | 16384 | 576 | 2048 | 1.044 | 1.029 | `p192_s2` | quantisation: p192_s2 at 86% modelled util |
| `glm.mla.q_down@tp1/2` | 4096 | 768 | 2048 | 1.045 | 1.045 | `p192_s2` | quantisation: p192_s2 at 86% modelled util |
| `glm.mla.q_down@tp1/2` | 8192 | 768 | 2048 | 1.031 | 1.033 | `p192_s2` | quantisation: p192_s2 at 86% modelled util |
| `qwen35b.attn.o+gdn.out@tp8` | 512 | 2048 | 512 | 1.162 | 1.181 | `p64_s1` | quantisation: p64_s1 at 86% modelled util |
| `qwen9b.attn.o+gdn.out@tp1` | 256 | 4096 | 4096 | 1.239 | 1.228 | `p64_s1` | quantisation: p64_s1 at 86% modelled util |
| `qwen9b.attn.o+gdn.out@tp4` | 256 | 4096 | 1024 | 1.219 | 1.231 | `p64_s1` | quantisation: p64_s1 at 86% modelled util |
| `qwen9b.mlp.fc2@tp1` | 256 | 4096 | 12288 | 1.079 | 1.080 | `p64_s1` | quantisation: p64_s1 at 86% modelled util |
| `qwen9b.mlp.fc2@tp4` | 256 | 4096 | 3072 | 1.251 | 1.237 | `p64_s1` | quantisation: p64_s1 at 86% modelled util |
| `glm.attn.o@tp1` | 512 | 2048 | 5120 | 1.139 | 1.138 | `p64_s2` | quantisation: p64_s2 at 86% modelled util |
| `glm.attn.o@tp2` | 512 | 2048 | 2560 | 1.157 | 1.164 | `p64_s2` | quantisation: p64_s2 at 86% modelled util |
| `glm.mlp.fc2@tp1` | 512 | 2048 | 10240 | 1.095 | 1.092 | `p64_s2` | quantisation: p64_s2 at 86% modelled util |
| `glm.mlp.fc2@tp2` | 512 | 2048 | 1536 | 1.157 | 1.171 | `p64_s2` | quantisation: p64_s2 at 86% modelled util |
| `qwen35b.attn.o+gdn.out@tp4` | 512 | 2048 | 1024 | 1.159 | 1.178 | `p64_s2` | quantisation: p64_s2 at 86% modelled util |
| `qwen35b.shexp.fc1@tp4` | 4096 | 256 | 2048 | 1.168 | 1.179 | `p64_s2` | quantisation: p64_s2 at 86% modelled util |
| `qwen35b.shexp.fc1@tp8` | 8192 | 128 | 2048 | 1.215 | 1.212 | `p64_s2` | quantisation: p64_s2 at 86% modelled util |
| `qwen9b.attn.qkv@tp4` | 512 | 2560 | 4096 | 1.132 | 1.147 | `q192_s1` | quantisation: q192_s1 at 72% modelled util |
| `mimo.mlp.fc1@tp4` | 256 | 5504 | 4096 | 1.144 | 1.101 | `q192_s1` | quantisation: q192_s1 at 77% modelled util |
| `glm.shexp.fc1@tp1` | 512 | 3072 | 2048 | 1.065 | 1.096 | `q192_s1` | quantisation: q192_s1 at 86% modelled util |
| `qwen9b.mlp.fc1@tp4` | 256 | 6144 | 4096 | 1.174 | 1.145 | `q192_s1` | quantisation: q192_s1 at 86% modelled util |
| `qwen35b.gdn.in_proj@tp4` | 512 | 3088 | 2048 | 0.983 | 1.012 | `q192_s1` | quantisation: q192_s1 at 87% modelled util |
| `glm.mla.q_down@tp1/2` | 2048 | 768 | 2048 | 1.097 | 1.106 | `q192_s2` | quantisation: q192_s2 at 86% modelled util |
| `glm.shexp.fc1@tp2` | 1024 | 1536 | 2048 | 1.103 | 1.111 | `q192_s2` | quantisation: q192_s2 at 86% modelled util |
| `mimo.attn.qkv@tp4` | 1024 | 1536 | 4096 | 1.076 | 1.079 | `q192_s2` | quantisation: q192_s2 at 86% modelled util |
| `qwen35b.gdn.in_proj@tp8` | 1024 | 1544 | 2048 | 1.070 | 1.062 | `q192_s2` | quantisation: q192_s2 at 87% modelled util |
| `qwen9b.attn.qkv@tp4` | 256 | 2560 | 4096 | 1.343 | 1.344 | `q96_s1` | quantisation: q96_s1 at 72% modelled util |
| `glm.shexp.fc1@tp1` | 256 | 3072 | 2048 | 1.268 | 1.276 | `q96_s1` | quantisation: q96_s1 at 86% modelled util |
| `qwen35b.gdn.in_proj@tp4` | 256 | 3088 | 2048 | 1.179 | 1.177 | `q96_s1` | quantisation: q96_s1 at 87% modelled util |
| `qwen9b.gdn.in_proj@tp4` | 256 | 3088 | 4096 | 1.207 | 1.201 | `q96_s1` | quantisation: q96_s1 at 87% modelled util |
| `glm.mla.q_down@tp1/2` | 1024 | 768 | 2048 | 1.251 | 1.250 | `q96_s2` | quantisation: q96_s2 at 86% modelled util |
| `glm.shexp.fc1@tp2` | 512 | 1536 | 2048 | 1.276 | 1.311 | `q96_s2` | quantisation: q96_s2 at 86% modelled util |
| `mimo.attn.qkv@tp4` | 512 | 1536 | 4096 | 1.323 | 1.358 | `q96_s2` | quantisation: q96_s2 at 86% modelled util |
| `qwen35b.gdn.in_proj@tp8` | 512 | 1544 | 2048 | 1.289 | 1.299 | `q96_s2` | quantisation: q96_s2 at 87% modelled util |
| `glm.mla.q_down@tp1/2` | 16384 | 768 | 2048 | 1.039 | 1.029 | `vwide_s2` | quantisation: vwide_s2 at 86% modelled util |
| `qwen35b.shexp.fc1@tp4` | 16384 | 256 | 2048 | 1.059 | 1.054 | `vwide_s2` | quantisation: vwide_s2 at 86% modelled util |
| `qwen35b.attn.o+gdn.out@tp8` | 1024 | 2048 | 512 | 1.105 | 1.150 | `wide_s1` | quantisation: wide_s1 at 86% modelled util |
| `qwen9b.attn.o+gdn.out@tp1` | 512 | 4096 | 4096 | 1.001 | 1.001 | `wide_s1` | quantisation: wide_s1 at 86% modelled util |
| `qwen9b.attn.o+gdn.out@tp4` | 512 | 4096 | 1024 | 1.113 | 1.131 | `wide_s1` | quantisation: wide_s1 at 86% modelled util |
| `qwen9b.mlp.fc2@tp4` | 512 | 4096 | 3072 | 1.022 | 1.020 | `wide_s1` | quantisation: wide_s1 at 86% modelled util |
| `glm.attn.o@tp1` | 1024 | 2048 | 5120 | 1.022 | 1.014 | `wide_s2` | quantisation: wide_s2 at 86% modelled util |
| `glm.attn.o@tp2` | 1024 | 2048 | 2560 | 1.066 | 1.074 | `wide_s2` | quantisation: wide_s2 at 86% modelled util |
| `glm.mlp.fc2@tp2` | 1024 | 2048 | 1536 | 1.068 | 1.094 | `wide_s2` | quantisation: wide_s2 at 86% modelled util |
| `qwen35b.attn.o+gdn.out@tp4` | 1024 | 2048 | 1024 | 1.112 | 1.121 | `wide_s2` | quantisation: wide_s2 at 86% modelled util |
| `qwen35b.shexp.fc1@tp4` | 8192 | 256 | 2048 | 1.098 | 1.096 | `wide_s2` | quantisation: wide_s2 at 86% modelled util |
| `qwen35b.shexp.fc1@tp8` | 16384 | 128 | 2048 | 1.066 | 1.067 | `wide_s2` | quantisation: wide_s2 at 86% modelled util |
| `qwen35b.attn.qkv@tp8` | 512 | 1152 | 2048 | 1.076 | 1.055 | `narrow_s2` | sub-10us row (6.7us): fixed cost / dirty-L2 first touch |
| `glm.mla.kv_down@tp1/2` | 1024 | 576 | 2048 | 1.023 | 1.046 | `narrow_s2` | sub-10us row (7.0us): fixed cost / dirty-L2 first touch |
| `qwen35b.attn.qkv@tp4` | 256 | 2304 | 2048 | 1.100 | 1.109 | `narrow_s2` | sub-10us row (7.0us): fixed cost / dirty-L2 first touch |
| `qwen35b.attn.qkv@tp8` | 1024 | 1152 | 2048 | 1.293 | 1.303 | `p64_s2` | sub-10us row (7.4us): fixed cost / dirty-L2 first touch |
| `qwen35b.attn.o+gdn.out@tp8` | 2048 | 2048 | 512 | 1.060 | 1.086 | `p240_s1` | sub-10us row (7.5us): fixed cost / dirty-L2 first touch |
| `qwen35b.attn.qkv@tp4` | 512 | 2304 | 2048 | 1.282 | 1.290 | `p64_s2` | sub-10us row (7.7us): fixed cost / dirty-L2 first touch |
| `glm.mla.kv_down@tp1/2` | 2048 | 576 | 2048 | 1.206 | 1.215 | `p64_s2` | sub-10us row (8.1us): fixed cost / dirty-L2 first touch |
#### The 25-row foundation and census table, restated (same leases, n = 40, `--shapes all`)

| M | N | K | plan | ours µs (cold, A) | cuBLAS µs | **cold A** | warm A | cold B | vs Triton (cold A) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 1152 | 2048 | `narrow_al8_s2` | 6.66 | 12.58 | 0.529 | 0.457 | 0.549 | 0.293 |
| 32 | 1152 | 2048 | `narrow_s2` | 6.83 | 8.70 | 0.785 | 0.651 | 0.788 | 0.319 |
| 512 | 1152 | 2048 | `narrow_s2` | 7.23 | 6.72 | **1.076** | 1.032 | 1.053 | 0.356 |
| 4096 | 1152 | 2048 | `wide_s2` | 17.60 | 16.74 | **1.052** | 1.030 | 1.050 | 0.494 |
| 1 | 9216 | 2048 | `narrow_al8_s1` | 12.10 | 11.10 | **1.089** | 1.100 | 1.115 | 0.272 |
| 32 | 9216 | 2048 | `narrow_s1` | 12.40 | 10.69 | **1.160** | 1.359 | 1.164 | 0.311 |
| 512 | 9216 | 2048 | `vwide_s1` | 17.66 | 16.93 | **1.043** | 1.043 | 1.046 | 0.443 |
| 4096 | 9216 | 2048 | `vwide_s1` | 88.32 | 86.82 | **1.017** | 1.019 | 1.024 | 0.382 |
| 1 | 12352 | 2048 | `solo_al11_s1` | 14.62 | 18.58 | 0.787 | 0.665 | 0.810 | 0.282 |
| 32 | 12352 | 2048 | `solo_s1` | 15.55 | 13.95 | **1.115** | 1.073 | 1.112 | 0.335 |
| 4096 | 12352 | 2048 | `p208_s1` | 119.17 | 116.46 | **1.023** | 1.006 | 1.025 | 0.356 |
| 1 | 4096 | 4096 | `narrow_al8_s1` | 11.66 | 11.33 | **1.030** | 1.053 | 1.048 | 0.206 |
| 32 | 4096 | 4096 | `narrow_s1` | 12.54 | 11.33 | **1.107** | 0.775 | 1.084 | 0.235 |
| 512 | 4096 | 4096 | `wide_s1` | 18.30 | 18.02 | **1.016** | 1.018 | 1.012 | 0.469 |
| 4096 | 4096 | 4096 | `p240_s1` | 83.14 | 85.04 | 0.978 | 0.969 | 0.971 | 0.410 |
| 1 | 24576 | 4096 | `solo_al11_s1` | 44.35 | 47.58 | 0.932 | 0.895 | 0.927 | 0.310 |
| 32 | 24576 | 4096 | `solo_s1` | 50.24 | 44.88 | **1.119** | 1.106 | 1.131 | 0.397 |
| 4096 | 24576 | 4096 | `vwide_s1` | 461.89 | 455.85 | **1.013** | 1.002 | 1.012 | 0.347 |
| 1 | 14336 | 5120 | `solo_al11_s1` | 33.73 | 37.25 | 0.906 | 0.869 | 0.906 | 0.304 |
| 32 | 14336 | 5120 | `solo_s1` | 36.61 | 32.69 | **1.120** | 1.130 | 1.122 | 0.375 |
| 512 | 14336 | 5120 | `p208_s1` | 55.62 | 62.49 | 0.890 | 0.859 | 0.880 | 0.318 |
| 4096 | 14336 | 5120 | `p240_s1` | 338.40 | 364.21 | 0.929 | 0.932 | 0.929 | 0.342 |
| 1 | 5120 | 14336 | `narrow_al8_s1` | 38.75 | 38.16 | **1.016** | 1.042 | 1.032 | 0.245 |
| 32 | 5120 | 14336 | `narrow_s1` | 52.64 | 37.54 | **1.402** | 1.385 | 1.401 | 0.349 |
| 4096 | 5120 | 14336 | `p224_s1` | 351.33 | 352.21 | 0.998 | 1.006 | 1.003 | 0.343 |

25 rows; at or below cuBLAS cold: 9 on A, 8 on B.
The decode rows are within noise of §4.12 (the prologue fix and the round-5 epilogue left their
SASS paths unchanged in everything but the removed sentinel). The prefill rows moved with the new
families: `M=512 N=14336 K=5120` `p208` 0.890 (round 4 `vwide` 0.962), `M=4096 N=14336` `p240`
0.929 (0.970), `M=4096 N=5120 K=14336` `p224` 0.998 (`p192` 1.058), `M=4096 N=4096` `p240` 0.978
(1.014). `M=32 N=5120 K=14336` stays the worst row (1.402, gap 1).


---

### 4.23 Round 6, step 0: the baseline receipt, a clock-matched harness for the heaviest rows, and the 210 rows re-attributed by what cuBLAS actually launches

**0.1 Baseline receipt.** `--quick` battery on the round-5 tree, lease `b499601c`, `GPU-ef5a8300`, 24 → 25 C,
not contaminated: **PASS** (plan relation 1208/1208 at `--quick`, relations 9–12 green), 128 configurations,
profile **`06d0c31618055877`** (unchanged since round 5). `test_contract_cpu.py` 27/27 (the file has 27 tests
now; round 5 quoted 25).

**0.2 The compute-bound drift witness and the matched clock gate (gap 19).** `benchmark.py`:
`Witness.compute()` is a fixed fp16 `2048³` `torch.matmul` (~16 µs at 1965 MHz, tensor-bound, so its
duration tracks the SM clock; fp16 so its kernel name can never equal a bf16 provider's — attribution is by
exact name, and a clash raises). `--clock-gate matched` (default stays `fraction`) issues it before the
flush witness of every call, records its duration per call (`compute_witness_median_us`, per label), and on
rows whose cuBLAS call exceeds `LONG_CALL_US` runs strict alternation (`inner = 1`) in sessions of 40 rounds,
re-applying the gate after each session until every label has 40 valid calls or 10 sessions have run; a call
is dropped when its compute witness is more than 3 % from the row's median, for every provider alike.
`row_clock_mhz` (the median of the blocks' mean NVML clock) is reported in the JSON and the printed line.
Rows under `LONG_CALL_US` keep the 97 % fraction gate.

**One deviation from the plan, measured**: the plan also dropped calls whose block's mean NVML clock is more
than 3 % off the row median. On `M=16384 N=248320 K=4096` (20 ms a call, `SwPowerCap`) a call's duration
correlates with its compute witness at **+0.57 / +0.73 / +0.68** (cuBLAS / ours / control) and with its
block's mean NVML clock at **−0.20 / −0.30 / −0.24**: the 2 ms NVML sample is not a witness of a
power-capped call's speed. With both criteria **4 %** of calls passed (n = 13–16 after 400 rounds, lease
`73a9fa41`); with the compute witness alone 21 % pass. `MATCHED_GATE_ON_BLOCK_CLOCK = False` records the
clock without gating on it.

| row (matched gate, cold, `--control`) | ours µs | cuBLAS µs | ratio | control | n (ours, cuBLAS, ctl) | row clock |
|---|---:|---:|---:|---:|---|---:|
| M=4096 N=248320 K=4096 | 5091.6 | 4927.7 | 1.033 | 1.0001 | 79, 79, 79 | 1965 MHz |
| M=8192 N=248320 K=4096 | 10235.3 | 9812.4 | 1.043 | 1.0004 | 78, 80, 80 | 1965 MHz |
| **M=16384 N=248320 K=4096** (unmeasurable in round 5) | 21023.5 | 19475.3 | **1.080** | 1.0006 | 56, 51, 44 | **1882 MHz** |
| M=8192 N=154880 K=2048 | 3187.8 | 3096.7 | 1.029 | 1.0003 | 78, 79, 80 | 1965 MHz |
| M=16384 N=154880 K=2048 | 6464.5 | 6273.6 | 1.030 | 0.9998 | 78, 79, 80 | 1965 MHz |
| M=16384 N=62080 K=4096 | 5119.0 | 4899.9 | 1.045 | 0.9991 | 79, 80, 80 | 1965 MHz |

Lease `ef0ac621`, `GPU-087b0f09`, 25 → 31 C, not contaminated. **Gate 0.2 met**: control 0.9991–1.0006 on all
six, n ≥ 44 per label, the 20 ms row reported at a stated clock. The default (fraction) gate on round 5's
8-row validation set (lease `154c5283`, `GPU-feda1f0f`, 25 → 32 C): control 0.9992–1.0018 on six clean rows,
**1.0081 on `M=16384 N=24576`**, and `M=16384 N=154880` again n < 20 (10/24/19) — the code path of the
default gate is unchanged (one profiler session, no compute witness), so this is the harness's own spread
on this device, not a regression; round 5 read 0.9978–1.0023 on `GPU-ef5a8300`. Two earlier matched attempts
(leases `73a9fa41`, `eec0b896`, both `GPU-ef5a8300`) are the deviation's evidence above.

**0.3 The 210 round-5 rows above 1.00, re-attributed by cuBLAS's actual decomposition** (`S6/s0/reattribute.py`,
`S6/s0/reattribution.md`, CPU). The nvjet name `AxB_64xS_CxD[_2cta]_{h,v}_bz[_splitK]` decodes as **A = our-N
tile per CTA, B = our-M (token) tile per CTA, in both the `_h_` and `_v_` forms**; grid
`= roundup(ceil(N/A), C) · roundup(ceil(M/B), D)`. Validated against **12 ncu-observed grids** (§4.18's
`M=1024 N=2560`, review rows A–D, and the seven of 0.4 below). The plan's "`_h_` = transposed" reading is
**refuted**: `112x64_..._h` at `M=256 N=4096` issues `UTCHMMA.2CTA` with idesc `0x081c0490` = M 128, N 112,
i.e. 64 tokens per CTA on the UMMA M axis — the direct frame, as §4.18's `144x128_h` was. Only the 8- and
16-token tiles (`64x8`, `64x16`) are necessarily transposed (tcgen05 M is 64 or 128). Round 5's §4.10
reading of `128x32_64x10_4x1_v` at `M=32 N=14336` as "BN = 32, 448 tiles" is also corrected: it is **112
CTAs of 128 (N) × 32 (tokens)** (ncu grid 112).

Classes (precedence e, a1, c, a2, b1, d, b2, b3): **(a1) 21** cuBLAS's SM fill ≥ 1.15× ours (median 1.131,
max 1.344); **(a2) 41** our modelled utilisation < 90 % but cuBLAS's fill within 15 % — the same CTA count,
often the same tile (`M=512 N=1536 K=2048`: `q96_s2` 128 CTAs vs nvjet `96x64` pair 128 CTAs, 1.28;
`M=256 N=2048`: `narrow_s2` 128 CTAs vs nvjet `64x64` pair 128 CTAs, i.e. exactly our tile, 1.10–1.13);
**(c) 37** K ≤ 1536; **(b1) 21** S = 2 with kEpiStages = 1 (median 1.042, max 1.124; `vwide_s2` 1.055–1.093,
`p176_s2` up to 1.124); **(d) 6** sub-10 µs; **(b2) 53** S = 1, ≥ 90 % utilisation, ≤ 1.03 (median 1.018);
**(b3) 27** the rest; **(e) 4** power-capped. The planner's two findings both hold: most of round 5's
"quantisation" is per-tile cost at cuBLAS's own CTA count (41 a2 vs 21 a1), and the kEpiStages-1 `_s2` members
carry the high-utilisation residuals (and 14 more of them sit in (c): e.g. `M=16384 N=2048 K=1024 vwide_s2`
1.167).

**0.4 cuBLAS's choice on the (a1) rows, read off the hardware** (ncu LaunchStats, one process, lease
`61f1f9f5`, `GPU-ef5a8300`, 25 C; SASS lease `56120bb7`):

| M, N, K | nvjet kernel | grid | cluster | regs | smem | duration | what it is |
|---|---|---:|---:|---:|---:|---:|---|
| 256, 4096, 4096 | `112x64_64x14_1x2_2cta_h` | 148 | 2 | 255 | 223.7 KB | 13.86 µs | pair, 64 tokens × 112 N per CTA (idesc M128 N112), 14 stages |
| 512, 128, 2048 | `64x8_64x16_1x4_h` | 128 | 4 | 255 | 156.2 KB | 8.03 µs | single CTA, 8-token tile (transposed), 16 stages |
| 256, 768, 2048 | `64x32_64x16_2x4_2cta_h` | 96 | 8 | 255 | 180.7 KB | 8.00 µs | pair, 8-CTA cluster |
| 512, 2560, 4096 | `80x128_64x10_2x2_2cta_h` | 128 | 4 | 255 | 223.6 KB | 14.56 µs | pair 80 N × 256 tokens, 2×2 cluster |
| 1024, 1544, 2048 | `88x128_64x8_2x1_v` | 144 | 2 | 255 | 229.7 KB | 12.00 µs | single CTA, 88 N × 128 tokens |
| 1024, 10240, 4096 | `192x128_64x6_2x1_2cta_v` | 432 | 2 | 255 | 213.3 KB | 61.92 µs | pair, 2.92 waves |
| 32, 14336, 5120 | `128x32_64x10_4x1_v` | 112 | 4 | 255 | 221.6 KB | 28.26 µs | single CTA 128 N × 32 tokens |

### 4.24 Round 6, step 1: the per-tile timeline, ncu on both kernels, and the mechanism per class

**The probe** (README gap 6, closed): a scratch variant of `csrc/` with `-DISOEXEC_MM_SM100_TRACE=1`, one
`%globaltimer` read (32 ns resolution) per stamp by one thread into `[cta][16-tile ring][10 points]` plus an
8-word header, read back through `ext.read_trace()` (variant only; the package build is untouched). Stamp
points as the plan's 1.1. Six rows plus the control, 3 cold-L2 calls each (median kept); the same lease then
timed the **unstamped** package build and cuBLAS in record mode (n = 40, cold, `--control` 0.996–1.006).
Lease `96d284aa`, `GPU-ef5a8300`, 24 → 26 C, not contaminated. ncu (full set minus SourceCounters plus the
plan's explicit metrics, one process per invocation): ours lease `b285174c` (`GPU-ef5a8300`, 24 C), cuBLAS
`ca2d2447` (`GPU-087b0f09`, 25 C); PC sampling on P3 and P5: ours `dd7e9da3` / `0e9e49c6`, cuBLAS `a6e53894` /
`2b666a73` — all completed, no fault on any family. Raw: `S6/s1/trace_raw.json`, `trace_summary.json`,
`ncu_{ours,cublas}.csv`, `src_*.txt`, `sass_excerpts.md`; analyser `S6/s1/trace.py`, `trace_detail.py`.

**The tensor pipe on the round-5 build, re-read (round-5 gap):** P0 (`vwide_s1`, `M=16384 N=24576 K=4096`)
**96.9 % of elapsed, 99.2 % of active** — against cuBLAS's `256x256_64x4` 92.0 / 93.0 % on the same row, at
time parity (1946.7 against 1958.7 µs under ncu; 1927.7 against 1929.6 µs in record mode, 0.999).

**Readings** (median over pair-leader CTAs; full tables in `S6/s1/trace_table.md`, `trace_detail.md`, `ncu_*.csv`):

| id | row (class) | plan | ours / cuBLAS µs (record) | entry→first TMA | T_pro (entry→first UMMA) | G_issue (issuer idle between tiles) | tensor idle per tile boundary | issue-ahead backlog t11−t10 | T_read (tmem_full→release) | T_tail | ncu tensor-active ours / cuBLAS | ncu non-tensor active cycles per CTA ours / cuBLAS |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| P1 | 1024×2560×768 (c, 1 wave) | `p144_s1` | 7.52 / 6.93 (1.086) | 1.18 | 2.30 | — | — | 0.22 | 0.45 | 1.18 | 32.7 / 37.4 % | 6927 / 5626 clk (+0.70 µs) |
| P2 | 4096×2560×768 (c, 4 waves) | `p144_s1` | 17.12 / 14.14 (1.210) | 0.67 | 1.95 | 0.38 | 0.16 | 0.22 | 0.64 | 1.18 | 57.9 / 70.5 % | — |
| P3 | 16384×2048×1024 (c, kE 1) | `vwide_s2` | 49.36 / 42.78 (1.154) | 0.67 | 1.98 | **2.66** | **1.28** | 1.41 | 1.06 | 3.01 | 72.3 / 89.6 % | — |
| P4 | 4096×2048×1024 (c, kE 1) | `p240_s2` | 17.38 / 15.74 (1.104) | 0.64 | 2.18 | **2.43** | **1.38** | 1.12 | 1.12 | 2.78 | 58.5 / 67.1 % | — |
| P4′ | same | `wide_s2` (kE 2) | 18.86 (1.198) | 0.67 | 1.89 | 0.42 | 0.19 | 0.22 | 0.42 | 1.15 | 61.1 % | — |
| P5 | 512×1536×2048 (a2, 1 wave, nvjet's own CTA count) | `q96_s2` | 9.12 / 7.07 (1.290) | 0.70 | 1.70 | — | — | 0.13 | 0.26 | 0.74 | 23.1 / 32.5 % | 8824 / 5528 clk (+1.78 µs) |
| P6 | 8192×1544×2048 (b1, kE 1) | `p176_s2` | 38.24 / 34.75 (1.100) | 0.67 | 1.95 | **1.66** | **1.12** | 0.70 | 0.93 | 2.40 | 76.2 / 86.5 % | — |
| P0 | 16384×24576×4096 (control) | `vwide_s1` | 1924.6 / 1929.6 (0.997) | — | — | 0.48 | ~0 | 1.41 | 1.38 | 3.17 | 99.2 / 93.0 % | — |

`t11 − t10` is **not** an epilogue wait: UMMAs are asynchronous, so it is the issuer's issue-ahead backlog
(1R verdict 2): 0.70–1.41 µs where the mainloop is tensor-bound (P0, P3, P4, P6), 0.13–0.22 µs where it is
operand-starved (P1, P2, P5). Mainloop clocks per K-16 UMMA against the tensor floor: P3 129 against
128–135, P4 123 against 120–127 (at the floor), P6 107 against 88–93, P2 122 against 76, P5 88.6 against 24.

**The mechanisms (and what the data refuted):**
* **M-EPI1 — confirmed** on the kEpiStages-1 rows: the tensor pipe idles **1.12–1.38 µs at every tile
  boundary** (0.16–0.22 on every kE-2 row), the issuer's wait on the accumulator is 1.31–2.24 µs, and
  boundaries × idle + the longer tail explain ≥ 100 % of ours − cuBLAS on P3, P4 and P6. cuBLAS runs P6 with
  the SAME 176×128 per-CTA tile (nvjet `176x128_64x8_1x2_2cta`) at S = 1, i.e. with two accumulator stages.
* **M-FEED — confirmed** on P2 and P5 (renamed from M-CHAIN, which is refuted as stated): backlog ≈ 0,
  mainloop 1.6× (P2) and 3.7× (P5) the tensor floor, the implied operand latency = bytes in flight /
  throughput is 1.43 µs for `q96` (112 KB in flight) and 1.14 µs for `narrow` (192 KB); on P5 cuBLAS uses the
  same tile and CTA count with 15 stages and a 2×2 A-multicast cluster (L2 lookups 44.2 against our 63.5 MB).
* **M-PRO / M-TAIL — present, not separable by the probe**: entry → first TMA 0.64–0.70 µs (the foundation's
  L2-warm 0.70), first cold load ~1 µs, tails 0.74–1.18 µs; the only cuBLAS-comparable number is ncu's
  non-tensor active cycles, +0.70 µs (P1) and +1.78 µs (P5) with identical tensor cycles (3365 / 3362,
  2656 / 2657).
* **M-FILL — not a mechanism** (0.16–0.22 µs per boundary everywhere, the parity control included).
* **M-RASTER / M-BAL — not the limiter**: SM-active max/avg ≤ 1.06, lts2xbar 15–48 % busy on every row,
  and P0 is at parity with +37 % L2 lookups.
* **Staging bank conflicts are contention, not addressing** (feeds step 4): `STS.128` is emitted (not split);
  the conflict counter is **0 % on one-wave rows** (P1 3.97, P5 3.90 wavefronts per STS) and 44–59 % where the
  epilogue overlaps a running mainloop on the same tile (P2 7.16, `narrow_s2` 2 waves 9.58, P0 7.27).

#### 1R — the Fable review of this table, verbatim (`S6/s1/FABLE_1R.md`)

**1R verdict — round 6 (read-only; nothing run, nothing edited)**

**(i) Mechanisms**

1. **M-EPI1 — supported.** Discriminator: tensor idle per boundary `t9(t+1)−t11(t)` = 1.28/1.38/1.12 µs (P3/P4/P6) vs 0.16–0.22 on every kE-2 row; ×5–6 boundaries ≥ the whole P3 gap. The computation is right (over-estimates only by the t11 observation latency, ≤0.1 µs).
2. **Stamp misreading to fix:** `W_epi = t11−t10` is *not* epilogue wait; UMMAs are async, so it is the issuer's issue-ahead backlog. 0.70–1.41 µs on P3/P4/P6/P0 = issuer ahead (tensor-bound mainloop); 0.13–0.22 on P1/P2/P5/wide_s2/narrow_s2 = backlog ≈ 0 = operand-starved. Use it as the tensor-bound/feed-bound discriminator.
3. **Mechanism-table errors:** the "tensor-only" floors for S=2 rows are halved (vwide 128–135 clk, p240 120–127, p176 88–93, not 67/63/48) — P3/P4 mainloops run *at* the floor (129, 123), P6 ~15 % above. `clk/UMMA` uses a fixed 1.965 GHz; P0's 174 at 99.2 % tensor-active is a clock artefact (≈135 at ~1.5 GHz) — record the ClockSampler clock per probe.
4. **M-FEED (P2, P5) — supported, but not by the cited evidence.** Delete "lands 1.44 µs after issue": t8 is the serial issuer's observation, lower-bounded by t10(t), not a landing time. Delete "92 of 345 samples in full-barrier waits": site `0x200a0` = barrier index 20 = `dealloc_bar` (2·8+2·2), waited once per CTA by the FREE-3 release warp (128 warp-executions); 345 samples do not resolve the issuer. What does support M-FEED: W_epi ≈ 0 (verdict 2); clk/UMMA 122 vs 76 floor (P2), 88.6 vs 24 (P5); implied feed latency ≈ bytes-in-flight/throughput = 112 KB/78 GB·s⁻¹ = 1.43 µs (q96) ≈ 192 KB/168 GB·s⁻¹ = 1.14 µs (narrow) at 2× different depth; gap-4's chain floor (≤27 clk) explains ≤30 % of 88.6. M-CHAIN refuted as stated — agree.
5. **M-FILL — not a mechanism** (0.16–0.22 µs/boundary incl. P0). Agree.
6. **M-PRO/M-TAIL — present, not discriminated by the probe.** Add the ncu witness: non-tensor active cycles per CTA = `act_avg·(1−tens_act)`: P1 ours 6927 vs cuBLAS 5626 clk (+0.70 µs ≈ the 0.59 µs row gap); P5 8824 vs 5528 (+1.78 ≈ 2.08). Tensor cycles match exactly (3365/3362; 2656/2657). This is the only cuBLAS-comparable fixed-cost number; use it per row. `t13→t16` = 0.30 µs is the store drain cuBLAS also pays.
7. **M-RASTER/BAL — not the limiter.** SM-active max/avg ≤1.06; lts2xbar ≤48 %; P0 at parity with +37 % L2 lookups. Agree.

**(ii) Step-3 order, targets, pass/fail**

8. **3.1 first**, but implement as *all TMEM loads of a step in flight → one `wait::ld` → pack → hold packed u32 → arrive `tmem_empty` → stage/store*. T_read is ~0.06 + 0.25–0.3 µs per *step* (narrow 1 step 0.06; wide_s2 2 steps 0.42; p208 4 steps 1.15), so deferring staging alone is not enough; the serialised per-chunk `wait::ld` must go too. Register budget: vwide_s2 136 + 128 packed, p240_s2 157 + 120 → use kMergeChunk 16 during the hold; gate STACK/LOCAL 0; fallback = hold only steps > kStoreStages. Targets: b1 (21) + kE-1 rows of c (8) and a2 (7). Expect idle/boundary 1.28 → ≤0.5 µs; P3 1.156 → ~1.05, P6 → ~1.04, P4 → ~1.06; 6–8 b1 rows cross 1.00. Pass = A/B rule + probe re-read idle ≤0.5.
9. **Second: stage depth on q tiles.** q96 fits **15** stages (15×14336 + 16384 + 392 + 16 = 231 832 ≤ 232 448 B; README's "most that fits = 8" is wrong — 96 KB free), q192 9 (10 with STOREST 1). PRO 6 init loop has no 32-lane cap; `a_lo` shuffles allow ≤32. Targets: a2 q rows (10, 1.07–1.36). Expect P5 mainloop 5.73 → ~3.3–3.8 µs, row 9.12 → ~6.8–7.5 (cuBLAS 7.07). Pass = P5 ≤1.00.
10. **Third: STOREST 1 → 8 stages on p144/p176 `_s1`** (K ≤ 1536 c rows, P2-class ~14). +14 % bytes in flight; expect −3–5 % on P2. kE-2 members only (on kE-1 only after 3.1). §6's STOREST-1 rejection was on the serialised store path, which 3.1 removes.
11. **Skip 3.2** (T_pro excess over the foundation's 0.70 ≈ 0), **3.4** (drain is shared), **3.6** (verdict 7). Skip **3.1(ii)** cost term until 3.1(i) lands; re-derive from the new G_issue.

**(iii) Step 2**

12. **Not the smallest set, and aimed at the wrong tile class.** `coverage.py`'s `legal` excludes BM-64 pairs with BN%32≠0, so it never sees that cuBLAS's (a1) tiles are *2cta pairs with 64 tokens/CTA* (idesc M128 N112 = our `q112`; 144x64/80x64/48x64 = `q144`/`q80`/`q48`; 112x128 = `p112`). Build: **q112_s1, q144_s1, q80_s1, q48_s2, p112_s1, q32_s2** at max stages — one new **8-column store step** on the 2x2 atom (halves 56/72/40/24 = …+8; 16-byte box rows, SWIZZLE_NONE; UMMA N%16 holds), no new TMEM layout. Covers 16/21 at cuBLAS's CTA count with full-rate pair UMMAs regardless of the M=64 question. q32 lost in round 5 at 96 KB in flight vs narrow's 192 (M-FEED) — re-test at 16 stages.
13. **Rate witness: keep as a gate, but redesign.** u64/u112 vs narrow is confounded by the 27-clk chain floor (16–28 clk tensor) and by feed. Use `u256_s1` vs `solo_s1` K-slope at **one CTA, warm L2** (same MACs/UMMA, 64 vs 128 clk floor): ratio ≥1.8 → half-rate. Outcome: half-rate → no u-family, 2.2 not built; full-rate → u-families only where verdict-12's pairs still lose (none expected; u16 is chain-bound at either rate).
14. **2.6 transposed-frame gap:** M=256 N=256, M=512 N=128 (no in-frame tile reaches 128 CTAs: u16 gives 64); M=512 N=256, M=1024 N=128, M=256 N=576 (u16 matches the count but needs 2.2's code; file there pending 13). M=256 N=768/1152 and M=1024 N=256 are q32 rows.
15. **Skip 2.5**: P5 is feed-bound, not chain-bound, and a cta_group::1 per segment doubles B bytes/SM (§5 solo rejection).

**(iv) Bits**

16. **None alter bits**: 3.1 keeps `merge_tree_cols` and `pack_bf16` per element in the same order (hold *packed bf16* only after the merge; never re-associate or round partials); stages, STOREST, multicast touch no arithmetic; the 8-column step and any M=64 layout are addressing — battery/plan relation gate them. Keep `_part`/fold paths on the old epilogue.

**(v) Steps 4–5**

17. **Step 4 → 4.1 only.** kE-1 rows show 5–19 % extra wavefronts (P4 0.23/STS, P3 4.77), cuBLAS 4.89; after 3.1 staging is off the critical path. Build 4.2 only if 3.1's probe re-read shows T_epi exposed.
18. **Step 5 → replace `vwide_mc1` with `q96_mc1_s2`/`q192_mc1`** (cuBLAS's 2x2 on P5), one build after verdict 9. P0 is at 99.2 % tensor-active; nothing wide is L2-bound.
19. Order: 3.1 → 9 → 12 (+13 in parallel, CPU/one-CTA) → 10 → 18 → 6.

**Applied**: verdicts 2–7 (the corrections above), 8 (3.1 built as "all loads of a step in flight → one
wait → pack → hold → release", §4.26), 9 (q stages, §4.26), 10 (STOREST 1, §4.26), 11 (3.2, 3.4, 3.6 and
3.1(ii) not built as primary changes; 3.1(ii) and FILL bit 3 measured anyway, §4.26), 12 and 13 (the step-2
family set and the rate witness, §4.25), 14 (the transposed rows filed under gap 2.6), 15 (2.5 not built),
16 (bits: every variant ran the battery and a bitwise A-vs-B check before timing), 17 (step 4 is 4.1 only,
§4.27), 18 (`q96_mc1_s2` / `q192_mc1_s1` measured — **and** the plan's `vwide_mc1_s1`, §4.28). **Not applied**:
verdict 18's "replace" — the user's instruction named `vwide_mc1_s1`, so it was built beside the q members.

### 4.25 Round 6, step 2: cuBLAS's own (a1) tiles — built, bit-gated, measured; the (a1) bar is blocked by fixed cost, not fill

**What was built (1R verdicts 12, 13).** The step-0.4 hardware reading shows cuBLAS serves the (a1) rows with
**pairs of 64 tokens per CTA** (`112x64_..._2cta`: idesc M 128 N 112) — our BM-64 pair at BN 112 / 144 / 80,
which the round-5 epilogue could not store because their column halves (56 / 72 / 40) are not 16-multiples.
So the change is one new **8-column store step** on the 2×2 atom (`kHas8`, a 16-byte box row, no swizzle,
one more C map width; `Cfg` admits BN % 16 on the 2×2 atom) and no new tensor-memory layout. Families at the
most stages that fit 227 KB: `q112_s1` (14), `q144_s1` (11), `q80_s1` (16), `q48_s2` (19), `q32_s2` (16) and the
256×112 pair `p112_s1` (8). `ptxas` STACK 0 / LOCAL 0 on all 138 functions of that build.

**The single-CTA M = 64 instruction is half rate** (verdict 13's witness, the gate before any `u` family):
`u256_s1` (64×256, one SM) against `solo_s1` (128×128, the same MACs per UMMA) at one CTA, warm L2, split forced
to 1, K ∈ {2048, 4096, 8192, 16384}: slope **4.427 against 2.281 µs per 1024 K = 1.94×** (lease `edd291a4`,
`GPU-ef5a8300`, 22 C; `S6/s2/rate_witness.json`) — 69.2 against 35.6 ns per K-16 UMMA. The `cta_group::1`
M = 64 atom (written and compiled, `S6/s2/patch_m64.py`) is therefore **not shipped**: §2.2 is not built and no
`u` family exists. The 8/16-token tiles cuBLAS uses on N ≤ 576 need the transposed frame (gap 23).

**Bits, then the sanitizer.** Full battery on the step-2 build (lease `edd291a4`, after a contaminated
attempt `0bd8d5c7` was discarded): **PASS**, accuracy 100/100, unsplit == cuBLAS 28/28, batch composition
24/24, **plan relation 1572/1572**, grid 40/40, graph 8/8, merge 16/16, relations 9–12 green (338 / 400 / 420 /
533). compute-sanitizer (lease `18e4336f`, `GPU-087b0f09`, 23 C), memcheck + synccheck, `--check` against
another plan at the same split:

| config | M, N, K | memcheck | synccheck | bits |
|---|---|---|---|---|
| `q112_s1` | 256, 4096, 4096 · 1, 4096, 4096 · 1000, 4096, 4096 | 0 errors | 0 errors | identical (vs `narrow_s1`, `narrow_a16_s1`) |
| `q144_s1` | 256, 5120, 768 | 0 | 0 | identical |
| `q80_s1` | 256, 2560, 4096 | 0 | 0 | identical |
| `q48_s2` | 256, 1536, 2048 · 1000, 1536, 2048 | 0 | 0 | identical (vs `narrow_s2`) |
| `q32_s2` | 256, 1152, 2048 | 0 | 0 | identical |
| `p112_s1` | 512, 4096, 1024 | 0 | 0 | identical |

**The sweep** (record, cold, n = 40, every compiled whole-tree candidate including the six, all 116 measurable
M ≤ 1024 RL rows — `M=1024 N=24576` lost every label to the clock gate; same lease; `S6/s2/sweep_le1024.json`,
`analysis.md`, `subsets.txt`). `q32_s2` and `q48_s2` lose on every row they could serve (1.32–1.44 against
`narrow_s2`'s 1.06–1.15: 16 K blocks a segment at a 64-deep block, the round-5 `q32` result again) and are not
shipped. The rule ships the other four, appended to `_TILE_GEOM` in this order and offered only while
**M ≤ `ROUND6_FAMILY_M_MAX` = 1024 and K ≥ `ROUND6_FAMILY_MIN_K` = 1024**:

| rule over the sweep | picks oracle-best | within 3 % of oracle | median | rows ≤ 1.00 |
|---|---:|---:|---:|---:|
| round 5 (12 families) | — | — | 1.073 | 30/112 |
| + all six round-6 families | 80/112 | 91/112 (81.2 %) | 1.071 | 31/112 |
| **+ q112, q144, q80, p112 (shipped; K bound added after)** | 94/112 | **105/112 (93.8 %)** | 1.069 | 31/112 |
| oracle | — | — | 1.069 | 31/112 |

M > 1024 plan changes: **0 of 160** (CPU, `plan_for` before and after). Rows the shipped rule moves (sweep
ratios, round-5 plan → new): `M=256 N=4096 K=12288` `p64_s1` 1.078 → **`q112_s1` 0.893**; `M=512 N=4096 K=12288`
`wide_s1` 0.979 → `p112_s1` 0.963; `M=512 N=4096 K=4096` 0.997 → 0.988; `M=512 N=4096 K=3072` 1.020 → 1.008;
`M=256 N=4096 K=4096` 1.220 → **1.072**; `K=3072` 1.242 → 1.149; `K=1024` 1.207 → 1.202; `M=512 N=4096 K=1024`
1.122 → 1.114; `M=512 N=2560 K=4096` `q192_s1` 1.144 → `q144_s1` 1.053; `M=256 N=2560 K=4096` 1.318 → `q80_s1`
1.253. The K bound is the measured loss at K = 768: the model would send `M=256/512 N=2560` to `q80`/`q144`
(1.198 / 1.224 against `q96`/`q192`'s 1.160 / 1.178).

**Gate 2: BLOCKED on its (a1) clauses**, met on the rest. (a1) rows at or below cuBLAS: **0/20** (wanted ≥ 50 %);
better than the round-5 plan: **6/20** (wanted ≥ 90 %; the oracle itself improves 7/20); (a1) median 1.123 →
1.118. Agreement 93.8 % (≥ 85 %, met); no M > 1024 change (met); battery and sanitizer green (met). The
block review (a second Fable review; verbatim below) and its one concrete fix:

> 1. Gate 2 as written is not meetable with in-frame tiles. 12 of the 20 (a1) rows (M=256: N ∈ {256, 576, 768, 1152, 1536, 1544}; M=512: N ∈ {128, 256, 576, 768}; M=1024: N ∈ {128, 256}) are served by cuBLAS with 8/16/32/48-token tiles at 96–148 CTAs. Our finest in-frame tile is 128 tokens × 64 (16–100 CTAs); the oracle over all 17 compiled S=2 candidates is `narrow_s2` itself at 1.06–1.15, and the 148-CTA pairs we built to match cuBLAS's count lose (q32_s2/q48_s2 1.32–1.44: 16 k-blocks per segment, overhead-dominated). The gap is 0.4–0.9 µs on 5.5–6.7 µs rows — per-CTA fixed cost, which no tile choice reaches. 2 more rows (N=2560 K=768 at M=256/512) have q96_s1/q192_s1 as oracle; the K=768 fill (gap 14) is not a family problem. The 6 rows where a new family wins are at cuBLAS's own decomposition (q112_s1 = nvjet 112x64_64x14, 148 CTAs, 14 stages) and still 1.072: 0.98 µs of fixed cost per one-wave row (ncu P1: +0.70 µs non-tensor active cycles; trace: 0.64–0.70 to first TMA, 0.74–1.18 tail). "≤ cuBLAS on ≥ 50 %" requires fixed-cost parity, which is step 3's subject, not step 2's. Judge step 2 on: agreement 105/112 (93.8 %, gate ≥ 85 %, met); every (a1) row whose oracle is a new family improved (6/6; rule hits the oracle on 5, misses q144 at 256×4096×1024 by 4 %); (a1) median 1.123 → 1.118, max 1.318 → 1.253; M ≤ 1024 median 1.0708 → 1.0694; 0/160 M > 1024 plan changes (CPU-verified, even without an M bound); battery/sanitizer green. Record the (a1) 50 %/90 % clauses as failed with the reasons above.
> 2. The one re-attempt: FILL 10 on the two prefill aliases. Change `/*FILL*/2` → `/*FILL*/10` in `PairN` and `QuadN` […] Decode templates (`narrow*`, `solo*`, aliased) stay FILL 2 […] A/B per the round rules on the 15 M ≤ 1024 rows whose shipped pick is q112/q144/q80/p112 […] plus the 12-row control. Expected: 256×4096×4096 q112_s1 1.072 → 1.046–1.062; 256×4096×1024 1.202 → 1.15–1.18; 512×4096×1024 p112_s1 1.114 → 1.07–1.10; no row crosses 1.00. Adopt if median var/base ≤ 0.99 on the targeted rows and the control holds; otherwise record in §5 with the numbers. If the sanitizer flags anything on FILL 10 at M=1/1000, drop it — do not try bit 4.
> 3. The rule to ship. Append to `_TILE_GEOM`, in this order […]: `"q112": (64,112,2)`, `"q144": (64,144,2)`, `"q80": (64,80,2)`, `"p112": (128,112,2)`; `_CONFIGS` entries at SPC 1 only (`q112_s1` 14 st, `q144_s1` 11, `q80_s1` 16, `p112_s1` 8); `_MAX_SPC` = 1. In `_prefill_family_by_cost`, filter `avail` with `f not in _ROUND6_FAMILIES or M <= ROUND6_FAMILY_M_MAX`, `ROUND6_FAMILY_M_MAX = 1024` (the plan's name `SINGLE_CTA_M_MAX` is wrong — these are pairs). […] Do not ship `q32_s2`, `q48_s2` (remove from ENTRY; §5 with 1.32–1.44, as round 5 did for q32). No `_part` twins unless `test_contract_cpu.py` demands them […].
> 4. Record as gaps. (i) The 12 sub-64-token (a1) rows, with cuBLAS's tile/CTA counts, filed under the 2.6 transposed-frame design; (ii) the 2 K=768 N=2560 rows → gap 14; (iii) the 0.98 µs one-wave fixed cost at cuBLAS's own decomposition (q112 row), owned by step 3 (3.1 epilogue, prologue); (iv) the u-family not built: K-slope witness 1.94× → half-rate M=64 cta_group::1; (v) 2.5 not built: step 1 attributes the S=2 M ≤ 512 rows to feed/fixed cost, not the chain (verdict 15); design and rows filed; (vi) the rule's one (a1) oracle miss (q112 vs q144 at K=1024, K-blind rule).

**The re-attempt, measured** (shipped tree vs the same tree with FILL 10 on `PairN`/`QuadN`, lease `76dd05bd`
below, `GPU-ef5a8300`; sanitizer `92fc7b37` clean at M ∈ {1, 1000, 512}): the 13 rows the shipped rule puts on
the new families, median **1.0025** (0.9916–1.0136), control 1.0006 (0.9957–1.0093), same-callable control
0.9930–1.0096 — **not adopted**; the block stands and is recorded (gaps 23–25). Applied from the review: 3 (the
rule, plus the measured K bound), the `q32`/`q48` deletion, and 4 (the gaps). The earlier FILL 10 A/B on the
66 M ≤ 1024 PairN/QuadN rows of the round-5 rule (§4.26) agrees: 1.0035.

### 4.26 Round 6, step 3: one change per mechanism, A/B'd — one member adopted, four rejected with numbers

Every A/B below is two scratch builds of one source tree differing in one change, both loaded in ONE
process (`S6/vab2.py`), run in one rotation in record mode (cold, clock-gated, n = 40, `--control`), after
the battery on the variant build and a bitwise A-vs-B check on every row; the 12-row control set plus the
three other decode foundation rows (`M=1/32 × N=1152 K=2048`, `M=1 N=14336 K=5120`) ride in every rotation.
Rule: adopt if the targeted median ≤ 0.99, no targeted row > 1.005, control median ≥ 0.995 and no control
row > 1.005.

| change (mechanism) | build / lease, device, entry °C | targeted rows | targeted var/base median (range) | control set median (range) | same-callable control | verdict |
|---|---|---:|---|---|---|---|
| **3.1 EPIRA** (M-EPI1): on kEpiStages-1 plans read + merge + RNE-pack every step (all loads of a step in flight, one `wait::ld`), first `kStoreStages` steps straight into the drained slab, the rest held packed in registers; release; then store | `epira64` / `e946cf77`, `GPU-ef5a8300`, 23 | 35 (every RL row on a kE-1 plan) | **0.9986** (0.9845–1.0223) | 1.0000 (0.9901–1.0072) | 0.9858–1.0066 | **rejected** |
| 3.1(ii) exposed-epilogue cost term `waves · E` on kE-1 members | offline, round-5 sweep (98 S = 2 rows) | 98 | agreement 92 → 87 / 77 / 63 at E = 1000 / 2000 / 2500 clk | — | — | **rejected** |
| **q stages** (M-FEED, verdict 9): `q96` 8 → 15, `q192` 8 → 9 | `bq` / `6ca256ee`, `GPU-ef5a8300`, 22 | 20 (every RL row on a `q` plan) | 0.9752 (0.9211–1.0599) | 0.9996 (0.9964–1.0092) | 0.9912–1.0067 | **`q192_s2` @ 9 adopted** (0.9616 / 0.9888 / 0.9906); `q96_s2` @ 15 rejected (1.035 / 1.038 / 1.060); `q96_s1` @ 15 and `q192_s1` @ 9 rejected on the rule (K ≥ 2048 rows 0.921–0.992, K = 768 rows 1.026 / 1.012) |
| **STOREST 1 + 8 stages on `p144_s1`** (M-FEED at short K, verdict 10) | `st1` / `1d7a43ac`, `GPU-087b0f09`, 23 | 11 (every RL row on `p144_s1`) | 0.9836 (0.9424–1.0586) | 0.9989 (0.9934–1.0070) | 0.9918–1.0048 | **rejected**: one-wave K = 768 rows 1.039 / 1.059, `256×10240×2048` 1.013 (the 4-wave K = 768 row gains 5.8 %) |
| **FILL 10** (bit 3: scheduler inside the split cluster arrival) on `PairN`/`QuadN` (M-PRO, 3.2(b)) | `fill10` / `0f5dffcc`, `GPU-087b0f09`, 23 | 66 (every M ≤ 1024 row on a PairN/QuadN plan) | 1.0035 (0.9975–1.0218) | 1.0005 (0.9953–1.0054) | 0.9622–1.0100 (one row) | **rejected** (the foundation's "small loss at ≥ 72 clusters") |

Per-row tables: `S6/s3/{epira,q,st1,fill10}_ab.md`, raw `S6/s3/*_ab.json`. Bits: every variant identical to
its base on every timed row, battery PASS on every variant (`--quick`; the adopted `q192_s2` change also in
the full step-2/5 batteries). compute-sanitizer memcheck + synccheck, 0 errors and bit-identical under
`--check`: EPIRA ×5 specs (lease `b72bc180`), q stages ×4 (`ebefc55f`), STOREST 1 ×4 (`47da8dfb`).

**The EPIRA race, found by the bit check before any timing.** The first EPIRA build committed the two slab
stages' TMA stores as ONE bulk group, so the next step's `tma_store_wait<kStoreStages − 1>` did not free the
stage it was about to overwrite: the battery failed 50 claims and all 35 timed rows differed from the base
(lease `e7c4ff31`), while compute-sanitizer, which serialises, saw bit-identical output (lease `4e7e51a4`).
One bulk group per slab stage fixed it.

**Why EPIRA does not pay — the probe re-read** (lease `8327d792`, `GPU-ef5a8300`, 22 C, EPIRA trace build vs
the round-5 trace build, same rows):

| row | T_read base → EPIRA | G_issue base → EPIRA | tensor idle / boundary base → EPIRA | T_main (mainloop of the next tile) base → EPIRA |
|---|---|---|---|---|
| P3 `vwide_s2` | 1.06 → 0.61 µs | 2.62 → 1.95 | ≈1.21 → ≈0.73 | **4.10 → 4.35** |
| P4 `p240_s2` | 1.12 → 0.54 | 2.43 → 1.73 | ≈1.34 → ≈0.77 | **4.00 → 4.26** |
| P6 `p176_s2` | 0.93 → 0.42 | 1.54 → 1.06 | ≈1.00 → ≈0.52 | **6.93 → 7.33** |

The exposed accumulator read halves, exactly as designed, but the staging and stores it moves now run under
the next tile's mainloop and slow it by 6 % (shared-memory traffic of `st.shared` and the TMA store's slab
reads against the UMMA operand reads and the TMA loads); the two nearly cancel. With one accumulator stage
the remaining idle is the issue-ahead backlog the issuer cannot start past. 3.1(iii): the structural fix is
§2.5's cluster pair (two accumulator stages at S = 2), recorded as gap 22.

### 4.27 Round 6, step 4: the epilogue staging "bank conflicts" are contention, not addressing (gap 20) — 4.1 only

Per the 1R verdict 17, 4.1 (read before changing) and no 4.2 build unless EPIRA's probe re-read showed the
epilogue exposed (it did not: EPIRA was rejected for the opposite reason, §4.26).

* **SASS**: the swizzled 16-byte staging store is emitted as one `STS.128` (`S6/s1/sass_excerpts.md`, ours
  P3 at `c3fd0`), not split.
* **Arithmetic** (lane → `box_row = rw·32 + lane`, unit `j ^ phase`, 8 lanes per `STS.128` wavefront): for
  128-byte rows `phase = row & 7`, so lanes 0–7 write 8 distinct 16-byte groups; for 64-byte rows (two rows per
  128-byte line, `phase = (row/2) & 3`) the 8 lanes hit groups `{j^k, 4 + (j^k)}`, k = 0..3 — 8 distinct; for
  32-byte rows (`phase = (row/4) & 1`) `{2r + j}` and `{2r + (j^1)}` — 8 distinct; for the 8-column step (16-byte
  rows, no swizzle) 8 consecutive rows are 128 contiguous bytes. **The address pattern is conflict-free for
  every row width.**
* **Counters** (ncu, §4.24 leases): extra wavefronts per `STS.128` are **0 % on every one-wave row** (P1
  `p144_s1` 3.97, P5 `q96_s2` 3.90) and 16–59 % only where the epilogue runs under a live mainloop of the same
  CTA (P2 `p144_s1` 4 waves 7.16, P0 7.27, `narrow_s2` 2 waves 9.58, P3 4.77, P4 4.22, P6 4.75): the counter
  is charging arbitration against the TMA loads and UMMA operand reads in the same shared memory, not a
  same-bank address collision. nvjet's `STSM` reads 4.9–5.2 under the same overlap.
* So candidate (A) has no defect to remove and (B) `stmatrix` moves the same 16 B per thread into the same
  arbitration. Not built. **Gate 4** is recorded as: no change; battery/sanitizer/A-B not applicable; the
  §4.26 EPIRA re-read is the measurement that the staging traffic, not its addressing, is what costs time.

### 4.28 Round 6, step 5: multicast, measured on two devices — slower everywhere, not selected

Build `mc` (the adopted tree + `vwide_mc1_s1` = `WideMc` at the 256×256 tile, and per the 1R verdict 18
cuBLAS's own P5 cluster on the BM-64 pairs: `q96_mc1_s2`, `q192_mc1_s1`, 2×2, A multicast, 8 stages). Full
battery PASS, plan relation 1524/1524 including the three new members (lease `e38d4396`). compute-sanitizer
memcheck + synccheck 0 errors, bit-identical, on `vwide_mc1_s1` at `M=1 N=1152 K=2048` and `M=16384 N=24576
K=4096` (the four-CTA exit barrier of §4.16), `q96_mc1_s2` at M ∈ {512, 1, 1000}, `q192_mc1_s1` (lease
`5dfb3bd1`). Record mode, cold, n = 40, `--control`: A = `GPU-ef5a8300` (lease `e38d4396`, 22 C), B =
`GPU-087b0f09` (lease `d1245d2c`, 23 C). Ratio = multicast member / its non-multicast base, same process:

| row | base | variant | var/base A | var/base B | base/cuBLAS A | ctl A | ctl B |
|---|---|---|---:|---:|---:|---:|---:|
| 512x4096x4096 | wide_s1 | wide_mc1_s1 | 1.0705 | 1.0592 | 0.998 | 1.0018 | 0.9939 |
| 512x4096x4096 | wide_s1 | wide_mc2_s1 | 1.0458 | 1.0331 | 0.998 | 1.0018 | 0.9939 |
| 512x4096x1024 | wide_s1 | wide_mc1_s1 | 1.0833 | 1.0898 | 1.124 | 0.9962 | 1.0000 |
| 512x4096x1024 | wide_s1 | wide_mc2_s1 | 1.1124 | 1.1055 | 1.124 | 0.9962 | 1.0000 |
| 1024x4096x4096 | wide_s1 | wide_mc1_s1 | 1.0705 | 1.0593 | 1.095 | 0.9981 | 0.9981 |
| 1024x4096x4096 | wide_s1 | wide_mc2_s1 | 1.0628 | 1.0494 | 1.095 | 0.9981 | 0.9981 |
| 16384x24576x4096 | vwide_s1 | vwide_mc1_s1 | 1.0521 | 1.0522 | 0.997 | 1.0000 | 0.9994 |
| 8192x4096x4096 | vwide_s1 | vwide_mc1_s1 | 1.1094 | 1.0874 | 1.019 | 0.9650 | 0.9892 |
| 8192x9216x2048 | vwide_s1 | vwide_mc1_s1 | 1.1135 | 1.0932 | 1.009 | 0.9841 | 0.9733 |
| 512x1536x2048 | q96_s2 | q96_mc1_s2 | 1.0958 | 1.1138 | 1.293 | 0.9999 | 0.9999 |
| 512x1544x2048 | q96_s2 | q96_mc1_s2 | 1.5366 | 1.5593 | 1.287 | 1.0000 | 0.9965 |
| 1024x768x2048 | q96_s2 | q96_mc1_s2 | 1.1136 | 1.1103 | 1.262 | 0.9965 | 1.0000 |
| 512x1536x4096 | q96_s2 | q96_mc1_s2 | 1.0851 | 1.1057 | 1.366 | 1.0012 | 1.0000 |
| 512x3088x2048 | q192_s1 | q192_mc1_s1 | 1.5279 | 1.5452 | 1.003 | 1.0030 | 0.9984 |
| 512x2560x4096 | q192_s1 | q192_mc1_s1 | 1.0877 | 1.0793 | 1.142 | 1.0010 | 0.9979 |
| 256x6144x4096 | q192_s1 | q192_mc1_s1 | 1.0866 | 1.0707 | 1.140 | 0.9960 | 1.0008 |
| 512x3072x2048 | q192_s1 | q192_mc1_s1 | 1.1080 | 1.1236 | 1.102 | 1.0000 | 1.0015 |
| 256x5504x4096 | q192_s1 | q192_mc1_s1 | 1.1027 | 1.0675 | 1.095 | 1.0000 | 1.0083 |

**No member wins on either device** (3–56 % slower; the `q96_mc1` / `q192_mc1` rows whose N does not fill the
2×2 cluster grid — N = 1544, 3088 — lose 53–56 %). Two rows' same-callable control read 0.965 / 0.973
(`M=8192 N=4096` and `N=9216` on one device each), far inside the 9–11 % loss. TileFoundry's mechanism stands:
a cross-pair multicast turns the stage-empty barrier into a whole-cluster barrier and locksteps the two pairs,
which costs more than the halved A traffic saves, and per §4.24 no row here is L2-bandwidth-bound. The
four-CTA occupancy cap (`cudaOccupancyMaxActiveClusters`) is applied inside `Runner::run` and is not exported
to Python, so it was not recorded per row. All five multicast members stay compiled, gated and unselected.

### 4.29 Round 6, step 6: the RL matrix re-measured — round 6's primary table (superseded by §4.30)

Final build: **133 configurations, profile `a495c74db19ed03e`**, table digest unchanged
**`98452305060f4ff857ae9904`**; `integration.record()` = `('sm100_tcgen05_segtree', 'sm100_tcgen05_segtree_v1',
'98452305060f4ff857ae9904', 2)`. `ptxas` STACK 0 / LOCAL 0 in all 137 functions. Full battery on device A
first, same build (lease `57535c6b`): **PASS** — accuracy 100/100, unsplit == cuBLAS 28/28, batch composition
24/24, **plan relation 1556/1556**, grid 40/40, graph 8/8, merge 16/16, relations 9–12 green (338 / 400 / 420 /
521). `test_contract_cpu.py` 27/27.

Record mode, `--flush both`, n = 40 per provider per mode, the 97 % fraction gate on every row, plus the 56
rows whose cuBLAS call exceeds `LONG_CALL_US` re-run cold under `--clock-gate matched` (their cold cells below,
marked ᵐ; all 56 clean on both devices, row clocks 1912–1965 MHz). **A**: `GPU-ef5a8300`, lease `57535c6b`,
22 C at entry, 52 C peak; **B**: `GPU-087b0f09`, lease `805f7548`, 24 C at entry, 54 C peak; both not
contaminated, `SwPowerCap` the only throttle reason. One row (`M=256 N=2560 K=4096`) was n < 20 on A and was
re-measured clean in its own lease (`7d4e719a`). Every row of the matrix is measured on both devices
(round 5 left `M=16384 N=248320` unmeasurable: now 1.046 on A / 1.074 on B at 1912 MHz under the matched gate).

| | device A | device B | both |
|---|---:|---:|---:|
| **the bar** (M ∈ {256, 512, 1024, 4096, 8192, 16384}): rows | 234 | 234 | 234 |
| at or below 1.00, cold | **52** | **52** | **49** |
| median / p90 / max, cold | 1.034 / 1.144 / 1.373 | 1.034 / 1.147 / 1.342 | — |
| all 273 rows incl. M = 2048: at or below 1.00 | 66 | 68 | 63 |
| all 273 rows: median / p90 / max | 1.031 / 1.136 / 1.373 | 1.032 / 1.133 / 1.342 | — |
| warm, the bar | 61 of 232, median 1.025 | | |
| per-row \|A − B\| (cold) | median 0.005, p90 0.020, max 0.062 | | |

Against round 5 (§4.22, 272 rows: 70 / 65 / 62, median 1.029 / 1.029; bar-only 52 / 51 / 48 of 229–231): **+1
row on both devices, the medians unchanged within the device spread.** On the one device both rounds used
(`GPU-ef5a8300`, round 5's B), the 223 bar rows whose plan did not change read **1.0018** (p10 0.993, p90
1.013) of round 5 — noise. The ten rows whose plan changed all improved (round 5 on `GPU-ef5a8300` → round 6
A / B): `M=256 N=4096 K=12288` 1.080 → **0.895 / 0.896**; `M=512 N=4096 K=4096` 1.001 → **0.991 / 0.996**;
`M=512 N=4096 K=12288` 0.976 → 0.968 / 0.963; `M=512 N=2560 K=4096` 1.147 → 1.047 / 1.048; `M=256 N=4096 K=4096`
1.228 → 1.098 / 1.123; `M=256 N=4096 K=3072` 1.237 → 1.136 / 1.156; `M=256 N=4096 K=1024` 1.231 → 1.194 / 1.177;
`M=512 N=4096 K=1024` 1.131 → 1.100 / 1.086; `M=512 N=4096 K=3072` 1.020 → 1.011 / 1.009; `M=256 N=2560 K=4096`
1.344 → 1.275 / 1.250.

**The bar (every row at or below cuBLAS) is not met.** Each cell: device-A cold (device-A warm) / device-B cold;
**bold** = above 1.00 cold on A; ᵐ = matched-gate cold reading.

| model.site@TP | N | K | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
|---|---:|---:|---|---|---|---|---|---|---|
| `qwen35b.attn.qkv@tp4` | 2304 | 2048 | **1.108** (1.087) / 1.109 | **1.318** (1.297) / 1.289 | **1.011** (1.005) / 0.999 | **1.064** (1.078) / 1.051 | **1.072** (1.088) / 1.067 | **1.076** (1.105) / 1.080 | **1.091** (1.081) / 1.093 |
| `qwen35b.gdn.in_proj@tp4` | 3088 | 2048 | **1.181** (1.130) / 1.179 | **1.017** (1.053) / 0.997 | **1.043** (1.043) / 1.029 | **1.047** (1.060) / 1.036 | **1.037** (1.025) / 1.033 | **1.042** (1.046) / 1.039 | **1.019** (0.987) / 1.022 |
| `qwen35b.shexp.fc1@tp4` | 256 | 2048 | **1.144** (1.104) / 1.105 | **1.105** (1.028) / 1.082 | **1.127** (1.167) / 1.105 | **1.116** (1.140) / 1.097 | **1.182** (1.241) / 1.183 | **1.080** (1.107) / 1.085 | **1.072** (1.055) / 1.064 |
| `qwen35b.attn.o+gdn.out@tp4` | 2048 | 1024 | **1.102** (1.266) / 1.078 | **1.176** (1.199) / 1.173 | **1.118** (1.096) / 1.114 | **1.070** (1.109) / 1.044 | **1.108** (1.132) / 1.094 | **1.099** (1.135) / 1.112 | **1.160** (1.178) / 1.165 |
| `qwen35b.lm_head@tp4` | 62080 | 2048 | 0.948 (0.935) / 0.949 | **1.014** (0.983) / 1.013 | 0.942 (0.931) / 0.953 | **1.019** (1.003) / 1.017ᵐ | **1.019** (1.005) / 1.020ᵐ | **1.031** (1.007) / 1.031ᵐ | **1.026** (1.005) / 1.029ᵐ |
| `qwen35b.attn.qkv@tp8` | 1152 | 2048 | **1.112** (1.174) / 1.111 | **1.060** (1.020) / 1.092 | **1.316** (1.347) / 1.304 | 0.988 (0.997) / 0.990 | **1.058** (1.021) / 1.058 | **1.022** (1.032) / 1.029 | 0.945 (0.993) / 0.947 |
| `qwen35b.gdn.in_proj@tp8` | 1544 | 2048 | **1.086** (1.086) / 1.071 | **1.290** (1.310) / 1.268 | **1.050** (1.011) / 1.043 | **1.064** (1.074) / 1.054 | **1.082** (1.097) / 1.076 | **1.106** (1.121) / 1.106 | **1.123** (1.127) / 1.125 |
| `qwen35b.shexp.fc1@tp8` | 128 | 2048 | 0.772 (0.896) / 0.723 | **1.148** (1.141) / 1.110 | **1.135** (1.072) / 1.119 | **1.124** (1.061) / 1.100 | **1.103** (1.147) / 1.126 | **1.214** (1.297) / 1.213 | **1.059** (1.076) / 1.048 |
| `qwen35b.attn.o+gdn.out@tp8` | 2048 | 512 | **1.136** (1.312) / 1.113 | **1.192** (1.133) / 1.177 | **1.126** (1.217) / 1.135 | **1.101** (1.094) / 1.060 | **1.036** (1.030) / 1.018 | **1.076** (1.064) / 1.071 | **1.049** (1.036) / 1.050 |
| `qwen35b.lm_head@tp8` | 31040 | 2048 | 0.985 (0.966) / 0.976 | 0.911 (0.901) / 0.915 | **1.018** (1.023) / 1.022 | 0.926 (0.921) / 0.931 | **1.024** (1.010) / 1.024ᵐ | **1.020** (1.005) / 1.017ᵐ | **1.028** (1.005) / 1.027ᵐ |
| `qwen9b.attn.qkv@tp1` | 10240 | 4096 | **1.067** (1.059) / 1.079 | **1.055** (1.073) / 1.062 | 0.947 (0.953) / 0.942 | 0.930 (0.928) / 0.931 | **1.006** (1.007) / 1.003 | **1.019** (1.012) / 1.016ᵐ | **1.025** (1.019) / 1.031ᵐ |
| `qwen9b.gdn.in_proj@tp1` | 12352 | 4096 | 0.963 (0.970) / 0.970 | 0.903 (0.911) / 0.904 | 0.971 (0.962) / 0.978 | 0.969 (0.963) / 0.971 | **1.006** (1.001) / 1.002ᵐ | **1.019** (1.007) / 1.016ᵐ | **1.026** (1.024) / 1.026ᵐ |
| `qwen9b.mlp.fc1@tp1` | 24576 | 4096 | 0.958 (0.957) / 0.959 | 0.979 (0.940) / 0.990 | 0.938 (0.939) / 0.945 | **1.000** (1.001) / 1.000ᵐ | **1.015** (0.998) / 1.010ᵐ | **1.031** (1.029) / 1.033ᵐ | **1.013** (1.000) / 1.008ᵐ |
| `qwen9b.attn.o+gdn.out@tp1` | 4096 | 4096 | **1.098** (1.328) / 1.123 | 0.991 (0.991) / 0.996 | 0.976 (0.988) / 0.978 | 0.968 (0.962) / 0.967 | 0.971 (0.961) / 0.975 | **1.020** (1.003) / 1.021 | **1.021** (1.017) / 1.018ᵐ |
| `qwen9b.mlp.fc2@tp1` | 4096 | 12288 | 0.895 (1.012) / 0.896 | 0.968 (0.982) / 0.963 | 0.965 (0.962) / 0.980 | 0.972 (0.994) / 0.974 | 0.972 (0.986) / 0.970ᵐ | 0.953 (0.985) / 0.954ᵐ | **1.061** (1.071) / 1.067ᵐ |
| `qwen9b.lm_head@tp1` | 248320 | 4096 | 0.912 (0.923) / 0.907ᵐ | **1.023** (0.998) / 1.023ᵐ | **1.045** (1.032) / 1.052ᵐ | **1.055** (1.018) / 1.057ᵐ | **1.021** (1.010) / 1.035ᵐ | **1.027** (1.055) / 1.050ᵐ | **1.046** / 1.074ᵐ |
| `qwen9b.attn.qkv@tp4` | 2560 | 4096 | **1.275** (1.402) / 1.250 | **1.047** (1.156) / 1.048 | **1.065** (1.046) / 1.054 | **1.054** (1.038) / 1.050 | **1.095** (1.050) / 1.091 | 0.968 (0.971) / 0.973 | **1.020** (1.026) / 1.019 |
| `qwen9b.gdn.in_proj@tp4` | 3088 | 4096 | **1.204** (1.199) / 1.201 | 0.996 (0.982) / 1.008 | **1.026** (1.037) / 1.019 | **1.030** (1.022) / 1.026 | **1.015** (1.015) / 1.018 | 0.960 (0.941) / 0.959 | 0.942 (0.939) / 0.946ᵐ |
| `qwen9b.mlp.fc1@tp4` | 6144 | 4096 | **1.129** (1.092) / 1.156 | 0.937 (0.944) / 0.939 | 0.898 (0.903) / 0.895 | 0.969 (0.962) / 0.974 | 0.957 (0.948) / 0.957 | **1.013** (1.004) / 1.012ᵐ | **1.023** (1.014) / 1.020ᵐ |
| `qwen9b.attn.o+gdn.out@tp4` | 4096 | 1024 | **1.194** (1.142) / 1.177 | **1.100** (1.159) / 1.086 | **1.039** (1.056) / 1.032 | **1.035** (1.036) / 1.030 | **1.046** (0.988) / 1.044 | **1.055** (1.046) / 1.048 | **1.042** (1.015) / 1.038 |
| `qwen9b.mlp.fc2@tp4` | 4096 | 3072 | **1.136** (1.324) / 1.156 | **1.011** (1.003) / 1.009 | 0.986 (1.003) / 0.985 | 0.979 (0.974) / 0.975 | 0.971 (0.965) / 0.974 | **1.021** (1.006) / 1.022 | **1.019** (1.018) / 1.018ᵐ |
| `qwen9b.lm_head@tp4` | 62080 | 4096 | 0.953 (0.940) / 0.960 | 0.984 (0.943) / 0.986 | 0.932 (0.936) / 0.943ᵐ | **1.021** (1.006) / 1.019ᵐ | **1.020** (1.001) / 1.023ᵐ | **1.029** (1.008) / 1.040ᵐ | **1.035** (1.019) / 1.044ᵐ |
| `glm.mla.q_down@tp1/2` | 768 | 2048 | **1.118** (1.060) / 1.105 | **1.071** (1.067) / 1.049 | **1.274** (1.369) / 1.274 | **1.094** (1.060) / 1.079 | **1.054** (1.050) / 1.031 | **1.031** (1.043) / 1.037 | **1.032** (1.076) / 1.041 |
| `glm.mla.kv_down@tp1/2` | 576 | 2048 | **1.106** (1.164) / 1.121 | **1.116** (1.087) / 1.097 | **1.057** (1.048) / 1.041 | **1.203** (1.276) / 1.198 | **1.037** (1.035) / 1.033 | **1.080** (1.082) / 1.087 | **1.039** (1.051) / 1.049 |
| `glm.mla.q_up@tp1` | 5120 | 768 | **1.155** (1.247) / 1.147 | **1.078** (1.155) / 1.062 | **1.091** (1.100) / 1.085 | **1.127** (1.118) / 1.132 | **1.114** (1.053) / 1.099 | **1.108** (1.080) / 1.107 | **1.090** (1.071) / 1.091 |
| `glm.mlp.fc1@tp1` | 20480 | 2048 | **1.085** (1.093) / 1.080 | **1.005** (1.012) / 0.998 | 0.952 (0.948) / 0.954 | **1.028** (1.008) / 1.028 | **1.013** (1.016) / 1.013 | **1.019** (1.006) / 1.022ᵐ | **1.033** (1.023) / 1.033ᵐ |
| `glm.shexp.fc1@tp1` | 3072 | 2048 | **1.276** (1.394) / 1.274 | **1.102** (1.101) / 1.078 | 0.988 (1.004) / 0.976 | 0.945 (0.963) / 0.942 | 0.983 (0.965) / 0.984 | 0.985 (0.960) / 0.989 | **1.034** (1.017) / 1.036 |
| `glm.attn.o@tp1` | 2048 | 5120 | **1.113** (0.980) / 1.110 | **1.136** (1.195) / 1.135 | **1.021** (1.046) / 1.025 | 0.978 (0.988) / 0.980 | 0.980 (0.983) / 0.979 | 0.997 (1.013) / 0.996 | **1.044** (1.049) / 1.041 |
| `glm.mlp.fc2@tp1` | 2048 | 10240 | **1.068** (0.919) / 1.077 | **1.090** (1.189) / 1.085 | 0.986 (1.016) / 0.986 | 0.964 (0.962) / 0.964 | 0.976 (0.984) / 0.975 | 0.988 (0.993) / 0.991ᵐ | **1.030** (1.025) / 1.030ᵐ |
| `glm.lm_head@tp1` | 154880 | 2048 | **1.038** (1.027) / 1.028 | **1.035** (1.013) / 1.039 | **1.022** (0.999) / 1.022ᵐ | **1.035** (1.018) / 1.034ᵐ | **1.017** (0.994) / 1.017ᵐ | **1.020** (1.004) / 1.028ᵐ | **1.022** (1.014) / 1.035ᵐ |
| `glm.mla.q_up@tp2` | 2560 | 768 | **1.174** / 1.161 | **1.178** (1.275) / 1.159 | **1.090** (1.094) / 1.060 | **1.093** (1.086) / 1.094 | **1.209** (1.145) / 1.204 | **1.094** (1.065) / 1.093 | **1.081** (1.079) / 1.083 |
| `glm.mlp.fc1@tp2` | 10240 | 2048 | **1.094** (1.100) / 1.081 | **1.078** (1.065) / 1.087 | **1.001** (0.980) / 1.005 | 0.940 (0.936) / 0.943 | **1.021** (1.011) / 1.020 | **1.015** (1.020) / 1.022 | **1.021** (1.005) / 1.023ᵐ |
| `glm.shexp.fc1@tp2` | 1536 | 2048 | **1.074** (1.058) / 1.063 | **1.294** (1.428) / 1.279 | **1.090** (1.080) / 1.072 | **1.005** (1.012) / 0.993 | **1.025** (1.029) / 1.018 | **1.039** (1.040) / 1.037 | **1.012** (0.994) / 1.016 |
| `glm.attn.o@tp2` | 2048 | 2560 | **1.129** (1.066) / 1.120 | **1.167** (1.221) / 1.157 | **1.068** (1.106) / 1.051 | **1.010** (1.021) / 1.002 | **1.007** (1.026) / 1.004 | **1.017** (1.033) / 1.027 | **1.077** (1.052) / 1.081 |
| `glm.mlp.fc2@tp2` | 2048 | 1536 | **1.139** (1.204) / 1.133 | **1.189** (1.188) / 1.171 | **1.092** (1.144) / 1.089 | **1.045** (1.060) / 1.027 | **1.078** (1.095) / 1.068 | **1.054** (1.077) / 1.064 | **1.120** (1.136) / 1.123 |
| `glm.lm_head@tp2` | 77440 | 2048 | **1.033** (1.054) / 1.027 | **1.053** (0.960) / 1.050 | **1.029** (1.024) / 1.029 | **1.024** (1.004) / 1.019ᵐ | **1.021** (1.005) / 1.016ᵐ | **1.021** (1.004) / 1.023ᵐ | **1.024** (1.008) / 1.032ᵐ |
| `mimo.attn.qkv@tp4` | 1536 | 4096 | **1.114** (1.002) / 1.112 | **1.373** (1.361) / 1.342 | **1.041** (1.122) / 1.036 | 0.947 (0.964) / 0.953 | **1.003** (0.986) / 1.006 | **1.005** (0.996) / 1.006 | 0.987 (0.992) / 0.992 |
| `mimo.mlp.fc1@tp4` | 5504 | 4096 | **1.068** (1.099) / 1.130 | 0.928 (1.030) / 0.944 | 0.877 (0.998) / 0.888 | 0.846 (0.859) / 0.853 | 0.963 (0.947) / 0.964 | 0.973 (0.965) / 0.973ᵐ | 0.909 (0.917) / 0.916ᵐ |
| `mimo.lm_head@tp4` | 37920 | 4096 | 0.945 (0.934) / 0.953 | 0.996 (0.954) / 1.001 | 0.997 (0.964) / 1.005 | **1.023** (1.017) / 1.018ᵐ | **1.024** (1.013) / 1.027ᵐ | **1.030** (1.013) / 1.038ᵐ | **1.036** (1.017) / 1.041ᵐ |
**185 bar rows above 1.00 on at least one device**, every one in `S6/s6/above.md` with its plan and class
(the step-0.3 taxonomy, recomputed on the final plans and this matrix's cuBLAS kernels). By class, worse
device:

| class | rows | median | max | cause, what was tried this round, what is left |
|---|---:|---:|---:|---|
| (a1) cuBLAS fills ≥ 1.15× more SMs | 15 | 1.121 | 1.178 | 12 are the sub-64-token rows on `narrow_s2` (cuBLAS 8/16/32/48-token tiles, transposed frame for 8/16): gap 23; 3 are K = 768 rows on `q96_s1`/`q192_s1` where the K bound keeps the round-6 families out (gaps 14′, 26). The in-frame pairs at cuBLAS's own count (`q112`/`q144`/`q80`/`p112`, §4.25) moved the 6 other round-5 (a1) rows to cuBLAS's fill, all faster than round 5 |
| (a2) our util < 90 % at cuBLAS's own fill | 37 | 1.102 | 1.373 | per-CTA fixed cost + operand feed at the same tile (P5: +1.78 µs non-tensor cycles; `narrow_s2` = cuBLAS's 64x64 pair at M=256 N=2048 is 1.07–1.14): q-stage depth helped only at K ≥ 2048 and is not K-selectable (gap 25); multicast lost 9–56 % (§4.28); gap 24 |
| (b1) S = 2, kEpiStages 1 | 16 | 1.042 | 1.125 | M-EPI1 (§4.24): EPIRA halves the exposed read but slows the next mainloop 6 %, net 0.9986 (§4.26); the structural fix is two accumulator stages at S = 2 — gap 22 |
| (b2) S = 1, ≥ 90 % util, ≤ 1.03 | 43 | 1.021 | 1.029 | tensor-bound at the floor (P0 99.2 % tensor-active, §4.24); `vwide_s1`'s long rows 2–4 % behind under the matched gate on both devices (§4.23) — unattributed |
| (b3) the rest | 36 | 1.043 | 1.156 | `p144`/`p176`/`p208` one-wave and K ≥ 2048 rows: the P1/P2 profile (fixed cost, feed at the 256×144 tile's +19 % operand bytes against nvjet's 128x192 `v` tile); STOREST 1 + 8 stages helped multi-wave short-K and hurt one-wave rows (§4.26) |
| (c) K ≤ 1536 | 33 | 1.100 | 1.209 | the K = 768 / 1024 per-wave cost (gap 14′) and the kEpiStages-1 rows at K = 1024 / 1536 (`M=16384 N=2048 K=1024` `vwide_s2` 1.158 — M-EPI1, gap 22) |
| (d) sub-10 µs | 5 | 1.109 | 1.318 | fixed cost at cuBLAS's CTA count (`M=512 N=2304` / `M=1024 N=1152` `p64_s2` 1.29–1.32 vs nvjet `64x128` pair, the same 144 CTAs): gap 24 |
| (e) unmeasurable | 0 | — | — | gap 19 closed |

**The 25-row foundation and census table** (same leases, `--shapes all`, ours / cuBLAS / Triton):

| M | N | K | plan | ours µs (cold, A) | cuBLAS µs | **cold A** | warm A | cold B | vs Triton (cold A) | round-5 cold A (§4.22) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1152 | 2048 | `narrow_al8_s2` | 6.94 | 12.42 | 0.559 | 0.477 | 0.533 | 0.321 | 0.529 |
| 32 | 1152 | 2048 | `narrow_s2` | 7.09 | 8.83 | 0.803 | 0.686 | 0.784 | 0.339 | 0.785 |
| 512 | 1152 | 2048 | `narrow_s2` | 7.23 | 6.80 | **1.064** | 1.056 | 1.082 | 0.358 | 1.076 |
| 4096 | 1152 | 2048 | `wide_s2` | 17.76 | 16.83 | **1.055** | 1.032 | 1.052 | 0.498 | 1.052 |
| 1 | 4096 | 4096 | `narrow_al8_s1` | 11.71 | 10.83 | **1.081** | 1.096 | 1.068 | 0.225 | 1.030 |
| 32 | 4096 | 4096 | `narrow_s1` | 12.42 | 11.36 | **1.093** | 0.852 | 1.100 | 0.266 | 1.107 |
| 512 | 4096 | 4096 | `p112_s1` | 17.90 | 18.26 | 0.981 | 0.999 | 1.001 | 0.457 | 1.016 |
| 4096 | 4096 | 4096 | `p240_s1` | 83.26 | 85.38 | 0.975 | 0.967 | 0.979 | 0.412 | 0.978 |
| 1 | 14336 | 5120 | `solo_al11_s1` | 33.89 | 37.86 | 0.895 | 0.874 | 0.906 | 0.308 | 0.906 |
| 32 | 14336 | 5120 | `solo_s1` | 36.58 | 32.69 | **1.119** | 1.127 | 1.127 | 0.370 | 1.120 |
| 512 | 14336 | 5120 | `p208_s1` | 55.87 | 63.26 | 0.883 | 0.850 | 0.893 | 0.318 | 0.890 |
| 4096 | 14336 | 5120 | `p240_s1` | 341.73 | 366.61 | 0.932 | 0.933 | 0.937 | 0.344 | 0.929 |
| 1 | 9216 | 2048 | `narrow_al8_s1` | 12.29 | 11.10 | **1.107** | 1.158 | 1.092 | 0.269 | 1.089 |
| 32 | 9216 | 2048 | `narrow_s1` | 12.50 | 10.69 | **1.169** | 1.343 | 1.166 | 0.308 | 1.160 |
| 512 | 9216 | 2048 | `vwide_s1` | 17.44 | 16.80 | **1.038** | 1.059 | 1.039 | 0.439 | 1.043 |
| 4096 | 9216 | 2048 | `vwide_s1` | 88.93 | 86.85 | **1.024** | 1.019 | 1.021 | 0.382 | 1.017 |
| 1 | 12352 | 2048 | `solo_al11_s1` | 14.77 | 18.45 | 0.801 | 0.701 | 0.792 | 0.275 | 0.787 |
| 32 | 12352 | 2048 | `solo_s1` | 15.42 | 13.78 | **1.120** | 1.128 | 1.112 | 0.338 | 1.115 |
| 4096 | 12352 | 2048 | `p208_s1` | 119.78 | 116.82 | **1.025** | 1.008 | 1.027 | 0.366 | 1.023 |
| 1 | 24576 | 4096 | `solo_al11_s1` | 44.29 | 47.60 | 0.930 | 0.908 | 0.936 | 0.291 | 0.932 |
| 32 | 24576 | 4096 | `solo_s1` | 50.27 | 44.51 | **1.129** | 1.132 | 1.115 | 0.379 | 1.119 |
| 4096 | 24576 | 4096 | `vwide_s1` | 463.78 | 457.87 | **1.013** | 0.998 | 1.013 | 0.344 | 1.013 |
| 1 | 5120 | 14336 | `narrow_al8_s1` | 38.72 | 37.68 | **1.028** | 1.057 | 1.016 | 0.232 | 1.016 |
| 32 | 5120 | 14336 | `narrow_s1` | 52.70 | 37.81 | **1.394** | 1.390 | 1.397 | 0.336 | 1.402 |
| 4096 | 5120 | 14336 | `p224_s1` | 353.95 | 352.82 | **1.003** | 1.009 | 1.004 | 0.343 | 0.998 |
The decode rows against §4.22's cold A: within ±2 % except `M=1 N=1152` (0.559 against 0.529, +5.7 %), `M=1
N=4096` (1.081 against 1.030, +5.0 %) and `M=32 N=1152` (0.803 against 0.785, +2.3 %). **The cause is the
device, not the code**: §4.22's A was `GPU-e56ad157`, this A is `GPU-ef5a8300` (round 5's B: 0.549 / 1.048 /
0.788 there, +1.8 / +3.1 / +1.9 %), and the same-process A/B of the round-5 build against this build on the
four decode foundation rows (lease `34f9fa66`, `GPU-ef5a8300`, 22 C) reads **1.0045, 0.9931, 1.0024, 1.0022**
(`M=1/32 × N=1152 K=2048`, `M=1/32 × N=14336 K=5120`), control set median 1.0000 (0.9857–1.0095), same-callable
control 0.9959–1.0091. The decode code paths did not move.


### 4.30 Round 7: gap 24 isolated against the TileFoundry foundation, gaps 22 / 23 built and measured, gap 25 shipped, and the RL matrix under the matched gate

Final build: **135 configurations, profile `8e72e2f3a04261e5`**, table digest unchanged
**`98452305060f4ff857ae9904`**, `ptxas` STACK 0 / LOCAL 0 in all 139 functions. Added: `q96d_s1` (15 stages)
and `q192d_s1` (9), the deep-pipeline twins of item 4. The in-cluster merge (item 2) and the transposed frame
(item 3) are bit-identical and gated but slower, and are **not** in the package (their patches stay in
`S7/s2/patch_cmerge.py` and `S7/s3/patch_trans.py` on top of `S6/s2/patch_m64.py`). Every variant was built
outside its lease; each was A/B'd in one process, record mode, cold, `--clock-gate matched`, n = 40,
`--control`, after the battery and the sanitizer. `S7` =
`/tmp/claude-2691913/-home-akj2/294923c2-c700-42ab-a23f-fc2255c34d54/scratchpad/mmr7`.

**Item 1 — gap 24 isolated: the foundation kernel is slow too** (lease `aafc4f12`, `GPU-ef5a8300`, 23 C;
`S7/s1/gap24.json`, `gap24_trace.json`, `trace_cmp.md`). The foundation cannot express `q112` (its 2x2-atom
epilogue requires BN == 64), so the rows are the three (a2) rows where our tile IS nvjet's tile and CTA count:
`M=256 N=2048 K=5120 / 10240` and `M=4096 N=128 K=2048`, nvjet `64x64_64x16_2x2_2cta` (128 CTAs) against our
`narrow` 128×64 pair (128 CTAs). `tcgen05_gemm.cu` was built with the package's own `Narrow` knobs (BM 64, BN 64,
KATOMS 4, STAGES 4, NUM_SMS 128, GROUP 2, EPI 4, TLOAD 32, PRO 6, FREE 1, FILL 2, MAIN 3, SDIV 1, THREADS 224,
LAUNCH 1; 0 spills) and driven through its prepare/launch ABI in the same rotation. **Bits: foundation ==
our `narrow_s1` (split forced to 1, the unsplit chain) == cuBLAS on all three rows.** Ratio to cuBLAS (control
0.998–1.000):

| row | ours, published `narrow_s2` (S = 2) | ours `narrow_s1` (S = 1) | **foundation** | cuBLAS µs |
|---|---:|---:|---:|---:|
| 256×2048×5120 | 1.117 | 1.105 | **1.086** | 11.49 |
| 256×2048×10240 | 1.072 | 1.068 | **1.054** | 20.35 |
| 4096×128×2048 | 1.118 | 1.112 | **1.082** | 7.60 |

The foundation is 5.4–8.6 % behind cuBLAS at identical bits and tile, so **most of gap 24 lies in the form both
kernels share** (or in what nvjet does that neither does: a 2×2 cluster at this tile), not in this package's
per-CTA path. The timer probe on both kernels (same `%globaltimer` units; pair leaders; median of 5 cold calls)
names what ours adds over the foundation, 0.25–0.6 µs of CUPTI time:

| milestone (µs after the CTA's entry) | 256x2048x5120 ours / found | 256x2048x10240 ours / found | 4096x128x2048 ours / found |
|---|---|---|---|
| entry | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| barrier init | 0.096 / 0.032 | 0.096 / 0.032 | 0.096 / 0.032 |
| start barrier | 0.192 / 0.16 | 0.192 / 0.16 | 0.192 / 0.16 |
| alloc returned | 0.288 / None | 0.288 / None | 0.288 / None |
| alloc visible | 0.352 / 0.192 | 0.352 / 0.192 | 0.352 / 0.192 |
| first TMA issued | 0.656 / 0.512 | 0.64 / 0.512 | 0.64 / 0.512 |
| stage 0 resident | 2.208 / 2.144 | 1.92 / 1.856 | 2.208 / 1.984 |
| first UMMA | 2.336 / 2.24 | 2.048 / 1.984 | 2.336 / 2.096 |
| last UMMA | 9.344 / 9.248 | 18.624 / 18.112 | 5.248 / 5.024 |
| epilogue sees acc | 9.536 / 9.44 | 18.816 / 18.304 | 5.44 / 5.216 |
| all stores issued | 9.76 / 9.664 | 19.04 / 18.544 | 5.632 / 5.456 |
| store drain | 9.888 / 9.792 | 19.184 / 18.656 | 5.792 / 5.568 |
| dealloc | 9.952 / 9.808 | 19.264 / 18.688 | 5.856 / 5.6 |
| CUPTI median (µs) | 12.70 / 12.35 | 22.08 / 21.50 | 8.58 / 8.22 |
* prologue: +0.13–0.14 µs to the first TMA (barrier init 0.096 vs 0.032; allocation visible 0.352 vs 0.192 —
  ours allocates under the start barrier, the foundation above it);
* epilogue: last UMMA → dealloc +0.03–0.06 µs;
* the n = 40 totals (`narrow_s1` − foundation) are only **0.21 / 0.30 / 0.22 µs**; the single-rep +0.45 µs
  mainloop difference on K = 10240 and the "launch side" remainder are not supported by the review's reading
  of the same data (below).

**Caveat from the review**: the foundation shares with ours the one thing nvjet does differently here — a 1×2
pair at 4 stages against nvjet's **2×2 A-multicast cluster at 16 stages** — so "the foundation is also slow"
shows the gap is not in this package's deltas, but cannot separate "the shared form" from "the cluster". Both
mainloops run at ~64 % of the tensor ceiling (feed/latency-bound).

**Item 2 — gap 22, the in-cluster merge: built, bit-identical, 1.4–4.8× slower** (`S7/s2/`). A 2-CTA cluster of
`cta_group::1` 128×BN CTAs; CTA r runs segment r of the same output tile (one accumulator per CTA, so two
accumulator stages at S = 2); CTA 0 evaluates `merge_tree<2>({seg0, seg1})` — the declared tree, segment 0
first — and rounds once. Members `cm128_s2` (5 stages), `cm176_s2` (4), `cm256_s2` (3). Full battery PASS, plan
relation **1604/1604** (lease `8512c006`); memcheck / synccheck / racecheck 0 errors / 0 hazards on all three at
M ∈ {4096–8192, 1, 1000} (lease `03532592`). On the 35 RL rows of the kEpiStages-1 plans: v1 (CTA 0 pulls with
`ld.shared::cluster`, one 16 KB buffer) best-cm / published median **2.78** (1.28–4.80); v2 (CTA 1 pushes with
`st.shared::cluster` into two buffers, batched reads; leases `b496901f` sanitizer, `05c0b3c7` battery PASS
1604/1604 + timing) median **2.29** (1.43–3.46); v2 with the exchange removed (measurement only, wrong bits;
lease `36623acb`) still 1.29–1.73× cuBLAS against the published 0.99–1.17. Both the single-CTA, one-segment tile
(twice the B bytes per output, 2–5 stages in 227 KB beside the exchange buffer) and the per-chunk DSMEM hand-off
cost more than the second accumulator stage saves.

**Item 3 — gap 23, the transposed frame: built, bit-identical, 4–41 % slower** (`S7/s3/`). The kernel's A
operand is W (64 weight rows a CTA on the `cta_group::1` M = 64 atom), its B operand the activations (8 / 16 /
32 / 48 tokens a CTA), the tile written transposed into row-major C (one SWIZZLE_128B box per tile). Every
output element runs the same K chain, segments and tree. Battery PASS, plan relation **1620/1620**
(lease `a5ef15e2`); memcheck / synccheck 0 errors, racecheck 0 hazards on the `t*` kernels (the 2 hazards
reported belong to the `narrow_s2` reference plan's allocation, as §4.16) (lease `3daf3835`). On the 12
sub-64-token (a1) rows: 64-deep K blocks (`t8/16/32/48_s2`, 15–16 stages) best / `narrow_s2` median **1.243**
(1.220–1.725); 256-deep K blocks (`t16k4/t32k4/t48k4_s2`; lease `403eea3f`, sanitizer and `--quick` battery
clean) median **1.072** (1.040–1.410). More token tiles make it worse (`t16` at N ≥ 768: 2.0–2.5× cuBLAS): every
token tile re-reads its 64 weight rows, which cuBLAS shares across a 1×4 / 2×4 cluster by multicast (its
`64x8_..._1x4` / `64x32_..._2x4` names). Not shipped.

**Item 4 — gap 25, the K-aware stage count: shipped.** `q96d_s1` (15 stages) / `q192d_s1` (9) replace
`q96_s1` / `q192_s1` in `plan_for` only at `K >= DEEP_STAGE_MIN_K = 2048` (lease `ba6d8d2d`, `GPU-087b0f09`;
sanitizer ×4 clean, battery PASS): on the eight RL rows with K ≥ 2048, deep / 8-stage median **0.969**
(0.919–0.983, none worse); at K = 768 0.980 / 1.023 / 1.005 (excluded by the bound); control same-callable
0.9964–1.0047. Two rows cross 1.00 (`M=512 N=3088 K=2048` 0.998, `K=4096` 0.972).

**Item 5 — final.** Full battery on device A first (lease `2d780fbb`): **PASS**, accuracy 100/100, 28/28,
24/24, plan relation **1588/1588**, 40/40, 8/8, 16/16, relations 9–12 (338 / 400 / 420 / 521).
`test_contract_cpu.py` 27/27. RL matrix, `--flush both --clock-gate matched` on every row (the compute witness
before every call; strict alternation and the compute-witness gate on the long rows), A = `GPU-ef5a8300`
(lease `2d780fbb`, 22 C entry, 50 C peak), B = `GPU-087b0f09` (lease `720b557f`, 23 C, 49 C peak), both clean,
`SwPowerCap` only; every one of the 273 rows clean on both devices (`S7/s5/rl_{A,B}.json`, `final.json`):

| | device A | device B | both |
|---|---:|---:|---:|
| the bar (234 rows, M ≠ 2048), at or below 1.00 cold | **50** | **49** | **49** |
| median / p90 / max | 1.034 / 1.162 / 1.370 | 1.039 / 1.160 / 1.355 | — |
| all 273 rows at or below | 63 | | |
| warm, the bar | 60 / 233, median 1.033 | | |
| per-row \|A − B\| | median 0.005, p90 0.017, max 0.052 | | |

**The harness moved, not the code**: under the matched gate the 226 bar rows whose plan did not change read
**1.0028** of round 6's reading on the same device (p10 0.9986, p90 1.016; rows whose cuBLAS call is under
30 µs 1.0081, longer rows 1.0013) — the fp16 compute witness before every call costs the short rows ~0.8 %.
The same build under round 6's fraction gate (cold only; leases `d6f2e3ab` / `37006509`): **53 / 56 / 53** at or
below on 228 / 230 / 228 clean bar rows (A / B / both), median 1.027 / 1.029, against round 6's 52 / 52 / 49 of
234. The eight rows whose plan changed all improved (round 6 → round 7, A / B): `M=256 N=3088 K=4096` 1.204 /
1.201 → **1.117 / 1.118**; `M=512 N=3088 K=4096` 0.996 / 1.008 → **0.962 / 0.985**; `M=512 N=3088 K=2048` 1.017 /
0.997 → **1.000 / 0.994**; `M=256 N=6144 K=4096` 1.129 → 1.073; `M=256 N=5504 K=4096` 1.068 → 1.020; `M=512 N=3072
K=2048` 1.102 → 1.066; `M=256 N=3088 K=2048` 1.181 → 1.151; `M=256 N=3072 K=2048` 1.276 → 1.258. Decode
foundation rows within −1.6 / +0.7 % of round 6 on the same device (`S7/s5/all_{A,B}.json`).

Each cell: device-A cold (device-A warm) / device-B cold, matched gate; **bold** = above 1.00 on A.

| model.site@TP | N | K | M=256 | M=512 | M=1024 | M=2048 | M=4096 | M=8192 | M=16384 |
|---|---:|---:|---|---|---|---|---|---|---|
| `qwen35b.attn.qkv@tp4` | 2304 | 2048 | **1.124** (1.078) / 1.144 | **1.339** (1.330) / 1.336 | **1.025** (1.010) / 1.032 | **1.067** (1.080) / 1.068 | **1.067** (1.086) / 1.074 | **1.078** (1.098) / 1.084 | **1.092** (1.076) / 1.097 |
| `qwen35b.gdn.in_proj@tp4` | 3088 | 2048 | **1.151** (1.186) / 1.161 | 1.000 (1.040) / 0.994 | **1.052** (1.065) / 1.055 | **1.057** (1.044) / 1.051 | **1.040** (1.021) / 1.038 | **1.046** (1.044) / 1.041 | **1.019** (0.976) / 1.023 |
| `qwen35b.shexp.fc1@tp4` | 256 | 2048 | **1.162** (1.111) / 1.110 | **1.113** (1.101) / 1.076 | **1.126** (1.105) / 1.110 | **1.128** (1.157) / 1.118 | **1.213** (1.239) / 1.195 | **1.103** (1.110) / 1.099 | **1.064** (1.043) / 1.069 |
| `qwen35b.attn.o+gdn.out@tp4` | 2048 | 1024 | **1.127** (1.213) / 1.120 | **1.202** (1.226) / 1.197 | **1.130** (1.165) / 1.139 | **1.075** (1.113) / 1.084 | **1.110** (1.124) / 1.112 | **1.103** (1.137) / 1.118 | **1.161** (1.179) / 1.169 |
| `qwen35b.lm_head@tp4` | 62080 | 2048 | 0.948 (0.934) / 0.954 | **1.016** (0.981) / 1.019 | 0.942 (0.928) / 0.947 | **1.022** (1.019) / 1.017 | **1.020** (1.017) / 1.020 | **1.030** (1.029) / 1.033 | **1.025** (1.023) / 1.032 |
| `qwen35b.attn.qkv@tp8` | 1152 | 2048 | **1.102** (1.127) / 1.109 | **1.077** (1.108) / 1.103 | **1.320** (1.322) / 1.315 | **1.015** (1.028) / 1.010 | **1.060** (1.063) / 1.073 | **1.029** (1.047) / 1.034 | 0.948 (0.981) / 0.945 |
| `qwen35b.gdn.in_proj@tp8` | 1544 | 2048 | **1.096** (1.085) / 1.084 | **1.311** (1.255) / 1.304 | **1.091** (1.051) / 1.089 | **1.071** (1.059) / 1.068 | **1.084** (1.087) / 1.088 | **1.112** (1.121) / 1.119 | **1.127** (1.128) / 1.127 |
| `qwen35b.shexp.fc1@tp8` | 128 | 2048 | 0.764 (0.881) / 0.714 | **1.151** (1.104) / 1.102 | **1.123** (1.082) / 1.110 | **1.118** (1.104) / 1.113 | **1.106** (1.109) / 1.128 | **1.231** (1.311) / 1.209 | **1.066** (1.107) / 1.065 |
| `qwen35b.attn.o+gdn.out@tp8` | 2048 | 512 | **1.173** (1.250) / 1.174 | **1.209** (1.217) / 1.195 | **1.155** (1.162) / 1.122 | **1.086** (1.127) / 1.077 | **1.041** (1.055) / 1.042 | **1.085** (1.060) / 1.100 | **1.054** (1.049) / 1.052 |
| `qwen35b.lm_head@tp8` | 31040 | 2048 | 0.984 (0.972) / 0.976 | 0.910 (0.905) / 0.914 | **1.025** (1.021) / 1.024 | 0.930 (0.925) / 0.933 | **1.026** (1.026) / 1.025 | **1.020** (1.020) / 1.018 | **1.028** (1.025) / 1.028 |
| `qwen9b.attn.qkv@tp1` | 10240 | 4096 | **1.071** (1.061) / 1.089 | **1.061** (1.092) / 1.072 | 0.951 (0.954) / 0.945 | 0.932 (0.925) / 0.936 | **1.014** (1.013) / 1.007 | **1.022** (1.021) / 1.017 | **1.025** (1.024) / 1.035 |
| `qwen9b.gdn.in_proj@tp1` | 12352 | 4096 | 0.983 (0.983) / 0.981 | 0.909 (0.905) / 0.913 | 0.972 (0.964) / 0.981 | 0.971 (0.961) / 0.976 | **1.008** (1.004) / 1.003 | **1.022** (1.020) / 1.016 | **1.026** (1.024) / 1.027 |
| `qwen9b.mlp.fc1@tp1` | 24576 | 4096 | 0.966 (0.961) / 0.964 | 0.984 (0.941) / 0.991 | 0.941 (0.934) / 0.948 | **1.004** (1.004) / 1.001 | **1.018** (1.018) / 1.012 | **1.031** (1.030) / 1.034 | **1.011** (1.012) / 1.008 |
| `qwen9b.attn.o+gdn.out@tp1` | 4096 | 4096 | **1.127** (1.353) / 1.161 | 1.000 (0.988) / 1.010 | 0.977 (0.971) / 0.990 | 0.974 (0.957) / 0.978 | 0.972 (0.962) / 0.978 | **1.023** (0.996) / 1.022 | **1.022** (1.022) / 1.018 |
| `qwen9b.mlp.fc2@tp1` | 4096 | 12288 | 0.897 (0.961) / 0.903 | 0.969 (0.979) / 0.972 | 0.971 (0.961) / 0.982 | 0.972 (0.991) / 0.979 | 0.971 (0.967) / 0.970 | 0.950 (0.947) / 0.952 | **1.061** (1.062) / 1.066 |
| `qwen9b.lm_head@tp1` | 248320 | 4096 | 0.911 (0.909) / 0.907 | **1.024** (1.024) / 1.023 | **1.044** (1.046) / 1.051 | **1.061** (1.058) / 1.062 | **1.020** (1.020) / 1.036 | **1.031** (1.028) / 1.042 | **1.051** (1.061) / 1.076 |
| `qwen9b.attn.qkv@tp4` | 2560 | 4096 | **1.258** / 1.251 | **1.046** (1.144) / 1.059 | **1.056** (1.044) / 1.053 | **1.054** (1.043) / 1.054 | **1.093** (1.062) / 1.090 | 0.973 (0.963) / 0.974 | **1.031** (1.033) / 1.030 |
| `qwen9b.gdn.in_proj@tp4` | 3088 | 4096 | **1.117** (1.205) / 1.118 | 0.962 (0.976) / 0.985 | **1.031** (1.038) / 1.045 | **1.038** (1.025) / 1.035 | **1.021** (1.014) / 1.019 | 0.962 (0.927) / 0.961 | 0.944 (0.941) / 0.948 |
| `qwen9b.mlp.fc1@tp4` | 6144 | 4096 | **1.073** (1.109) / 1.102 | 0.945 (0.944) / 0.952 | 0.900 (0.916) / 0.896 | 0.974 (0.969) / 0.976 | 0.956 (0.947) / 0.958 | **1.012** (1.009) / 1.015 | **1.023** (1.023) / 1.021 |
| `qwen9b.attn.o+gdn.out@tp4` | 4096 | 1024 | **1.227** (1.215) / 1.229 | **1.137** (1.149) / 1.135 | **1.045** (1.093) / 1.054 | **1.051** (1.032) / 1.048 | **1.051** (0.993) / 1.047 | **1.057** (1.049) / 1.055 | **1.044** (1.016) / 1.039 |
| `qwen9b.mlp.fc2@tp4` | 4096 | 3072 | **1.171** (1.332) / 1.195 | **1.009** (1.025) / 1.019 | 0.992 (0.985) / 0.995 | 0.981 (0.970) / 0.983 | 0.973 (0.967) / 0.977 | **1.023** (0.997) / 1.023 | **1.019** (1.017) / 1.019 |
| `qwen9b.lm_head@tp4` | 62080 | 4096 | 0.956 (0.944) / 0.958 | 0.977 (0.935) / 0.984 | 0.931 (0.930) / 0.944 | **1.020** (1.018) / 1.020 | **1.018** (1.017) / 1.023 | **1.029** (1.028) / 1.041 | **1.034** (1.034) / 1.045 |
| `glm.mla.q_down@tp1/2` | 768 | 2048 | **1.118** (1.124) / 1.096 | **1.076** (1.080) / 1.059 | **1.298** (1.375) / 1.296 | **1.120** (1.114) / 1.111 | **1.063** (1.044) / 1.053 | **1.032** (1.027) / 1.038 | **1.033** (1.071) / 1.047 |
| `glm.mla.kv_down@tp1/2` | 576 | 2048 | **1.133** (1.106) / 1.131 | **1.122** (1.137) / 1.108 | **1.071** (1.072) / 1.047 | **1.215** (1.306) / 1.220 | **1.059** (1.075) / 1.049 | **1.089** (1.072) / 1.084 | **1.046** (1.051) / 1.049 |
| `glm.mla.q_up@tp1` | 5120 | 768 | **1.165** (1.204) / 1.177 | **1.095** (1.114) / 1.095 | **1.103** (1.141) / 1.106 | **1.141** (1.125) / 1.141 | **1.115** (1.061) / 1.105 | **1.105** (1.090) / 1.105 | **1.089** (1.074) / 1.090 |
| `glm.mlp.fc1@tp1` | 20480 | 2048 | **1.094** (1.084) / 1.101 | **1.006** (1.020) / 1.006 | 0.960 (0.945) / 0.959 | **1.032** (1.004) / 1.029 | **1.020** (1.016) / 1.019 | **1.019** (1.018) / 1.024 | **1.031** (1.029) / 1.033 |
| `glm.shexp.fc1@tp1` | 3072 | 2048 | **1.258** (1.348) / 1.258 | **1.066** (1.114) / 1.067 | 0.995 (1.013) / 1.000 | 0.952 (0.941) / 0.955 | 0.989 (0.967) / 0.987 | 0.988 (0.970) / 0.991 | **1.035** (1.013) / 1.038 |
| `glm.attn.o@tp1` | 2048 | 5120 | **1.119** (1.003) / 1.116 | **1.145** (1.198) / 1.150 | **1.028** (1.035) / 1.036 | 0.986 (0.977) / 0.990 | 0.984 (0.983) / 0.983 | **1.000** (0.999) / 1.001 | **1.047** (1.048) / 1.045 |
| `glm.mlp.fc2@tp1` | 2048 | 10240 | **1.069** (1.034) / 1.080 | **1.093** (1.198) / 1.096 | 0.989 (1.021) / 0.995 | 0.972 (0.966) / 0.977 | 0.977 (0.981) / 0.976 | 0.989 (0.990) / 0.992 | **1.029** (1.029) / 1.029 |
| `glm.lm_head@tp1` | 154880 | 2048 | **1.039** (1.026) / 1.034 | **1.038** (1.041) / 1.036 | **1.022** (1.026) / 1.023 | **1.035** (1.035) / 1.036 | **1.017** (1.015) / 1.019 | **1.020** (1.018) / 1.030 | **1.021** (1.020) / 1.036 |
| `glm.mla.q_up@tp2` | 2560 | 768 | **1.199** (1.275) / 1.185 | **1.186** (1.192) / 1.160 | **1.080** (1.130) / 1.092 | **1.103** (1.123) / 1.105 | **1.226** (1.157) / 1.210 | **1.103** (1.079) / 1.098 | **1.082** (1.074) / 1.080 |
| `glm.mlp.fc1@tp2` | 10240 | 2048 | **1.102** (1.098) / 1.100 | **1.095** (1.087) / 1.097 | **1.007** (1.003) / 1.004 | 0.947 (0.942) / 0.948 | **1.023** (1.000) / 1.021 | **1.024** (1.022) / 1.022 | **1.021** (1.017) / 1.026 |
| `glm.shexp.fc1@tp2` | 1536 | 2048 | **1.086** (1.061) / 1.061 | **1.327** (1.379) / 1.314 | **1.121** (1.124) / 1.101 | **1.010** (1.017) / 1.014 | **1.029** (1.019) / 1.032 | **1.047** (1.041) / 1.051 | **1.011** (0.997) / 1.019 |
| `glm.attn.o@tp2` | 2048 | 2560 | **1.173** (1.096) / 1.150 | **1.182** (1.225) / 1.181 | **1.077** (1.091) / 1.088 | **1.015** (1.023) / 1.017 | **1.015** (1.019) / 1.013 | **1.023** (1.033) / 1.031 | **1.077** (1.049) / 1.081 |
| `glm.mlp.fc2@tp2` | 2048 | 1536 | **1.162** (1.159) / 1.154 | **1.206** (1.227) / 1.196 | **1.107** (1.140) / 1.121 | **1.047** (1.071) / 1.050 | **1.076** (1.081) / 1.078 | **1.059** (1.077) / 1.070 | **1.119** (1.137) / 1.125 |
| `glm.lm_head@tp2` | 77440 | 2048 | **1.033** (1.053) / 1.035 | **1.057** (0.976) / 1.056 | **1.034** (1.036) / 1.031 | **1.024** (1.025) / 1.020 | **1.020** (1.019) / 1.018 | **1.021** (1.019) / 1.024 | **1.022** (1.022) / 1.035 |
| `mimo.attn.qkv@tp4` | 1536 | 4096 | **1.100** (1.025) / 1.114 | **1.370** (1.400) / 1.355 | **1.059** (1.111) / 1.052 | 0.948 (0.958) / 0.961 | **1.008** (0.977) / 1.012 | **1.005** (0.996) / 1.007 | 0.988 (0.977) / 0.995 |
| `mimo.mlp.fc1@tp4` | 5504 | 4096 | **1.020** (1.108) / 1.066 | 0.927 (0.952) / 0.954 | 0.880 (0.917) / 0.889 | 0.847 (0.864) / 0.856 | 0.967 (0.945) / 0.964 | 0.972 (0.971) / 0.975 | 0.908 (0.908) / 0.917 |
| `mimo.lm_head@tp4` | 37920 | 4096 | 0.948 (0.940) / 0.952 | **1.001** (0.955) / 1.007 | **1.009** (0.964) / 1.009 | **1.023** (1.023) / 1.020 | **1.024** (1.022) / 1.029 | **1.030** (1.030) / 1.039 | **1.036** (1.035) / 1.043 |
185 bar rows above 1.00 on either device (`S7/s5/above.md`), by class (worse device): **(a1) 15** median 1.123
max 1.199 — the 12 sub-64-token rows (item 3: transposed frame 1.04–1.41× slower without W multicast) and 3
K = 768 rows; **(a2) 35** median 1.103 max 1.370 — item 1: the shared kernel form at cuBLAS's own tile;
**(b1) 17** median 1.047 max 1.127 — item 2: the in-cluster merge does not pay; **(b2) 39** median 1.022 max
1.029; **(b3) 41** median 1.042 max 1.195; **(c) 33** median 1.112 max 1.229; **(d) 5** median 1.144 max 1.339;
**(e) 0**.

#### The Fable review of items 1–2, verbatim (`S7/s5/FABLE_R7.md`)

**1. Item 1 (gap 24).** The foundation is a fair twin of our package but a confounded proxy for the gap: it shares with ours exactly the one thing nvjet does differently (1x2 pair, no multicast, 4 stages, versus nvjet's `2x2` A-multicast cluster at 16 stages; README 2501 already measured nvjet's L2 lookups at 44.2 vs our 63.5 MB). So "foundation is also slow" only shows the gap is not in the package's deltas; it cannot separate "shared form" from "2x2 cluster", because the foundation lacks the cluster too. Discriminating number: first→last UMMA on K=10240 is 16.1–16.6 µs for 10.7 GFLOP, i.e. ~650 TFLOPS against the M=64-per-SM half-rate ceiling of 128×4096×1.965 GHz ≈ 1030 TFLOPS: both mainloops are ~64 % tensor-busy, a feed/latency-bound loop, which is what multicast plus deep stages buys. The 0.25–0.6 µs decomposes from the stamps as: prologue +0.13 (barrier init 0.096 vs 0.032; alloc visible 0.352 vs 0.192 because ours allocates under the start barrier while the foundation's `TG_STAMP(26)` alloc is above it); epilogue +0.03–0.06; mainloop median of per-CTA differences +0.18/+0.45/−0.13 on single reps, while the n=40 totals (`ours_narrow_s1` − found) are only 0.21/0.30/0.22 µs, so the +0.45 is a one-rep artifact (CUPTI stdev 0.29). "Launch side ~0.2" is not supported: CUPTI minus visible span is 2.21/1.92/2.24 (ours) vs 2.11/2.34/2.30 (found). Cold first-load latency is 1.25–1.6 µs on both (not differential, but 12–25 % of visible span; nvjet pays it too). Only the alloc placement (~0.1 µs, ~1 % of an 8–12 µs row) is worth a change.

**2. Item 2 (gap 22).** Not a fair measurement of the design. The cm `Cfg` is `cta_group::1` 128xBN at BK=64 with 2–5 stages, whereas the published `PairN<176,2,0,7>` is a `cta_group::2` 256x176 pair at 7 stages: each cm CTA fetches the whole B tile per 128 rows (2x B bytes per output) and 2–3 stages × ~512 clk cover under 0.8 µs of latency — that is the 1.29–1.73x no-exchange floor, a build parameterisation, not the design. The exchange then adds 1.3–2.4x on top (4096x2304x2048 cm256: 46.1 → 67.3 µs; 288 tiles/74 clusters ≈ 3.9 tiles per cluster ⇒ ~5.4 µs per tile for 128 KB ≈ 24 GB/s, ~50x below DSMEM bandwidth). That is latency, not bandwidth: 8 chunk hand-offs per 256-wide tile, each two cluster-scope release/acquire round trips (128 remote arrives each way) at depth 2, with 128 threads per CTA spinning on `try_wait.parity.acquire.cluster` beside the mainloop warps. Single most likely reason: starved `cta_group::1` mainloop plus a per-chunk round-trip hand-off that serialises the epilogue beyond the next tile's mainloop, so the second accumulator stage hides nothing. A pair-of-pairs 4-CTA cluster (pair r = segment r) would keep the published mainloop, but needs a whole-tile landing buffer (128×BN×4 = 90–128 KB) the stage budget lacks, or the same per-chunk protocol; it buys ~0.7–1.2 µs of exposed epilogue per boundary and costs at least that. Not likely net positive; two accumulator stages at S=2 remain the BN ≤ 128 TMEM case (`kEpiStages` formula) or a merge through L2.

**3. Bits.** No arithmetic concern. Foundation == `narrow_s1` == cuBLAS on all three rows. cm: `merge_tree<2>({seg0, seg1})` evaluated only by CTA 0, seg0 first, one RNE in `store_step`; parities correct (`x_free` waits `(use−1)&1`, `x_full` waits `use&1`); `st.shared::cluster` ordered by `arrive.release.cluster` / `try_wait.acquire.cluster`; racecheck clean, plan relation 1604/1604. The `nx` build has wrong bits by construction and is measurement-only. Transposed frame not reviewed.

**4. Remaining gap.**
Gap 22: two accumulator stages at S=2 for BN ≥ 144 remain unbought; the in-cluster merge as built is 1.29–1.73x slower before its exchange (starved `cta_group::1` stages, 2x B bytes) and 1.4–4.8x with it (per-chunk cluster-scope round trips), so the result rejects this build, not the idea.
Gap 24: at nvjet's own 64x64 pair the shared single-pair form runs its mainloop at ~64 % of the half-rate tensor ceiling and the foundation is 1.054–1.086 vs cuBLAS; ours adds only ~0.2–0.3 µs (0.13 prologue, alloc under the start barrier), and the rest is nvjet's 2x2 multicast at 16 stages, which our multicast (8 stages, cluster-wide empty barrier) does not reproduce.

**Applied**: verdict 1 (the §4.30 item-1 text and gap 24 corrected: ours adds 0.21–0.30 µs, the rest is
attributed to nvjet's 2×2 multicast at 16 stages); verdict 2 and 4 (gap 22 recorded as "this build rejected,
not the idea"). **Not applied**: verdict 1's one worthwhile change (allocation above the start barrier, ~0.1 µs)
— no build was left in this round's scope; recorded in gap 24.

### 4.31 Round 8: the audited model shapes — a model tile table, and the host path

Scope: twelve forward GEMM weight geometries, M = 4 (decode), 15–23 / 54 / 88 (chunked prefill rows), 1024 (train). Same recipe, same
table digest `98452305060f4ff857ae9904`; every change below is scheduling or host code.

**Model tile table** (`segments._MODEL_TILES`, consulted by `plan_for` only when no override is passed).
Record mode, cold, `--candidates`, one clean lease per weight, M ∈ {1, 4, 8, 16, 19, 24, 32, 48, 54, 64,
88, 96, 128, 256, 512, 1024, 2048, 4096}: where another compiled whole-tree configuration of the same
split beat the rule's plan by > 1.5 %, it serves the band (previous measured M, this M]. 8 weights, 17
bands; e.g. `N=32768 K=1280` M = 16–23 `solo_s1` 1.150–1.155× cuBLAS → `q192d_s1` / `solo_a32_s1`
1.003–1.012; `N=25600 K=6144` M = 9–128 `solo_s1` 1.03–1.07 → `q192d_s1` 0.98–1.01; `N=8192 K=4096`
M = 54 `narrow_s1` 1.21 → `q112_s1` 1.065; `N=154880 K=4096` M ≤ 128 0.96–0.97 → 0.90–0.94. Contract
test: every entry is compiled, owns the whole tree at the published split, and its A fetch covers its
band. Battery PASS (plan relation unchanged: every entry was already a gated member).

**Host path.** `mm_sm100(a, b)` cost 19.7 µs of host time per call against `torch.mm`'s 7.7 (plan_for,
supported_shape, run_plan's checks and allocations, `torch.cuda.current_stream`, and in C++ a driver
tensor-map encode per operand plus the scheduler's magic-number verification over the whole index range).
Now: a per-(shape, strides, dtype, device) plan cache for whole-tree plans, the raw current stream, a
cached empty workspace, and in C++ a bounded cache of encoded maps and memoized magic numbers: **8.0 µs**
(`general/`: 18.0 → **6.8 µs**). In a layer stack (back-to-back calls over > 300 MB of rotating weights,
wall time per call) this is what decode sees: `N=128/64 K=4096` M = 4–16 0.74–0.98× cuBLAS (was
1.74–2.01), `N=4096 K=1280/1536` 0.96 (was 1.83–2.26), `N=512 K=5120` 0.88 (was 1.74).

**Kernel time on the audited rows, after** (record, cold, 84 rows = 12 weights × M ∈ {4, 16, 19, 23, 54,
88, 1024}): median **1.050**, p90 1.200, max 1.301, 30 at or below 1.00 (`scratchpad/mmr8/conf_*.json`).
What is left is not a table question — the best compiled candidate is the plan on every remaining row:
* `N ∈ {64, 128} K = 4096`, M = 4–88 (1.05–1.27): S = 2 with the whole tree on one or two clusters runs a
  2048-long chain on ≤ 4 SMs; cuBLAS splits K over many CTAs. A cut tree (`narrow_s1_part`, two clusters)
  measured equal. More parallelism needs a larger published S for these weights (a digest change).
* `N = 4096 K ∈ {1280, 1536}`, M = 4–88 (1.08–1.30): S = 1 (the policy cannot split K = 1280 / 1536), 64
  clusters on 128 SMs, fixed prologue and first-load latency dominate a 6 µs call.
* `N = 8192 K = 4096` decode (1.07–1.13), `N = 32768 K = 512` (1.06–1.15), `N = 512 K = 5120` (1.04–1.17),
  M = 1024 `N ∈ {1280, 32768, 154880}` (1.04–1.08): the foundation gaps of §4.30 (gap 24).

### 4.32 Round 8b: segment policy v3 — a larger S where S was the parallelism

`POLICY_VERSION` 3, table digest **`d4ded1068321bc59c5bc1640`** (was `98452305060f4ff857ae9904`; 94 rows,
was 83). `segments.MEASURED_SPLITS` gives three audited weights a larger S, still a per-weight
deployment-fixed constant that reads only (K, N), satisfies `SEGMENT_ALIGN` / `MIN_SEGMENT_K`, and runs
the same fixed balanced tree:

| weight (K, N) | v2 S | v3 S | segment_k |
|---|---|---|---|
| (4096, 64) | 2 | 8 | 512 |
| (4096, 128) | 2 | 8 | 512 |
| (5120, 512) | 2 | 4 | 1280 |

**These three weights' forward bits change**; no other row moves (contract test: clearing
`MEASURED_SPLITS` reproduces every other published S). The 12 audited weights (`MODEL_SITES`) are now
published rows, so the digest covers all of them; the nine others publish the S the v2 rule gave.

How S was chosen: every compiled plan at S ∈ {1, 2, 4, 8, 16} per weight, cold, cuBLAS in the same
process, M ∈ {4, 16, 23, 54, 88, 1024}; S minimising the equal-weight decode/prefill mean. The extra
parallelism exists only CUT (one segment per CTA pair, fp32 roots folded by the combine kernel in segment
order), so the model tile table now admits COMBINE plans: `narrow_s1_part` for M ≤ 1024 (N = 64/128) and
M ≤ 256 (N = 512), `wide_s4` for N = 512 at M 1025–4096. The host fast path covers cut plans.
`segments.root_plan_for` gives fp32-root callers a whole-tree publisher.

Declined (S is not the limiter; a larger S is slower at every M): N = 4096 at K = 1280 / 1536,
N = 1280 K = 5120, N = 8192 K = 4096; the wide-N weights already fill the machine at S = 1.

Record mode, cold, control 1.000, same lease, against cuBLAS (v2 → v3, `scratchpad/mmv3/rec_*.json`):
N = 64 M = 1–1024 1.12–1.27 → **0.87–1.05**; N = 128 M = 1–1024 0.88–1.19 → **0.82–0.95**; N = 512
M = 1–256 0.99–1.17 → **0.85–1.00**, M = 1024 1.09 → 1.09. Left above 1: N = 128 M = 2048 (1.18,
whole tree `narrow_s8`), N = 512 M = 1024–4096 (1.03–1.25). Host: 11.4 µs/call (torch.mm 8.9).

## 5. Rejected

Everything here was built and measured in this package. The rejections it inherits from
TileFoundry without re-deriving are in §6.

| Rejected | Numbers | Why |
|---|---|---|
| **the in-cluster merge (round 7, gap 22): a 2-CTA cluster of `cta_group::1` CTAs, one segment each, the top of the tree in CTA 0 over DSMEM** | §4.30: 35 kE-1 rows, best of `cm128/176/256_s2` / published median 2.78 (pull, one buffer) and 2.29 (push, two buffers), 1.43–4.80; without the exchange still 1.29–1.73× cuBLAS | a one-segment single-CTA tile moves twice the B bytes per output at 2–5 stages, and the per-chunk hand-off serialises the epilogue; bit-identical (plan relation 1604/1604), patch kept in `S7/s2/patch_cmerge.py` |
| **the transposed frame (round 7, gap 23): W on the 1-SM M = 64 atom, 8–48 tokens a CTA, transposed store** | §4.30: 12 sub-64-token rows, best / `narrow_s2` 1.243 (64-deep K) and 1.072 (256-deep K), 1.04–1.73 | every token tile re-reads its weight rows; cuBLAS shares them across a 1×4 / 2×4 cluster by multicast. Bit-identical (1620/1620); patch kept in `S7/s3/patch_trans.py` |
| **EPIRA (round 6): read + merge + pack the whole kEpiStages-1 tile, release, then store** | §4.26: 35 kE-1 rows median 0.9986 (0.9845–1.0223), control 1.0000; probe: T_read 1.06 → 0.61 µs, idle per boundary ~1.2 → ~0.7 µs, but the next tile's mainloop +6 % (4.10 → 4.35 µs on `vwide_s2`) | the staging/stores it moves off the critical path contend with the next mainloop's shared-memory traffic; the structural fix is two accumulator stages at S = 2 (gap 22) |
| **an exposed-epilogue term `waves · E` for kE-1 members (3.1(ii))** | §4.26: on the 98 S = 2 rows of round 5's sweep, oracle agreement 92 → 87 / 77 / 63 at E = 1000 / 2000 / 2500 clk | the kE-1 tiles are already the best available at S = 2 |
| **`q96` at 15 stages, `q192_s1` at 9** | §4.26: `q96_s2` 1.035–1.060 slower; `q96_s1` 0.921–0.992 at K ≥ 2048 but 1.026 at K = 768; `q192_s1` 0.945–0.982 but 1.012 at K = 768 | a K-blind rule cannot use a stage count that only pays at long K (gap 25); `q192_s2` at 9 stages IS adopted (0.962–0.991) |
| **STOREST 1 + 8 stages on `p144_s1`** | §4.26: 11 rows median 0.984 (0.942–1.059): one-wave K = 768 rows 1.039 / 1.059 | the extra stage helps the 4-wave K = 768 row (0.942) and hurts the one-wave ones |
| **FILL 10 (scheduler inside the split cluster arrival) on `PairN`/`QuadN`** | §4.26: 66 M ≤ 1024 rows median 1.0035; §4.25 re-attempt on the 13 rows of the round-6 families median 1.0025 | the foundation's "small loss at ≥ 72 clusters" holds; entry → first TMA is already the foundation's 0.70 µs |
| **`q32_s2` (16 stages) and `q48_s2` (19 stages), round 6** | §4.25: 1.32–1.44 on every row they serve, against `narrow_s2`'s 1.06–1.15 | 16 64-deep K blocks a segment; overhead-dominated, as round 5's `q32` |
| **a `cta_group::1` M = 64 tile (`u` families, §2.2)** | §4.25: `u256_s1` vs `solo_s1` at one CTA: 4.427 against 2.281 µs per 1024 K (1.94×) | the 1-SM M = 64 instruction is half rate; compiled once as the witness, not shipped |
| **multicast, round 6 (`vwide_mc1_s1`, `q96_mc1_s2`, `q192_mc1_s1`; `wide_mc1/2_s1` re-measured)** | §4.28, two devices: 1.033–1.113 (`wide_mc*`, `vwide_mc1`), 1.068–1.559 (`q*_mc1`) slower than their bases | the whole-cluster stage barrier costs more than the halved A traffic; no row is L2-bound (§4.24). `vwide_mc1_s1` compiled and gated, never selected |
| **the matched gate's block-clock criterion** | §4.23: duration vs block NVML clock corr −0.20 / −0.30 / −0.24 (vs compute witness +0.57 / +0.73 / +0.68); 4 % of calls pass with both criteria | the 2 ms NVML sample does not witness a power-capped call; recorded, not gated |
| **TMA multicast / 2×2 and 4×1 clusters (`wide_mc1_s1`, `wide_mc2_s1`) as a correctness rejection** | §4.13 | **superseded by §4.16**: the defect was a four-CTA cluster exiting while the other pair's multicast commits were in flight; fixed, bit-identical everywhere, back in the table and gated. Still not selected (§6, and the counter review: L2-to-SM 34–46 %, DRAM 15–35 % of peak) |
| **`q32` (128×32 pair) in the plan rule** | §4.18: wins 0 of 273 rows against the best of every candidate; 20–28 % behind `narrow_s2` on the 11 rows the cost model gave it | deleted in step 3 |
| **a pure ≥ 90 %-utilisation family cover** | §4.18: degenerates to 128×32 pairs (45 rows in its first pick) | utilisation ignores the per-UMMA overhead; covered by the cost model instead |
| **a K fill term in the rule (`stages · kBlockK / K`), `wide_st4` / `p192_st4` / `wide_k2` at K = 768** | §4.18: st4 12–30 % / 5–12 % slower on all 14 K = 768 rows, k2 ±2 %; the fill term moves agreement ±1 row | stage count is not the K = 768 mechanism (§4.20) |
| **an epilogue / per-tile / `kEpiStages = 1` / UMMA-overhead-constant term in `tile_cost`** | Fable review of §4.18: ±2 rows at best, serialising the epilogue strictly harmful; overhead 25/34 clk 198/189 vs 201 picks | the residual misranks are power-state noise |
| **4 pipeline stages on `vwide` (cuBLAS's depth)** | §4.19: 1.017–1.172 slower on 16 rows | depth is not what cuBLAS spends |
| **STOREST 4**, **TLOAD 32** | §4.19/§4.20: STOREST 4 (one stage fewer) 1.004–1.163 slower; TLOAD 32 0.985–1.011 | neither the store queue nor the TMEM load width limits |
| **EPI 5, register-direct C** | §4.20: K = 768 1.22–1.77 against 1.05–1.26; K = 4096 +1–4 % | uncoalesced row stores cost more than the staging they save |
| **one tile per cluster (non-persistent grid) at K = 768** | §4.20: 1.53–1.80 against 1.08–1.20 persistent | our per-CTA prologue is the dearer fixed cost |
| **`tall` (512×128 pair, two interleaved accumulator chains)** | §4.12: 1.4–1.9x slower than `wide` on the 61 RL rows with equal wave count | dominated in closed form on quantisation (`ceil(2t/74) ≤ 2·ceil(t/74)`), and it does not hide per-UMMA latency. Kept compiled as that negative result, never selected |
| **`s256` (128×256 single CTA) at prefill** | best of 20 on 1 of 275 RL rows | dominated in closed form: 2t CTAs on 148 SMs is t pairs on 74 slots |
| **a memory-traffic term in the tile cost model** | §4.14: at 3–9 TB/s it lowers agreement with the measured best from 226/275 to 123–209/275 | it fits only at a non-physical 14 TB/s, which is the term switched off |
| **the two-threshold prefill rule of §4.5** | §4.14: 169/275 agreement, median 1.058 against the cost model's 226/275 and 1.046 | fitted on four widths; replaced |
| **a block-only witness (one marker per block)** | §4.12: the same-callable control read 1.019 | a witness before every call is what makes `warm` exchangeable |
| **the in-kernel last-arriver fold as the cut tree's evaluator above `M = 1`** | §4.6: `N=1152 K=2048` at `M = 1 / 8 / 32 / 512`, fold 7.76 / 7.41 / 8.93 / 20.27 against the combine kernel's 8.34 / 7.15 / 6.98 / 10.14. `N=2048 K=2048` at `M=4096`: 193.82 against 62.50 | it removes the second launch and wins exactly where a launch dominates (`M=1`, by 0.6 µs) and loses everywhere else, because one CTA folds a whole tile serially where the combine kernel spreads that work over a launch. **Kept compiled, selectable and bit-gated** — it is the plan DTIR names, it is now available without a second launch, and it is the better of the two cut forms at `M=1`. Both cut forms still lose to the whole tree at every M, so the segment table does not move |
| **resident A, at every shape** | not built. The accounting: the streaming path loads `(K/kBlockK) · kKAtoms · kARows · kAtomK · 2 = kARows · K · 2` bytes of A per CTA per tile, and a resident A holding the same rows for the whole K loop loads **exactly the same bytes** once. At `N = 4096` the balanced grid is 64 clusters over 64 slots — one tile per CTA — and at decode `nm == 1`, so a CTA's A rows never change and residency re-loads nothing: the saving is **0.00 µs**. The one census shape where it would remove volume is `N = 5120 K = 14336` (two tiles per CTA), and its `224 × 1 KB = 224 KB` resident buffer exceeds the 128 KB the design frees, so the design's own K cap excludes the only row it would help | §4.7 recommended it on the strength of the 0.85 µs the volume model prices for the 8-row A box at `M=1 N=4096`, which was a non sequitur: that is a *volume* term and residency does not change volume. §4.10's review agreed and added the K-cap argument. **What the trick it needed — a `stride_byte_offset = 0` aliasing descriptor — is actually good for is the *streaming* stage buffers** (§2.10), which is worth 1.2 µs of prologue plus a doubled pipeline and needs no resident buffer, no extra barrier and no K cap. That is §4.9, and it is the pass's largest win |
| **an A TMA box shorter than the 8-row swizzle atom (`AROWS = 1, 2, 4`)** | §4.8: at `M=1`, `N=4096 K=4096` measures 8.48 / 8.64 / 8.32 against the 8-row box's 8.53 and the 16-row box's 8.58; flat on all six shapes probed (`N=1152` 6.384 against 6.415, `N=9216` 8.77 against 8.96, `N=12352` 11.36 against 11.14, `N=14336` 27.87 against 27.66, `N=5120 K=14336` 41.38 against 41.42) | the box is **legal** — `SWIZZLE_128B` constrains only the 128-byte inner extent, the outer extent is free, and the 8 rows belong to the UMMA *operand*'s group stride, not to the TMA — so §2.6's and §7 gap 6's old claim that 8 was the floor was wrong. It is also **worth nothing**, which is the finding that matters: the A box's charge is flat to 16 rows and then steps (32 rows 10.91, 64 rows 14.98), so it is not proportional to volume and §4.4's fit was fitted to the two largest boxes and never tested below 8. `_A_ROWS` stays `(8, 16)`; the three short boxes stay compiled and bit-gated so the negative result is reproducible against one binary |
| **`solo` with a 128-deep K block (`solo_k2`)** | §4.10: `M=32 N=14336 K=5120` 28.43 µs against `solo_s1`'s 27.98, and 29.02 against 28.11 with a 32-row A box | the row is HBM-efficiency-bound (147 MB at 5.2 TB/s against cuBLAS's 5.9), so the hypothesis was that 3 stages of 64 KB would beat 6 of 32 KB by asking for 256-byte pieces instead of 128-byte ones at the same bytes in flight. It is 1.6 % worse. Kept compiled as the control |
| **the cut tree on all four rows §7 gap 1 named** | §4.11, 24 probes: at `M ≤ 8` the cut tree is 4–12 % slower than the published plan on `(K=4096, N=24576)`, `(K=5120, N=14336)` and `(K=5120, N=34816)` and 19 % slower on `(K=14336, N=5120)`; at prefill `S=2` costs 0.6–2.4 % | this is what closes gap 1. The 11.2 % the gap rested on was against a published plan that §2.10 has since made 25 % faster. The one surviving positive regret is `(K=14336, N=5120)` at `M=32` alone, where a cut tree with the *combine* kernel is 38.67 against 42.35 — and `S` may not read `M`, and the rule that would select it flips three rows measured worse |
| **resident A for `M ≤ 8` at `N ≥ 14336` (the earlier, narrower rejection, kept for the record)** | not built. At `N=14336 K=5120 M=1` the 8-row and 32-row boxes are indistinguishable (30.82 against 30.69), so removing A entirely is worth **~0** there; the row is tensor- and HBM-bound, not A-bound | the `AROWS` axis already took everything a resident A could take on the wide rows. §4.7 then argued it was *not* rejected at `N=4096`-class shapes, on the strength of the model's 0.85 µs; the row above supersedes that. The aliasing descriptor §4.7 suggested as the route is real and is what §2.10 does — to the streaming buffers, not to a resident one |
| **the `cta_group::1` tile (`solo`) at prefill, and at decode below `N = 9472`** | prefill `N=4096 M=4096`: 95.28 µs against the 256×128 tile's 84.18. `N=14336 M=512`: 72.48 against the 256×256 tile's 56.69, `M=4096`: 431.18 against 358.59. Decode `N=4096 M=1`: 13.49 against the pair's 8.90; `N=1152 M=1`: 8.59 against 6.53 | halving the SMs per output tile is a decode lever and a prefill penalty: it doubles the per-SM B traffic for the same total, and the 1-SM M=128 N=128 instruction is ~85 clk against the pair's ~34, so it only wins once the pair needs a third wave of cluster slots (§4.5) |
| **a 32-row A box at `M ≥ 16`** | `N=1152 K=2048 M=32`: 6.61 µs at 32 rows against 5.30 at the tile's full height. `N=4096 M=32`: 7.90 against 7.84. `N=14336 M=32`: 28.62 against 27.94 | §4.4: the out-of-bounds fill is free from 16 in-bounds rows up, and a short box still pays the phantom-row zeroing and the releasing `cluster_arrive()`. `_A_ROWS` now ends at 16 and `_a_rows_for` returns the full height from `FILL_FREE_ROWS = 16`. The 32-row configurations stay compiled: they are a distinct A height the plan relation needs |
| **the 256×256 pair tile (`vwide`) at `N ≤ 9472`** | `M=512 N=4096`: 24.05 µs against the 256×128 tile's 14.99. `M=4096 N=4096`: 87.46 against 84.18. At decode, `N=4096 M=1`: 22.67 against 8.90 | it is the wide-N prefill member and nothing else. Above `WIDE_N` it wins and is selected (`N=14336 M=512`: 56.69 against 60.61; `M=4096`: 358.59 against 377.79), which is a change from the previous pass, where it was reached through a per-weight `_TILE_OVERRIDE` rather than a rule |
| **the 128×64 pair tile (`narrow`) at prefill above one wave** | `M=4096 N=1152`: 28.7 µs against the 256×128 tile's 19.3 (1.49x). `M=512 N=4096`: 26.6 against 18.4. `M=4096 N=14336`: 740 against 372 (2.0x) | the flat ~17-cycle per-UMMA overhead dominates once there are many waves, so the bigger instruction wins. It is kept for prefill *below* one wave, where it wins: `M=512 N=1152` is 72 clusters of 74 slots and measures 1.00x cuBLAS against the 256×128 tile's 1.21x |
| **the cut tree (one CTA per segment, FP32 partials, a combine kernel) as the decode default** | `M=32 N=1152`: 11.10 µs against the whole tree's 9.09, *even though* the cut plan busies 72 of 74 cluster slots and the whole tree only 18. `M=512 N=14336`: 84.9 against 65.6. `M=4096 N=14336`: 548 against 372 (1.47x) | the second kernel launch alone is 1.2–1.5 µs on this machine — a quarter of a decode GEMM — and the FP32 round trip is `2·S·M·N·4` bytes. Both outweigh the idle cluster slots the cut recovers. **Kept compiled and selectable**, and it is what the relation battery exercises; it is the plan DTIR names for decode, and it is available the moment a shape makes it pay |
| **`S = 8`** | would force the 128×64 tile at prefill (4 accumulators × 128 tensor-memory columns is already the whole 512 at the 256×128 tile), which the row above prices at up to 2x | capped at 4 in the policy. The combine kernel is still compiled for 8 roots, so the cap is a policy decision and can be lifted by one constant if a decode-only weight ever wants it |
| **an A TMA box at the tile's full height below 16 in-bounds rows** | `N=4096 K=4096 M=1`: 14.94 µs at a 64-row box against 8.50 at 8 rows. `N=14336 K=5120 M=1`: 41.14 at 128 rows against 30.82 at 8. And the reason, from §4.4: at 4 cluster slots the three box heights are indistinguishable (61.12 / 61.26 / 61.38) and at 64 they are 14.69 / 11.18 / 8.53 | out-of-bounds rows are *zero-filled* into shared memory by the TMA unit, those writes are issued and counted in the transaction expectation whether or not anything reads them, and they are charged against a shared ~9 TB/s fill bandwidth — but only while the box has fewer than 16 in-bounds rows, and only when the machine is full. The `AROWS` axis in §2.6, the 16-row step, and the phantom-CTA skip in §2.8 all follow from that one curve |
| **device-resident tensor maps (`TG_DESC` 1 and 2)** | TileFoundry measured no wall-clock gain from 1 and no surviving gain from 2 | and they need a host-side descriptor write per (re)preparation, which is not CUDA-graph capturable without keeping a staging buffer alive across replays. This package builds the three maps per call and passes them as `__grid_constant__` parameters. The 456 B → 32 B parameter block stays an open lever |
| **a wider persistent grid on a two-wave decode launch** | `N=5120 K=14336 M=1`: 41.47 µs balanced (two waves of 40 slots, 80 of 148 SMs busy) against 41.95 at 54 slots, 44.18 at 74 and 47.14 at 80. Same at `N=6176` (8.56 → 11.97), `N=8704` (16.48 → 19.92), `N=9216` (8.77 → 12.51) | the idle SMs look like the whole story on the package's worst rows and are not recoverable by scheduling: §4.4's fill path is contended, so more resident CTAs buy contention. The balanced rule (fewest waves, then fewest slots) stands, and §4.6 recovers those SMs by splitting K instead |
| **CUDA-event timing as a selection metric** | the interval quantises to ~1.024 µs and runs several µs above the device kernel interval; `cuBLAS` on `m512_n1152` reads 10.21 µs here against 5.65 µs by CUPTI | kept as a *screen* over the (shape × split × plan) grid, which is what it is good for. Nothing is selected or published from it |
| **TMA multicast** | not built here; TileFoundry measured +0.5 % to +69 % | the cross-pair stage-empty barrier locksteps the two pairs every stage |

---

## 6. Inherited evidence — do not re-derive

From `TileFoundry/experiments/dtir_cuda/gemm` (46 measured rounds) and its
`results/gemm_*/REPORT.md`. These are the reasons this package's knobs are where they are.

| Lever | Verdict |
|---|---|
| `TG_MCAST 1` / `2` (4-CTA cluster, A or B multicast) | rejected. +69 % on `m4096_n1152`, +0.5–1 % on `m512_n4096` even at nvjet's exact 2×2 shape: a cross-pair multicast makes the stage-empty barrier a whole-cluster barrier, which locksteps the two pairs every stage. Compiled since round 5 (`wide_mc1_s1`, `wide_mc2_s1`, fixed and gated, §4.16) and never selected. |
| clusters 2×2 / 2×4 / 4×1 / 4×2 | rejected, 1.5–60 % slower than 2×1. |
| `TG_BLOCK_N 192`, `TG_BLOCK_M 256` (512×128 pair tile) | rejected, +26 % and +1 %. |
| `TG_BLOCK_N 64` on wide rows | rejected, +22 % at the *same* slot fill, so parallelism is not the confound. |
| the mechanism | a `tcgen05.mma` costs a flat ~17 SM cycles of overhead regardless of instruction size, so every decomposition that buys parallelism by shrinking the UMMA loses more in the mainloop than it gains in the fill. This is why the narrow tile is a decode lever and not a general one. |
| `TG_EPI 0 / 2 / 3` | rejected. Per-warp store boxes are worst of four (4× the store descriptors); whole-tile TMEM reads lose to per-subtile. |
| `TG_STOREST 1` / `4` | rejected; depth 1 serialises a tile's store subtiles. |
| `TG_FILL` bits 0, 2, 4 | rejected. Bit 0 pushes `prefetch_tma_descriptor` from 0.03 µs to 0.42 µs after entry. |
| `TG_PRO 4`, `TG_PREF 1/2` (L2 prefetch before the start barrier) | rejected, +11 % and +2 %: a prefetch is a TMA op and delays the real loads even from an idle warp. |
| `TG_PRO 5`, `TG_PRO 7` | rejected; 6 is the placement. |
| `TG_DESC 1` / `2` (device-resident tensor maps) | rejected here for a second reason: `TG_DESC 1`'s gain appeared in the trace and not in the wall clock, and both need a host-side descriptor write per (re)preparation, which is not CUDA-graph-capturable without keeping a staging buffer alive across replays. This package builds the three maps per call and passes them as `__grid_constant__` parameters, which is graph-safe. The 456 B → 32 B parameter-block saving is an open lever. |
| `TG_TMA3` (rank-3 operand maps) | neutral; the producer is four stages ahead of the issuer throughout the trace, so TMA instruction count is not the constraint. Not compiled here. |
| `stmatrix` staging | rejected on arithmetic: it moves the same 16 B/thread as `st.shared.v4` and `tcgen05.ld.32dp32b` already gives each lane a contiguous row. |
| CUTLASS `StreamKScheduler` on SM100 | **hangs**. Every stream-K build deadlocked on the first launch, across 1-SM and 2-SM schedules and splits 1/2/4/8. Do not retry without a newer CUTLASS. |
| registers as a lever | refuted; nvjet runs *fewer* active warps at the same eligible-warp count. |
| `nvjet` SASS by symbol name | impossible; the name is synthesised at run time from a format string in `libcublasLt.so.13`. Do not retry. |
| the 1.2–1.5 µs launch floor | not addressable, identical at 16 and 144 CTAs and at 1 KB and 213 KB of shared memory. cuBLAS pays it too. |

TileFoundry's own DTIR segmented-GEMM campaign found **uniform split-K uniformly negative** at
prefill M (2.1–2.7× on every measured shape) with the partial workspace dominating, and ruled it
out in closed form for wide weights: `m512_n4096` at `S=8` writes and re-reads 134 MB for a
1.9 µs saving. This package does not contradict that — it is why the prefill plan owns every
segment on chip and writes **no** workspace at all, and why the segment table's regret prices the
partials at decode M only.

---

## 7. Remaining gaps, in priority order

1. **`N = 5120 K = 14336` at `M ≥ 16` is 1.43x, and it is the only row left that is badly out.** At
   `M ≤ 8` §2.10's aliased A took it from 1.445 to 1.110 by buying 8 pipeline stages with the shared
   memory the A stage stopped reserving. Above 8 the aliasing is not exact — `start + g · SBO` is
   linear, so no stride wraps a 16- or 32-row region under a 64-row instruction — and the plan falls
   back to the full-height box and four stages, which is where the 9.3 µs came from. **What would fix
   it is a second way to free the A stage above `M = 8`**, and there are two candidates, neither
   built: (a) a per-stage A buffer of `kARows` rows addressed by an *explicit* per-8-row-group offset
   in the issuer rather than by the descriptor's stride, which would need one descriptor rebuild per
   row group and 8 instead of 1 per UMMA; (b) an `AROWS = 16` stage with the operand's groups aliased
   in pairs, which no single `stride_byte_offset` expresses. §4.11 rules out the segment table as the
   answer and §4.10 rules out the tile space.
2. *(Round 6, §4.23: cuBLAS's `128x32_64x10_4x1_v` there is 112 CTAs of 128 N × 32 tokens (ncu grid 112), not "BN = 32, 448 tiles"; still open.)* **`M = 32 N = 14336 K = 5120` is 1.106x and every tile this kernel has was measured.** §4.10:
   HBM-efficiency-bound (147 MB of B at 5.2 TB/s against cuBLAS's 5.9), 112 tiles on 112 of 148 SMs,
   and `14336 = 128 · 112` makes that the best quantisation any `BN` that is a multiple of 64 admits.
   `solo_k2` (burst length), `solo_a32`, `vwide`, `narrow`, the slot sweep and a 2-CTA `solo` are all
   refuted with numbers. cuBLAS runs `nvjet_sm100_tst_128x32_64x10_4x1_v_bz_TNT` — `BN = 32`, ten
   stages, four waves, **no phantom rows** — so what is left is gaps 3 and 4.
3. **Closed as refuted (round 6, §4.25):** the 1-SM M = 64 instruction is half rate (1.94× the K slope of the 128×128 tile at equal MACs), and BN in 8-column steps on the 2x2 atom now exists (`q112`/`q144`/`q80`); `q32` loses. The original text: **A `cta_group::1` tile at `BM = 64`, and `BN = 32`.** Both are the same missing thing: an
   accumulator layout the epilogue does not have. `BM = 64` on one CTA halves the UMMA again
   (`M=64 N=128`, ~51 clk) and is what gap 2 wants; `BN = 32` is what cuBLAS uses on the `N = 14336`
   decode rows and needs a 32-wide store subtile (the epilogue's is 128 bytes, so `BN % 64 == 0`).
   New epilogue code, not a new instantiation.
4. **The UMMA issue chain is now measured and still not explained.** §4.8 pins it at **0.904 µs per
   1024 elements of K ≈ 27 SM clocks per `tcgen05.mma`**, from a K slope taken at **one cluster** where
   nothing else can be responsible — which settles the quantity and leaves §4.7's question open: if
   the ~10 clk above the 17 clk of tensor time is issuer-thread SASS it is reducible by precomputing
   descriptors, and if it is dependent-issue latency then two interleaved accumulator chains would
   hide it. §4.10 gave the two microbenchmarks that discriminate — insert 8 dependent IADDs between
   UMMAs (tests the issuer thread), and alternate two independent accumulators with the result
   discarded (tests dependent-issue latency) — and neither is run. Only the second could justify the
   interleaved two-segment plan, which would be a policy-version bump.
5. **Closed (round 5, `p224_s1`).** **`BN = 224`.** `14336 = 64 · 224` makes a 256×224 tile strictly better than 256×256 on the
   `N=14336` prefill rows (7–9 % on TileFoundry's CUTLASS side), and this kernel cannot express it for
   the same reason gap 3 names. §4.10 still ranks a 32-wide store subtile as the largest single piece
   of new epilogue code worth writing, because it opens `BN = 224` and `BN = 32` at once.
6. **Closed as a measurement (round 6, §4.24):** the `%globaltimer` probe exists; entry → first TMA 0.64–0.70 µs, first cold load ~1 µs, one-wave tails 0.74–1.18 µs. The original text: **The `M = 1` fixed cost is 3.20 µs at one cluster and 1.97 of it is the CUPTI launch floor.**
   §4.8's ladder. The floor is inherited and not addressable; `tcgen05.alloc` is 0.47–0.64; what is
   left is ~0.6–0.8 µs of prologue, first fill, epilogue and drain, and §2.10 already took the
   phantom-row zeroing out of it. §4.10's suggestion for the rest is a `%globaltimer` probe build that
   records CTA entry, post-`cluster_wait`, first and last `tcgen05.mma` and exit, one record per CTA,
   which would replace three rungs of the ladder with a direct reading. Not built.
7. **Re-scoped (round 6, §4.24–4.26):** the probe puts our entry → first TMA at the foundation's 0.70 µs and FILL bit 3 measured a loss twice (1.0035, 1.0025); what remains is gap 24. The original text: **The prologue's critical path.** With §2.10 rank 0 has nothing to zero, so the producer's first
   `kStages` loads could in principle be issued *before* the start cluster barrier (barrier init by
   warp 1 ordered ahead by a named barrier between warps 0 and 1 rather than by the cluster). §6
   rejected `TG_FILL`'s prefetch bits on prefill rows and §4.3 item 7 already asked for a decode
   re-check; gap 6's timestamp probe is what would say whether it is worth anything.
8. **fp32 partials are stored uncoalesced**, and the in-kernel fold reads them back that way. The cut
   plan writes `float4` straight from registers, so consecutive lanes write consecutive *rows*. Fine
   at decode M, wrong at prefill M, and part of why §4.6's fold loses at prefill. Staging them through
   shared memory and using an FP32 TMA store would fix both. Lower priority than it was: §4.11 has
   now measured every row a cut plan was proposed for and none of them wants one.
9. **`N = 9216 K = 2048` at `M = 32` is 1.35x and `M = 4096` is 1.12x**, and with the `M=1` row now at
   1.085 these are the second-worst pair in the census. Both run unchanged plans and neither has been
   diagnosed: `9216 / 64 = 144` decode clusters is 144 of 148 slots, i.e. the *most* nearly perfect
   quantisation in the census, so the `M = 32` gap is not a wave-count gap and no cuBLAS kernel-name
   capture was taken for it.
10. **The `16 in-bounds rows` threshold is empirical, and §4.8 narrows what it can be.** The charge is
   flat from a 1-row box to a 16-row box and then steps, which kills the volume reading and leaves
   §4.7's 16-row-unit hypothesis standing unverified. An `ncu` crossbar-counter run or a single-CTA
   TMA microbenchmark would settle it. Nothing the kernel does depends on the exact threshold — and
   with §2.10 selected at `M ≤ 8`, less than before.
11. **The prefill branch of §4.5 is thinner than the decode branch**: four widths and two M each,
   against the decode branch's thirteen widths and two M. `WIDE_N` separates `N=4096` from `N=14336`
   at prefill and nothing has been measured between them. §4.10's 34-point family probe would also
   pin the `N = 5120…9216` decode band, where the `narrow`/`solo` choice is a 4–9 % toss-up.
12. **Closed as a harness question; the cache condition remains.** §4.12: positional attribution
   plus a same-callable control makes every mode exchangeable to ±0.5 %, and strict alternation
   costs nothing (1.028 against blocks' 1.029). What is left is physical: the L2 state moves a
   sub-10 µs ratio by up to 5 %. The record takes the harsher dirty-cold bound, which over-states
   a served layer's dirty lines by up to ~3 % against us on those rows.
13. **Closed (round 5, §4.16).** The multicast configurations were not wrong in their transaction
   count; a four-CTA cluster could exit while the other pair's multicast commits were in flight.
   An end-of-kernel cluster barrier (four-CTA only), a per-CTA `tile_live` store predicate and a
   cluster-occupancy slot cap fix it: bit-identical on 20/20 probes and the 1156-comparison plan
   relation, memcheck and synccheck clean.
14. *(Round 6, §4.24/§4.26: the K = 768 mainloop is operand-feed-bound (P2: 122 clk/UMMA against a 76-clk floor, backlog ≈ 0); one more stage (`p144_s1` STOREST 1 + 8) gains 5.8 % on the 4-wave row and loses 3.9–5.9 % on one-wave rows; still open.)* **Refuted (round 5, §4.18/§4.20): short-K fill is not a rule term.** Fewer stages are 5–30 %
   slower at K = 768, a 128-deep K block ±2 %, and a fill term moves the rule's agreement ±1 row.
   **14′ (open, blocked): the K = 768 rows are 1.05–1.26 from a fixed ~0.5–0.8 µs per wave of
   tiles** (K-slope intercept; per-K cost at parity with cuBLAS). Not the epilogue store path
   (STOREST 4, TLOAD 32, EPI 5 all neutral or worse), not the grid shape (one tile per cluster
   1.53–1.80). Next: a `%globaltimer` per-tile timeline (gap 6's probe) to split the fixed cost
   between the accumulator hand-off, the first TMA latency of a tile and the epilogue tail.
15. **Raster order.** Unchanged: GROUP variants win 19 of 273 oracle rows in round 5's sweep, by
   0.1–3 %. No variants were built for the new families.
16. **Updated (round 6, §4.29): 52 / 52 of the 234 bar rows at or below 1.00, 49 on both (all 273: 66 / 68 / 63), median 1.034; 185 bar rows above on either device, classed a1 15, a2 37, b1 16, b2 43, b3 36, c 33, d 5 — causes and next changes in §4.29's class table and gaps 22–26.** The round-5 text: **The remaining RL gap (round 5, §4.22): 70 / 65 of 272 at or below 1.00 on two devices, 62 on
   both; median 1.029.** 117 of the 210 row-device pairs above 1.00 are a per-tile efficiency
   residual at ≥ 90 % modelled utilisation (median 1.025); 68 are quantisation at the shipped tile
   (median 1.101, mostly M ≤ 1024); 14 are K = 768 (gap 14′); 7 are sub-10 µs rows; 4 are
   power-capped. The instruction stream is not it (§4.19: 53.8 vs cuBLAS 49.1 warp-instructions per
   UMMA, time unchanged). The rule picks the oracle-best family on 201/273 rows (87.9 % within 3 %;
   on the 216 rows the harness can resolve 176/216 and 95.8 %). Two reliable residual misranks:
   `vwide` 7–9 % behind p224/p240 at `M=4096 N=31040` and `M=16384 N=20480`.
17. **Closed (round 5, §4.21).** 21 additive GLM/MiMo/9B rows, digest `98452305060f4ff857ae9904`,
   no round-4 row moved. `mimo.mlp.fc2@tp4` (K = 2752) stays declined by the policy.
18. **Closed (round 5, §4.16).** The ncu `cudaErrorMisalignedAddress` was a real race in the `PRO 6`
   prologue (the TMEM-slot sentinel clobbering the peer's `cta_group::2` allocation write), proven
   18/18 with an injected 100 µs pair skew and fixed by removing the sentinel. ncu after: 27/27
   instrumented runs clean.
19. **Closed (round 6, §4.23):** `--clock-gate matched` measures all six heaviest rows with control 0.9991–1.0006 and n ≥ 44, `M=16384 N=248320` at 1882 MHz. The original text: **(new) The harness cannot measure the heaviest rows on a power-capped card.** `M=16384` at
   N ∈ {248320, 154880} (6–20 ms a call) lose most blocks to the 97 % clock gate. `qwen9b.lm_head@tp1`
   at M = 16384 is unmeasured under the gate (ungated: 1.111 / 1.186, control 0.961 / 0.983), and 4
   more rows are flagged n < 20. A compute-bound drift witness, or a longer idle between blocks for
   those rows, is the next step.
20. **Closed (round 6, §4.27):** conflict-free by arithmetic for every row width; the counter reads 0 % on one-wave rows and charges overlap with a live mainloop. The original text: **(new) Epilogue staging bank conflicts.** The counter review measured 38–45 % extra shared-store
   wavefronts on the swizzled `st.shared.v4` staging (nvjet's `STSM` 19–23 %). They are hidden by
   `kEpiStages = 2` on every plan measured, and the new families with `kEpiStages = 1` (s2 members)
   are where it could surface. Not addressed.
21. **(new) The collectives entry points are untimed here.** §4.17's modes are bit-gated, not timed;
   the collectives track times them inside pik.
22. **Re-scoped (round 7, §4.30):** the in-cluster merge was built and is bit-identical, and it is 1.43–4.80× slower (1.29–1.73× even without its exchange: `cta_group::1` at 2–5 stages, twice the B bytes; the exchange adds per-chunk cluster-scope round trips). That rejects this build, not the idea; a pair-of-pairs 4-CTA cluster would need a 90–128 KB landing buffer. Two accumulator stages at S = 2 for BN ≥ 144 remain unbought. The round-6 text: **(new, round 6) M-EPI1: one accumulator stage at S = 2 on BN ≥ 144.** The (b1) rows and the kE-1 rows
   of (c) lose 1.12–1.38 µs of tensor time per tile boundary (§4.24); EPIRA halves the exposed read but the
   moved stores slow the next mainloop 6 % (§4.26). The structural fix is the plan's §2.5 design: a 2-CTA
   cluster of `cta_group::1` CTAs, one segment each, merging the two fp32 roots in-cluster through DSMEM — two
   accumulator stages at S = 2. Not built (the 1R review attributed the S = 2 M ≤ 512 rows to feed and fixed
   cost); rows: the 35 RL rows on `vwide_s2`/`p240_s2`/`p176_s2`/`p192_s2`/`p144_s2` (§4.26's targeted set).
23. **Re-scoped (round 7, §4.30):** built and bit-identical; 1.040–1.410× `narrow_s2` at a 256-deep K block. What is missing is cuBLAS's weight multicast across the token tiles of a 1×4 / 2×4 cluster (a single-CTA 4-CTA multicast mode this kernel does not have). The round-6 text: **(new, round 6) The transposed frame (§2.6 of the plan) for the sub-64-token (a1) rows.** 12 rows —
   `M=256` N ∈ {256, 576, 768, 1152, 1536, 1544}, `M=512` N ∈ {128, 256, 576, 768}, `M=1024` N ∈ {128, 256}
   — are served by cuBLAS with 8/16/32/48-token tiles at 96–148 CTAs (`64x8_..._1x4`, `64x16_...`,
   `64x32_..._2cta`, `48x64_..._2cta`); our finest in-frame tile is 128 tokens × 64 and `narrow_s2` is 1.06–1.15
   there. Design: A/B map swap + a transposing (`stmatrix.trans`) epilogue; bits gated by the plan relation.
24. **Isolated (round 7, §4.30):** the TileFoundry foundation kernel at the same tile, bits and CTA count is itself 1.054–1.086 against cuBLAS where ours is 1.068–1.112; ours adds 0.21–0.30 µs (prologue +0.13 to the first TMA, the allocation under the start barrier — the one change worth ~0.1 µs). The rest is nvjet's 2×2 A-multicast cluster at 16 stages, which neither kernel has (our multicast: 8 stages, cluster-wide empty barrier, §4.28). The round-6 text: **(new, round 6) The per-CTA fixed cost at cuBLAS's own decomposition.** `q112_s1` at `M=256 N=4096
   K=4096` IS nvjet's `112x64_64x14_1x2_2cta` (148 CTAs, 14 stages) and is 1.072; ncu puts our non-tensor active
   cycles 0.70 µs (P1) and 1.78 µs (P5) above cuBLAS's at identical tensor cycles. Not the prologue's scheduler
   placement (FILL 10, twice) nor the tensormap/barrier order; unidentified.
25. **Closed (round 7, §4.30):** `q96d_s1` / `q192d_s1` substituted at K ≥ 2048, 0.919–0.983 of the 8-stage time on eight rows. The round-6 text: **(new, round 6) Stage depth that pays only at long K.** `q96_s1` at 15 stages is 0.921–0.992 at K ≥ 2048
   and 1.026 at K = 768; a stage-count member chosen by K would need a K-aware term the rule does not have.
26. **(new, round 6) The rule's K bound.** `ROUND6_FAMILY_MIN_K = 1024` excludes the three K = 768 rows where
   the cost model would pick a round-6 family: two measured losses (1.198 / 1.224) and one gain
   (`M=256 N=5120 K=768` `q144_s1` 1.141 against `q192_s1` 1.157) — the K-blind cost cannot tell them apart.

## 8. Layout, and how it is wired in

```
mm_sm100/
  csrc/mm_sm100_common.cuh   the recipe, stated where the kernel is
  csrc/mm_sm100_merge.cuh    merge_tree -- the declared tree, the only implementation
  csrc/mm_sm100_leaf.cuh     the templated tcgen05 leaf, the in-kernel fold, the combine kernel
  csrc/mm_sm100_gemm.cu      tensor maps, the balanced grid, the 135-entry config table, torch bindings
  _extension.py              build_sm100_extension + profile_digest
  segments.py                the segment policy, the published table, and the execution plans
  segments.json              83 published rows + digest (98452305060f4ff857ae9904)
  ops.py                     the torch-facing surface, and the fold's arrival-counter pool
  spec.py                    ARCH, RECIPE_VERSION, IMPL_ID, TWIN_CLASS, IMPLS
  integration.py             install_mm_sm100() -- the process-wide provider, default off
  benchmark.py               events screen, the cupti metric of record, and the probe sweeps
  tests/test_contract_cpu.py        declarations, the table and the wiring, no CUDA
  tests/test_mm_sm100_gpu.py        collected, skipped off sm100
  tests/mm_sm100_battery_gpu.py     the script battery: accuracy + every relation (12 sections)
```

The integration this package owed is **done**, and all of it but `integration.py` is one line or one
record in a file it does not own:

* **`spec.py: IMPLS`** —
  `ImplSpec(op="mm", impl_id="sm100_tcgen05_segtree", version=1, supported_archs={"sm100"}, twin_class="mm.dense.segtree")`,
  and the same record is in the family's flat `mm/spec.py: IMPLS` tuple beside
  `triton_batch_invariant` and `cublaslt_pinned`. The two sm90 ids are **not** members of the twin
  class and are not renamed: they are different recipes.
* **`core/registry.TWIN_PROOFS["mm.dense.segtree"]`** — names
  `isoexec/ops/mm/mm_sm100/tests/mm_sm100_battery_gpu.py`. `ImplSpec.__post_init__` refuses a
  `twin_class` the table does not name a battery for, so the declaration and the test cannot drift:
  a twin claim is a test that passes, not a string. The class is *this program* — fixed per-weight
  K segments, each from zero in ascending K, the balanced adjacent-pair tree over the segment index,
  one BF16 rounding — so a future fp8 leaf or 64-row single-CTA tile joins by passing that battery.
* **battery registration** —
  `checks/tests/test_gpu_battery_manifest_cpu.py::BATTERIES` has the row, with the claim spelled out
  to the axes §3 actually sweeps. `test_manifest_covers_every_battery_file` is what forces it: a
  battery file a default `pytest` does not collect and the manifest does not name is evidence
  nothing runs.
* **provider wiring** — `integration.py::install_mm_sm100()`, default off behind
  `ISOEXEC_MM_SM100=1`, mirroring `ops/mm/mm_cublaslt.py`: it wraps whatever
  `mm_batch_invariant.matmul_persistent` currently is, serves the shapes §1.4 does not decline,
  falls through for the rest, marks its own wrapper `_isoexec_sm100 = True`, and re-runs
  `seam.install_vendored_mm()` so the engine's entry points reach the installed chain.
  `trainer.mm_impl_id()` and `_refuse_stale_record` now share one `_live_impl_id(provider)` that
  reads that marker first. **`mm_runtime_seam` itself needed no change** — its
  `_MatmulPersistentProxy` already delegates `__getattr__` to the live callable, which is exactly
  the property that lets a third provider land without touching it, and is why that transparency was
  built in the first place.
* **what the record is.** `integration.record()` returns
  `(impl_id, recipe_version, segment_table_digest, segment_policy_version)`, because the impl id
  alone does not pin the arithmetic: `S` per weight is data. A peer compares all four.
* **the flag is classified.** `ISOEXEC_MM_SM100` is a `Flag` in `core/flags.py` with
  `disposition = DEPLOYMENT`, and it is in `NUMERICS_SWITCHES` — two processes that differ in it run
  different arithmetic, so check 3 must compare it. Its notes say the record is the impl id *and*
  the table digest, and it is in `test_flag_channel_reach_cpu.KNOWN_WRONG_CHANNEL` for exactly the
  reason `ISOEXEC_MM_CUBLASLT` is: the provider installs at the one site both runtimes call, so a
  launcher that exports it for the trainer exports it for the engine it spawns, and the manifest
  handshake refuses a pair that disagrees because the impl id is a live predicate read off the
  installed callable.
* **`mm:sm100_tcgen05_segtree` is in `checks/tests/test_fleet_resolution_cpu.ORPHANS`**, with the
  reason: `ops/mm/spec.py` is a flat tuple so the record is declared on every host, that survey pins
  the fleet's 8×H100 arch, and no sm90 placement can reach an sm100 impl. The alternative would be
  to make `mm/spec.py` lazy the way `ops/moe/spec.py` is; that is a change to a shared file for an
  arch the fleet does not run, and it is not this package's to make.

Still not done, and deliberately outside this package:

* `assert_battery_covers_live_arch` does not exist in `core/registry.py`. Every sm100
  `tests/README.md` in the tree references it; it is one helper shared by every op agent's package
  and not this one's to invent.
* `install_mm_sm100()` has **no init-time per-shape self-check** of the kind `mm_cublaslt` runs. It
  checks the arch, the SM count and that the compiled configuration table and `segments.py` agree in
  both directions, and then trusts the battery. A per-shape probe would be the wrong shape here
  anyway: the claim is not "bit-equal to Triton" — the bits differ from Triton by design — so there
  is nothing a probe could compare against that the battery does not already compare against.

## Development record

Round-5 and round-6 plans recorded proposed work, not completed gates. The production contract, measured execution variants, failures, and open gaps are recorded in this README. The `general/` CUDA implementation is a live fallback for BF16 layouts and batch matmul, including GLM runtime calls; it is retained with the leaf kernel. `segments.py` and `segments.json` are production policy data.

### Retained test contract

The CPU contract tests check segment-policy purity in (K,N,dtype), alignment, published-table digest, legal plans, and unsupported-shape refusal. The GPU battery uses bitwise integer-view comparison (including signed zero), FP64 error against a cuBLAS-scaled gate, batch-row invariance, plan/grid/graph invariance, and unsplit cuBLAS identity where applicable. Battery exit 2 means incomplete, never pass.

### Source cleanup status (2026-10-10)

The measurement harness was retired after its deployed dense-weight census was copied into `tests/_helpers.py` for the CPU policy contract test. The published segment and tile tables and the `slots_override` launch geometry argument remain source APIs used to express the execution plan and test ownership invariance. The historical performance data above were not rerun in this cleanup.
