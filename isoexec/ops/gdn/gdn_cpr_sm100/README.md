> Current PR scope and support limits: [SM100 counterparts](../../../../docs/sm100-counterparts.md). Measurements and removed tuning controls below are development history, not fresh validation of this PR.

# Gated DeltaNet core on SM100 (Blackwell B200), chunk-parallel prefill with RECURRENT decode (`gdn_cpr_sm100`)

The SM100 GDN provider implements the gated delta rule (Qwen3.5 / 3.6 linear attention) in CUDA with
**one arithmetic identity for decode, prefill, chunked prefill and trainer forward** — and, on this
architecture, with the **same arithmetic identity as `gdn_cpr_sm90`**. Head geometry
`head_k_dim = head_v_dim = 128`, bf16 activations, an fp32 boundary state, any head counts with
`hv % hk == 0`.

**AFTER ROUND 6 THERE ARE TWO EVALUATORS OF THAT ONE IDENTITY, AND THAT IS THE PASS'S LARGEST CHANGE.**
Prefill, chunked prefill and the trainer forward run the CHUNK-PARALLEL form; a decode step runs the
RECURRENT form (`csrc/decode.cu`), which evaluates row `j = pos mod 64` of the same chunk arithmetic
INCREMENTALLY out of the record's already-computed rows `[0, j)` instead of asking the 64-row chunk kernel
for one row and predicating the other sixty-three away. That is what `gdn_cpr_sm90` has always done, and
five passes of this package did not: the chunk-form decode still walked 64-row tiles, still ran the whole
X solve and still issued 64-row chains for one token. The recurrent step is **1.6x to 3.6x faster on every
decode row** and it is the first thing that takes any decode row UNDER the baseline. The chunk-form decode
kernel stays in the build, because a second evaluator is only admissible if it is provably not a second
arithmetic, and the relation that says so has to be runnable: `tests/test_identity_gpu.py` compares the two
bit for bit on a seventy-step stream in four geometries, at every open-chunk offset 0 to 63, and across
slot moves, NULL lanes and forks.

```python
from isoexec.ops.gdn.gdn_cpr_sm100 import CprState, decode, prefill
from isoexec.ops.gdn.gdn_cpr_sm100.integration import gdn_cpr_sm100_core   # trainer: forward + backward

pool = CprState.allocate(rows, hv, "cuda")                   # one record per (slot, value head)
o = prefill(q, k, v, a, b, A_log, dt_bias, cu_seqlens,       # [T, hv, 128] bf16
            state=pool, slot_in=slots, slot_out=slots)       # int32 slots; negative = NULL
o = decode(q, k, v, a, b, A_log, dt_bias, pool, slots)       # one token per sequence
```

`q, k` are the **raw** post-conv projections `[T, hk, 128]` (l2 normalization is in-kernel), `v` is
`[T, hv, 128]`, `a, b` the gate and beta logits `[T, hv]`, `A_log, dt_bias` `[hv]` fp32 or bf16 (read
natively). Rows may be strided views (e.g. of one fused `mixed_qkv` row) with 16-byte aligned rows.
`slot_in` / `slot_out` are int32 per sequence; a NULL input slot is the fresh (zero) state, a NULL output
slot discards the state. `slot_out` defaults to `slot_in`; different slots move a sequence. `decode` takes
an optional `split` -- CTAs per head along the value rows, 1 / 2 / 4 / 8 -- which `choose_decode_split`
picks from the call's shape when it is absent and which is an EXECUTION choice gated bit-identical, exactly
as the sm90 package's is. `prefill` picks
between ONE launch and the PREPARED TWO-LAUNCH structure by a rule on the call's shape -- after round 5,
simply **whether a sequence is at least four chunks long** (`ops._use_prepared`, "The prepared two-launch
prefill" below); both produce the same bits and the battery gates it, so nothing about the API or the caller
changes -- the second mode allocates its own workspace from the caller's stream and frees it with the call. Empty
sequences, `N = 0` batches and stateful `T = 0` packs (which still move their sequences' slots) are
accepted. The API is the sm90 package's, so a caller swaps packages by architecture and nothing else;
`max_seqlen`, `sweep_rows`, `cu_seqlens_cpu` and `split` are accepted and ignored, because this kernel
needs no workspace bound and no sweep width. `cu_seqlens_cpu` IS read now, and only as a performance
input: the prepared prefill's selection rule wants the LONGEST sequence of the pack and `cu_seqlens` lives
on the device, so when the host copy is supplied the rule uses its maximum and otherwise falls back to the
mean (see gap 0g, now closed). Anything unusable in it is ignored rather than rejected. `prefill` and `decode` also take an
optional `timeline=` (an int64 CUDA tensor), which is a diagnostic this package adds and the sm90 package
does not have: nothing production passes it, `tests/test_contract_cpu.py` declares it as the one permitted
addition, and with it absent the kernel's only cost is a predicated null test per phase.

Caller contract, identical to sm90's: a slot written by one sequence of a call must not be read by another
sequence of the same call (two sequences may read one slot: a fork); slots must lie in the pool (not
bounds-checked, as vLLM's are not); inputs must be complete on the stream the call is made on.

## Numerical contract (identity `sm100_cpr_v1`)

The recipe is `csrc/recipe.cuh`. It is the **same numerical program** as `gdn_cpr_sm90`'s `cuda_cpr_v1`:
64-token chunks aligned to absolute sequence position, the same l2 norm (FOLD32), the same gate scalar
graph, the same `(I + L)^-1` block orders and trees, the same rounding points, an fp32 boundary state, and
tensor-core contractions defined as **ascending k16 steps into one accumulator** — compiled with
`sm_100a`, `--fmad=false`, `--ftz=false` (the shared `NUMERICS_FLAGS`, so the only profile difference from
sm90 is the gencode target).

### Recipe version, and every accumulation-order change from sm90: none

`docs/sm100-bringup.md` expects an sm100 recipe version bump, on the grounds that tcgen05's k-step is 32
where wgmma's is 16 and the fp32 accumulation history inside a GEMM therefore differs. **That applies to a
kernel built on tcgen05. This kernel is not.** `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` is
retained on `sm_100a`, and a measured probe on a leased B200 establishes that every invariance the
identity rests on still holds for it (`tests/test_mma_facts_gpu.py` is the gate, one test per fact):

| Fact the identity uses | Where it is used | Result on B200 |
|---|---|---|
| placement invariance (lane, warp, CTA, SM) | every contraction | holds, K = 64 and 128, ordinary and wide-exponent operands |
| operand roles exchanged == the transpose | every product in `slab.cuh` is evaluated transposed | holds, 0 / 65536 elements differ per case |
| a k16 step whose B k-slice is all +0 may be skipped | the zero extension: a chunk evaluated for 1, 17 or 64 rows | holds |
| a k16 step whose **A** k-slice is all +0 may be skipped | the k-step pruning of the u / w and M d chains | holds (the two facts above it, composed, evaluated end to end) |
| the A operand facing such a slice only needs to be finite | the rows a chain does reach past `r_hi` are zero-filled, never masked out | holds |
| **a NON-FINITE A row reaches only its OWN output row** | `q^`, whose products are all discarded rather than zero-weighted, is not loaded at all past `r_hi`; in the PREPARED mode its stale rows are routinely NaN | holds (measured in round 4; asserted and ungated before) |
| a chain seeded with +0 never holds -0 | the pruned diagonal solve keeps one explicit `+0` add | holds |

**The k-step pruning does not change the program either, and this is the one place to be careful.** A
pruned chain evaluates FEWER `mma.sync` steps than the recipe's chain writes down -- the u / w chains stop
at the j-block's own i-block, the `M d` chain at the row block's own k-block -- and it is the two facts
above that make those steps free. But the load-bearing property is a different one: **the bound is a
function of the TILE, never of the call's length.** Row block 2's chain runs three k-steps whether the call
evaluates one token or sixty-four, so claims (b) and (c) -- split anywhere, decode then prefill -- hold
whether or not a skipped step is exactly free, and the battery's cross-shape bit-identity tests would not
notice if it were not. The facts are what make the pruned chain equal to `gdn_cpr_sm90`'s unpruned one;
the tile-only bound is what makes it equal to itself.

So the recipe version does **not** move and there is no accumulation-order change to document. The impl id
still does: `sm100_cpr_v1`, never `cuda_cpr_v1`, because the id is the kernel's identity and a proof
does not travel between architectures. The tests assert exactly that.

Two consequences worth stating plainly:

* This is a **stronger** position than the bringup document anticipated, not a weaker one — the sm100 and
  sm90 kernels evaluate one program.
* It is **not** a claim of cross-architecture bit equality. Nothing here was compared against an H100:
  this machine has none, and the PTX specification does not pin the internal summation of a single
  `mma.sync`, so whether Hopper and Blackwell agree on one k16 step is untested and unclaimed. What is
  claimed, and gated, is sm100 self-consistency: decode == prefill == chunked prefill == trainer forward.

### The identity, per token and head

```
k^ = rn(kf (*) rsqrt(FOLD32(kf^2) (+) 1e-6))       q^ likewise, times 128^-1/2         (bf16)
lg = -(e(A_log) (*) softplus(bf(a) (+) dt_bias))  beta = sigmoid(bf(b))   G_j = G_{j-1} (+) lg_j
KK_ij = CHAIN128(k^_i, k^_j)   KQ_ij = CHAIN128(k^_i, q^_j)
L_ji = (KK_ij (*) beta_j) (*) e(G_j (-) G_i)  (i < j)          X = (I + L)^-1 by 16-row blocks
xu_ji = rn(X_ji (*) beta_i)   xw_ji = rn((X_ji (*) beta_i) (*) e(G_i))
u_j = rn(CHAIN64_i(v_i, xu_ji))   w_j = rn(CHAIN64_i(k^_i, xw_ji))    S^ = rn(S_c)
d_j = rn(bf(u_j) (-) CHAIN128(S^, w_j))         M_ji = rn(KQ_ij (*) e(G_j (-) G_i))
o_j = rn(CHAIN64_i(d_i, M_ji; seed = CHAIN128(S^, q^_j) (*) e(G_j)))
S_{c+1} = CHAIN64_i(rn(bf(d_i) (*) e(G_63 (-) G_i)), k^_i; seed = S_c (*) e(G_63))        (fp32)
```

Every quantity is **row-separable**: row `j` depends only on the chunk's rows `<= j` and `S_c`. Absent
rows enter every chain with `+0` coefficients. A kernel that sees 1 row, 17 rows or 64 rows of a chunk
computes the same bits for the rows it evaluates. From the zero state the delta chain is `+0`, so `d = u`
exactly. `csrc/recipe.cuh` spells out the X solve's block orders (diagonal-block T4 trees, the earlier
blocks' T16 tree, `-X_bb P`).

### Claims, all bitwise

* (a) trainer forward == one-shot prefill (the trainer forward *is* the stateless prefill);
* (b) prefill split anywhere — mid-chunk, on boundaries, one-token pieces — == one prefill, outputs and
  every meaningful record byte;
* (c) prefill + N decode steps == one prefill, across chunk boundaries (the in-launch resync);
* (d) any batch composition, packing, lane order, slot placement, slot move, fork, CUDA graph or eager,
  NULL lanes with NaN inputs beside real ones, reused and NaN-poisoned pools;
* (e) **any phase-1 EXECUTION PLAN == any other** (`ops.PLANS`, 0 / 1 / 3 / 4 / 7 / 20), outputs and record, on
  36 prefill shapes across four geometries and on a 70-step decode stream. This is the claim that licenses
  selecting a plan per call kind on speed: it holds the inputs and the call shape fixed and varies only who
  evaluates what, in which order, with which loop widths.
* (f) **the PREPARED TWO-LAUNCH prefill == the one-launch kernel, in FOUR FORMS OF PHASE 1**
  (`ops.PLANS["prepared"]`, `["prepared_round4"]`, `["prepared_prekernel"]`, `["prepared_nofuse"]`),
  outputs and record, on 36 prefill shapes across four geometries, on a stateful pack at every open-chunk
  offset from 0 to 63, across a slot move with a NULL lane, on a 70-step decode stream taken off a prepared
  prefill's record in four geometries, and on the four claim-(d) composition shapes the rule declines. This
  is the claim that licenses splitting the kernel in two, choosing between the halves by a rule on the
  call's shape, and -- round 5 -- overlaying `u` and `w` on `L`/`X`/`P` to reach two CTAs per SM, reading
  the chunk's geometry out of a plan-kernel table, evaluating the key-head quantities in a launch of their
  own, and fusing two chains into one k-loop. Which shared address a tile lives at, how many CTAs are
  resident, where a scalar was read from and whether two chains share a k-loop do not enter the bits.

`tests/README.md` maps each claim to its test. Against a float64 reference of the same mathematical
function, outputs and boundary state are required within max-rel 1.5e-2 and rel-L2 1e-2 for a whole tensor
and **4e-2 / 2e-2 PER ROW**, which is looser on purpose: a per-row scale removes the averaging the
whole-tensor number gets for free, and the worst of the 2,080 (row count, row) comparisons is 1.64e-2 on
row 0 of a fresh sequence -- one 128-long bf16 dot product whose own scale is twenty times below the
tensor's. The per-row relation exists because the k-step prune is a function of the TILE and not of the
call, so every call shape agrees with every other whether or not a skipped step was free, and only the
mathematics can see a wrong prune (see "Remaining gaps" 5).

* (g) **THE RECURRENT DECODE STEP == THE CHUNK-FORM DECODE STEP** (`csrc/decode.cu` against
  `csrc/core.cu`), outputs and record, on a 70-step stream in four geometries, at EVERY open-chunk offset
  from 0 to 63, across a slot move, a NULL lane beside a real one and a fork, and at every value-row split
  (1 / 2 / 4 / 8 CTAs per head). This is the claim that licenses a second evaluator at all, and it is the
  one place in this package where the phrase "structural rather than argued" had to be given up.

**CLAIM (c) WAS STRUCTURAL FOR FIVE PASSES AND IS NOW GATED INSTEAD, AND THAT IS A REAL WEAKENING WORTH
STATING PLAINLY.** Until round 6 there was ONE kernel: decode was the chunk kernel given the geometry of a
one-token sequence, `r_lo`/`r_hi` were the only difference from a prefill chunk, and nothing about decode's
arithmetic could drift from prefill's because there was no second evaluator to drift. Round 6 built the
second evaluator, because the first was 3.2x slower than it needed to be on every decode row and the
package's whole purpose is to be shippable. So claim (c) now rests on relations rather than on structure:
`test_prefill_then_decode_equals_one_prefill`, `test_decode_only_stream_equals_one_prefill`,
`test_every_decode_evaluator_agrees_on_a_decode_stream_and_its_record` (four geometries),
`test_every_decode_evaluator_agrees_at_every_open_chunk_offset` (all sixty-four) and
`test_every_decode_evaluator_agrees_on_slot_moves_null_lanes_and_forks`. **What makes that a defensible
trade rather than a loss is that the chunk-form evaluator is still in the build**: the comparison is a
measurement any pass can re-run, not an argument that has to be re-derived, and the "Rejected variants"
entry for a hand-written decode kernel -- "a second evaluator is a second thing that can drift from the
recipe" -- is answered by keeping the first one and gating against it rather than by not building the
second.

**And the recurrent step is not a second RECIPE, which is the distinction the whole pass turns on.** Every
quantity in it is evaluated through a `csrc/recipe.cuh` definition, over the same operand vectors, in the
same order: `KK_.j` and `KQ_.j` keep the chunk form's operand roles exactly; `u_j`, `w_j`, `d_j`, `o_j` and
the boundary are the chunk form's chains with the operand roles EXCHANGED, which is the transpose by the
measured swapped-operand fact (and round 6 added the SEEDED form of that fact to
`tests/test_mma_facts_gpu.py`, which the second review had asked for); the k-step bound is the row's own
16-row block, which is what the chunk form's j-block bound reduces to for a one-row call; and the operand
elements past row `j` inside that block are masked to +0 in registers rather than zero-filled on the load
path, which is the same zero extension realized on the other operand.

## Design

### One kernel, one launch (`csrc/core.cu`) -- and, when the grid is too narrow, two (`csrc/prepared.cu`)
**Round 4 added a second launch structure and did not replace the first.** Everything in this section
describes the one-launch kernel, which serves decode, every prefill whose grid fills the machine, the
trainer forward and chunked prefill. The prepared two-launch prefill below evaluates the same recipe
through the same two functions when the one-launch grid is under ~98 CTAs; it is chosen by the call's
shape and gated bit-identical, so everything the one-launch kernel claims, it claims.

The grid has one CTA per (sequence, value head) in `cu_seqlens` order; 256 threads, eight warps of 16
value columns each. A CTA derives its own chunk geometry from `cu_seqlens` and its input slot's position,
walks that sequence's chunks in order, and keeps the fp32 boundary state in its warps' registers
throughout. Nothing but inputs, outputs, requested trainer saves and the engine record crosses global
memory. There is **no plan
kernel, no hand-off workspace and no cross-CTA wait**, so forward progress does not depend on dispatch
order or on how many CTAs are resident, and decode is graph-capturable as-is. (The PREPARED mode has a
plan kernel and a hand-off workspace and is a prefill-only path; it still has no cross-CTA wait, because
what orders its two launches is the stream and not a spin. Decode never takes it.) The sm90 package needs four
ordered launches and a chunk workspace for the same generality, because its sweep publishes boundary
states for parallel output units; that structure is not reproduced.

The caller contract is what makes the record traffic safe without ordering: records are per (slot, value
head) and a slot written by one sequence of a call is never read by another, so the CTA that reads a
record is the only one that writes it.

### The prepared two-launch prefill (`csrc/prepared.cu`), and the floor it exists to get under
A single-launch kernel that keeps the fp32 boundary state in registers has a HARD FLOOR of
`(chunks per sequence) x (full-chunk latency)`, because a sequence's chunks are serial and one CTA walks
them. At `T = 8192`, one sequence, 16/32 heads that is 128 x ~13.3 us with 32 of the machine's 148 SMs
busy, and nothing inside a chunk reaches it. Those are the rows this package lost worst, and the first
review put this structure fifth on its list, the second third, the third eighth -- with an estimate that
LOST to the baseline until the conversions came off the XU pipe. It is built now.

**The recurrence is only in phase 2.** Everything `chunk.cuh` does -- the rows in, the l2 norm, the gates
and `G`, `KK`/`KQ` into `L` and `M`, the `X` solve, `xu`/`xw`, `u` and `w` -- is a function of the chunk's
own tokens and of the input slot's open rows, and of NOTHING a previous chunk of the same call computes.
So:

* **launch A**, one CTA per (CHUNK, value head) over every chunk of every sequence: `wy_chunk` verbatim,
  then the tiles it produced published to a workspace -- `k^`, `q^`, `u`, `w` (Tile<64,128> bf16) and `M`
  (Tile<64,64>), byte for byte as the tiles lie, plus `gam` and `lam` as fp32. 74,240 B per (chunk, value
  head).
* **launch B**, one CTA per (SEQUENCE, value head): walk that sequence's chunks in order with the fp32
  state in registers, load each chunk's hand-off and run `slab_step` verbatim. This IS the recipe's chain,
  in the recipe's order.
* a one-CTA **plan kernel** ahead of them builds the chunk table, because `nch` depends on the input
  slot's `pos` -- which lives in device memory and which the host may not read on the engine's hot path.
  The host bounds the grid at `T / 64 + 2 nseq` chunk slots instead (`chunks_of` cannot exceed it) and the
  slots past the pack's own chunks carry `cseq = -1` and their CTAs return.

**Why the bits do not move.** `wy_chunk` and `slab_step` are the same functions the one-launch kernel
calls, given the same `ChunkGeo`, and what passes between them is the SHARED-MEMORY TILE IMAGE copied
verbatim through global memory. A copy is not a rounding: the hand-off is bf16 the recipe has already
rounded and fp32 gate words. The tiles' UNWRITTEN rows travel too, stale bits and all, which is what makes
the two modes identical rather than merely close -- every element a chain reads is either one the recipe
defines, or one whose product lands in an accumulator element that is never stored (the `q^` argument
above), or one the store selects away (`u`, `w`, and the record's delta rows).

**What had to move, and it is the one real hazard.** The record's open-chunk sections are READ by chunk 0
of a continuing sequence and WRITTEN by the sequence's last chunk. In one launch those are the same CTA in
order; across launch A's parallel grid they are two CTAs on the same bytes whenever `slot_out == slot_in`.
So **launch A writes no record byte at all**: `wy_chunk` gained a `PREP` template parameter that removes
its `keep_open` block, the open `X`, `P`, `G` and `beta` go to a per-(sequence, head) carry buffer, and
launch B -- which the stream orders after A -- copies them into the record beside the `S`, `S^`, `v` and
delta sections `slab_step` writes itself. The open `k^` rows come from launch B's own shared memory, which
still holds the last chunk's tile. `tests/test_identity_gpu.py` gates every open-chunk offset from 0 to 63
on a stateful pack, record included, which is the relation that would see this carry go wrong.

**LAUNCH A IS TWO CTAs PER SM, AND THAT IS ROUND 5'S LARGEST SINGLE CHANGE.** A phase-1-only CTA holds
no fp32 boundary state, so it compiles to 98 registers with no spill and two CTAs are free in the register
file; what kept it at one was that it ran on the one-launch kernel's 194,816-byte `Smem`, of which `sh_`
(32 KB) and `dt_` (16 KB) are dead in it. Two things close the 28,928-byte gap and both are LIFETIME
arguments rather than new storage:

* `sh_` and `dt_` are phase 2's tiles and now simply **do not exist** in launch A's layout -- launch B
  pulls the record's `S^` and delta rows into its own shared memory, so `wy_chunk<PREP = true>` compiles
  both copies out. **-48 KB.**
* `u` and `w` (32,768 B) **overlay `L` and `X`** inside a 37,888-byte union whose larger member is
  `L` + `X` + `P`. `u` starts where `L` does and `w` ends 1,024 B into `X`'s last row, so **`P` is never
  touched** -- the fifth Fable review checked the offsets and this file's first version of the sentence
  ("overlay `L`, `X` and `P`") was wrong about which bytes move. `L`'s last reader is the first half of
  `x_earlier_round<3>`; `X`'s is `xu`/`xw` in step 5 and the carry copy, both behind the barrier at the end
  of step 5; `u` and `w` are written in step 6. **-32,768 B.**

That is **112,896 B**, so two CTAs are 225,792 of the 233,472 an SM has. **The carveout has to be asked
for explicitly**: the driver sizes the unified L1 / shared split from the per-block request and 110.25 KB
lands on a configuration that fits ONE, so `cudaFuncAttributePreferredSharedMemoryCarveout =
cudaSharedmemCarveoutMaxShared` rides the same per-(kernel, device) bitmask as the opt-in.
`cudaOccupancyMaxActiveBlocksPerMultiprocessor` then returns 2 and
`tests/test_composition_gpu.py::test_launch_a_of_the_prepared_mode_is_two_ctas_per_sm` asserts it.

The one change it required is the one the fourth review named: **the carry's X and P copy moved out of
`publish` and into `wy_chunk`** at the `keep_open` site (`chunk.cuh`, `CarryRef`), because by publish time
those bytes are `u` and `w`. And it cost a **second shared-memory layout for `wy_chunk`**, which is now
templated on the layout (`class SM`, deduced from the argument) the way `slab_step` is templated on
`SlabTiles`. **The one-launch prefill's SASS did not move**: 255 registers and 160 / 64 / 56 / 168 bytes of
stack at plans 3 / 1 / 0 / +SAVE, byte for byte what round 4 built.

**Measured, and it is 1.41x on launch A**: at `T = 8192`, one sequence, 16/32, launch A goes **319.9 ->
226.3 us** (14.05 waves of 296 CTAs at 16.1 us a wave, i.e. **8.06 us per 148-CTA-equivalent against
11.38**); at `T = 32768` **1252.7 -> 877.2**; at tp4 `T = 8192` **82.9 -> 60.5**; at tp8 **46.9 -> 35.1**.
Every one of those is `ours` against `ours_p27` -- the round-4 launch A, a second instantiation in the same
build -- in one interleaved rotation.

**AND THE THREE-DEEP DEPENDENT GLOBAL PROLOGUE IS TWO-DEEP.** The plan kernel now emits a 32-byte
`ChunkRec` per chunk slot -- `{n, k, cs, len, j0, si, so, pad}` -- which launch A reads as **two
`LDG.E.128`** where it used to walk `cseq[slot]` -> `slot_in[n]` -> `pos(si, h)`, three round trips deep
before a single `cp.async` address was known (the fourth review's item 3, 1,800-2,700 cycles at 148
concurrent CTAs).

**AND THE TWO LOADS ARE NOT INDEPENDENT, WHICH THIS FILE CLAIMED AND THE FIFTH REVIEW DISPROVED FROM THE
SASS.** `gdn_prep_a<3, 1>` opens `LDG.E.128 R12, [R2]` / `ISETP.GE ... R12` / `@!P0 EXIT` /
`LDG.E.128 R4, [R2+0x10]`: the second half of the record is issued AFTER the exit test on the first,
because `if (n < 0) return;` sits between them. So the prologue is **two dependent round trips, not one** --
better than three, and not what was built. Reading `r1` before the test is five lines and the entry exists
for every slot; the review sizes it at ~0.3 us of a ~15 us CTA, about 2% of launch A and 0.6% of the row.
**It is NOT in this build**, because the twenty-seven-row table below was taken on this build and a CUPTI
number is comparable only inside the rotation and the binary it was taken in -- shipping a five-line
improvement after the table would make the table describe a kernel that is not the one measured, which is
the inference this package refuses. It is the first item of "Remaining gaps" 0a.

`j0` is read from **head 0**, which is the record's own contract and not a new
assumption: `pos` is written with the same `pos_in + len` for every head of a slot, a fresh slot is zero
for every head and `move_record` copies it, so the `hv` copies are equal by induction -- and the plan
kernel already depended on exactly that to derive each sequence's chunk count.

**Launch B's shared memory is its own, and DOUBLE-BUFFERED.** A CTA there runs no phase 1, so the 70 KB
the one-launch layout gives the X solve's scratch is free -- and what launch B waits on is exactly the
72 KB of hand-off it pulls in per chunk, measured at ~1.4 us of a 4.9 us chunk with one buffer. Two
buffers put chunk `k + 1`'s `cp.async` in flight while chunk `k` is evaluated: 210 KB of the 227 KB an SM
will give one CTA, and launch B went from 622.8 to 547.2 us at `T = 8192`, one sequence. `slab_step` takes
a `SlabTiles` struct rather than deriving its tiles from `Smem`, which is what lets the two layouts share
it; which shared addresses a tile lives at does not enter its bits.

**ROUND 5 FUSED LAUNCH B'S DELTA AND OUTPUT-SEED CHAINS** (`slab.cuh`, `FUSE`). Both are
`CHAIN128_d(A, S^)` over the same eight ascending k16 steps and both read the SAME B fragment
`frag_b2(sh, v0, 16 ks)` -- the delta chain with `A = w` and the seed with `A = q^` -- so one k-loop with
eight accumulator pairs a step evaluates both, in the recipe's k order, with every accumulator seeing
exactly the addends it saw before. Static `LDSM` goes 272 -> 256 and the kernel 245 -> 246 registers with
no spill. **Measured: launch B -3.4% to -4.2%** on three rows (884.1 -> 850.3 us at `T = 8192` one
sequence, 2,908.7 -> 2,800.6 at `T = 32768`, 931.9 -> 900.0 at tp8), so the row is 1.03x to 1.04x.

**The fourth review's item 2 estimated 7,744 -> 5,800-6,200 cycles a chunk and the measured effect is a
quarter of the low end**, for a reason worth writing down. The fusion removes 16 of 272 static `LDSM`
(5.9%) and **changes no MMA at all**. Per warp per chunk launch B issues ~212 `mma.sync`, ~128 `ldmatrix`
and ~28 `stmatrix` (static SASS of `gdn_prep_b<false, false, true>`: 424 `HMMA`, 256 `LDSM`, 56 `STSM`,
229 `F2FP` over the two `ALL` instantiations, so halve them for one chunk). Against the measured
551 TFLOP/s ceiling, 212 x 8 warps is ~3,400 cycles of tensor pipe; against four quarter-warp phases an
`ldmatrix.x4`, ~5,000 cycles of LSU; against the quarter-rate XU, the `F2FP` are ~1,800 cycles a
sub-partition. **The LSU is the largest of the three, which is why 5.9% of it measured 3.7%.**

**THE FIFTH REVIEW COUNTED THE SAME REGION OUT OF THE SASS AND CORRECTED TWO OF THOSE NUMBERS AND ONE
CONCLUSION.** Per warp on a steady chunk, between the loop-top and loop-bottom `BAR.SYNC` of
`gdn_prep_b<false, false, true>`: **212 `HMMA`, 126 `LDSM.x4`, 20 `STSM.x4`, 80 `F2FP`, 2 `BAR.SYNC` and
3 `MEMBAR.ALL.CTA`**, decomposing exactly as 8 (`S^` as B) + 32 (`w`) + 32 (`q^`) + 4 (`u`) + 32
(`k^`, `.trans`) + 4 (`d~`, `.trans`) + 10 (`M`) + 4 (`d`, `.trans`). Two corrections: the `M d` chain is
**20** MMAs and not 40 (`if (m < ks) continue` leaves 4 + 3 + 2 + 1 k-steps, not 10 x 2 x 2), and **106**
of the 126 loads are warp-invariant A operands rather than 116 of 140.

**And the conclusion it corrected is the one that matters, because it reopens the largest item in the
package.** This file claimed "4.2 us is a per-warp dependent-chain latency, so more CTAs do not shorten
it". The review's own arithmetic says otherwise: the fused loop's dependent-latency floor is eight k-steps
of accumulate latency with sixteen independent accumulators covering it, ~300 cycles, and the phase
measures ~2,500; the boundary chain's is ~140 against ~1,200. **The chain phases are four to nine times
above their latency floors and at 85-100% of the SHARED-MEMORY PORT, which is a PER-SM resource** -- so
splitting a (sequence, value head) across two or four CTAs of four or two warps, each owning 64 or 32 of
the 128 value columns with the per-warp code unchanged, divides the port, tensor and XU traffic per SM
while leaving every warp's chain alone. It is bit-identical by placement invariance -- a warp's chains,
operands, k order and seeds do not move; only which CTA hosts the warp does -- which is the licence the
ten-tile deal and the prepared mode already run on. The review's estimate is **launch B 542 -> 300-350 us
at two-way and 230-270 at four-way**, i.e. the `T = 8192` one-sequence row to 0.66-0.76x of the baseline.
It is **not built**, it is 150-250 lines, and it is the top of "Remaining gaps" 0c.

**ROUND 6 BUILT IT, AND THE TWO-WAY HALF OF THE ESTIMATE IS RIGHT WHILE THE FOUR-WAY HALF HAS THE WRONG
SIGN.** `SPLIT` CTAs share one (sequence, value head): CTA `sp` runs `8 / SPLIT` warps owning value columns
`[16 wb, 16 wb + 128/SPLIT)` with `wb = sp * 8 / SPLIT`, and the per-warp code is UNCHANGED -- same chains,
same operands, same k order, same seeds, the same 64 registers of fp32 state share. `slab_step` gained ONE
field, `SlabTiles::wb`, and one line (`vw = warp + tl.wb`); an aggregate initializer that leaves it out gets
`+0`, which is the one-launch kernel's case, so that kernel's SASS did not move. What had to move is the
value-INDEPENDENT work: the record's open `k^`, `X`, `P`, `G` and `beta`, the `pos` store and a token-less
slot move all go to CTA 0 of the head, and everything `slab_step` itself writes -- `S`, `S^`, `vb`, `db` and
the outputs -- was already partitioned by value column per warp, so no two siblings touch one byte.
`load_hand` slices what is value-partitioned (`u`, the `S^` value rows, the record's open delta rows) and
lets every sibling read what is not (`k^`, `q^`, `w` and `M` are A operands over the key dimension or the
token index), so the hand-off READ grows about 1.8x at two-way and 3.1x at four-way, into L2.

**Measured, launch B alone, one interleaved rotation per row:** at `T = 8192` one sequence 16/32
**528.1 -> 340.5 us two-way and 400.4 four-way**; 529.1 -> 334.0 / 377.5 at 4/8; 529.1 -> 333.0 / 375.5 at
2/4; at `T = 32768` one sequence 2,107.7 -> 1,339.0 / 1,590.4. **Two-way is 0.63-0.64x of launch B, which is
inside the review's 300-350 us estimate; four-way is WORSE than two-way on every row, where the review
estimated 230-270.** The mechanism is the one the review named and then under-weighted: the full-width
sections are re-read once per sibling, and four siblings pay that twice over for the same halving of the
per-SM port. And where the grid is already wide the split is a straight loss (`T = 32768`, 32 sequences:
478.2 -> 589.9 -> 1,316.1), which is what the one-wave bound in `ops._prep_split` is for -- two-way while
`2 nseq hv <= SMs`, unsplit past it. Four-way stays in the build as a gated variant and a measured
rejection.

The other half stands: of the 126 loads, 106 are A operands (`w`, `q^`, `M`, `k^`) that **all eight warps
load identically**, because a warp owns 16 VALUE COLUMNS and all 64 token rows -- and the review named the
blocking that collects part of it, which this file had not seen. A warp owning `Mb x Nb` of (rows x n8
tiles) loads `Mb + Nb/2` fragments per k-step for `Mb x Nb` MMAs; the current (4, 2) is 5 loads per 8 MMAs
and so is the (1, 8) decomposition this file rejected for decode's sake, **but (2, 4) -- a warp owning 64
d-rows by 32 value columns, the same 64 registers -- is 4 loads per 8 MMAs**: 126 -> 105 a warp, every chain
phase tensor-bound instead of port-bound, about -6 to -8% of launch B. Its price is a 64-thread named
barrier where a `__syncwarp` is now, and a second `slab_step` instantiation, because a one-row decode call
would leave one warp of each pair idle. See "Remaining gaps" 0c.

**THE SELECTION RULE IS NOT "DEPLOYMENT-FIXED", AND THE PHRASE THIS FILE USES FOR `ops.PLANS` MAY NOT BE
BORROWED FOR IT.** The plan rule is legitimate partly because a call is a prefill or a decode AT ITS CALL
SITE: no request can change which plan a prefill runs. The prepared rule reads the SEQUENCE COUNT and the
TOKEN COUNT, which are batch composition -- an engine that batches one long prompt alone and the same
prompt beside seven others runs the two through different launch structures. **The only thing that makes
that acceptable is that the two structures are bit-identical, and the gate is the whole licence.** It is
the same standard the package already holds itself to for claim (d) ("any batch composition, packing,
lane order, slot placement... does not enter the bits"), and this rule is inside that claim rather than
exempt from it: `test_the_prepared_two_launch_mode_is_bit_identical` and its four companions are what
say a sequence's output does not depend on who it was batched with. The fourth Fable review caught this
file reaching for the wrong justification.

**THE RULE, AND ROUND 5'S REFIT: THE CTA BOUND IS GONE.** Round 4's rule took the prepared mode when
`3 nseq hv <= 2 SMs` (98 CTAs on a 148-SM B200), because launch A ran at ONE CTA per SM and cost 11.4 us a
148-CTA wave against the one-launch kernel's ~8.8 us of phase 1 per chunk -- so the split only paid where
ROUNDING THE ONE-LAUNCH WAVE COUNT UP dominated. Launch A is two CTAs per SM now and costs 15.5 us a
296-CTA wave, i.e. **8.06 us a chunk of phase 1 against 8.8**, so it wins on the continuum term as well and
**the crossover left the machine.** Re-measured, `ours_p11` against `ours_1launch` in one interleaved
rotation per point, **65 points** over three geometries and `T` in {2048, 8192, 32768}:

| one-launch CTAs | 4 | 8 | 16 | 32 | 64 | 96 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| round 5, prepared / one-launch | 0.33-0.36 | 0.34-0.40 | 0.38-0.47 | 0.44-0.61 | 0.56-0.90 | 0.66-0.70 | **0.81-1.11** | **0.82-1.03** | 0.82-0.87 | **0.89-1.00** |
| round 4, same quantity | 0.35 | 0.37-0.41 | 0.45 | 0.50-0.55 | 0.70 | -- | 1.07 | 1.06 | -- | 1.15 |

**What is left is not a grid width, it is a CHUNK COUNT.** Every one of the three points where the split
lost has exactly TWO chunks a sequence -- there is no serial chain worth breaking, and the fitted fixed
cost of three launches instead of one is 8.3 us. At two chunks a sequence it is a coin flip (0.90, 1.00,
1.03, 1.11); at four or more it never lost in the sweep (worst 0.995). **So the rule is four chunks a
sequence and nothing else besides the workspace budget**, and the model both halves obey is written into
`ops._use_prepared` rather than a constant, so a machine with a different SM count gets the rule:

    one-launch =  ceil(nseq hv / SMs)         x nch x t1                     t1  = 13.44 us
    prepared   =  ceil(nseq nch hv / 2 SMs)   x tA2                          tA2 = 15.47 us a 2-CTA wave
               +  ceil(nseq hv / SMs) x nch   x tB   +  tfix                 tB  = 4.05, tfix = 8.28 us

It fits the 65 prepared measurements to a **median 1.9%** and agrees with the measured SIGN on **62 of
65**; the three it misses are all within 10% of parity. `nch` is approximated as `ceil(T / nseq / 64)`,
because the host knows only the pack's token count and sequence count and the exact chunk count needs each
slot's position, which lives on the device. Every input is the call's SHAPE -- tokens, sequences, head
counts -- so a call's arithmetic cannot depend on what else is in the batch, and the bit gate is what makes
the choice an execution choice.

**One consequence, and it is a loss of free coverage.** The old rule fired on ordinary battery shapes (a
200-token single sequence at 4/8 heads), so the DEFAULT-plan relations of the whole battery straddled the
two launch structures for nothing. `T >= 256 nseq` is stricter than `T >= 128 nseq`, so less of that is
free now and the licence rests entirely on the relations that FORCE `plan=11`: 36 prefill shapes, every
open-chunk offset 0 to 63, a slot move with a NULL lane, four decode streams and the four claim-(d)
composition shapes. Those were always the gate; they are now the only gate.

**A relation the battery USED TO GET FOR FREE, and round 5 lost most of it.** Round 4's rule fired on
ordinary test shapes -- `2 * 64 * nseq <= T` and `3 nseq hv <= 2 SMs` is true of a 200-token single sequence
at 4/8 heads -- so the DEFAULT-plan relations of the whole battery straddled the two modes for nothing: a
prepared prefill compared against a split prefill whose pieces are short enough to run one-launch
(`test_prefill_split_anywhere_equals_one_prefill`), against a decode stream, against the trainer forward
(which never takes the prepared path), and against the float64 reference. **Round 5's rule needs
`T >= 256 nseq`, so fewer of those shapes take the path and the licence rests entirely on the relations that
FORCE a prepared plan.** That is the set it always formally rested on; what is gone is the accident that
made it redundant, and the fifth review's four new relations -- 64 and 128 chunks a sequence, 320 sequences,
a 0xFF-poisoned workspace, `pos` across heads -- are what replace the accident with a choice.

**What round 5 left undone.** Launch A is two CTAs per SM and the plan-kernel table killed its three-deep
prologue; the (chunk, KEY head) pre-kernel was BUILT and GATED and **loses** (see "Rejected variants"); the
delta and output-seed chains of launch B are fused, but the real off-recurrence OVERLAP -- running the
output seed and `M d` of chunk `k` against the delta chain of chunk `k + 1` -- is not built, and neither is
windowing the workspace. See "Remaining gaps" 0c. Two smaller things it also does not do: a prefill in
the prepared mode is **three launches and a per-call workspace allocation**, so it is not CUDA-graph
capturable the way the one-launch prefill is (nothing production captures a prefill, and decode -- which
never takes this path -- is unchanged); and the diagnostic `timeline=` argument straddles the two
launches (ticks 0-13 come from launch A's CTA 0 and 14-21 from launch B's), so the per-phase table below
is read off the ONE-LAUNCH kernel and a prepared-mode timeline is not a single chunk's wall clock.

### The recurrent decode step (`csrc/decode.cu`), which is round 6's largest change
**A decode step is one token. For five passes it was evaluated by the 64-row chunk kernel with
sixty-three rows predicated away, and that was the wrong shape.** `gdn_cpr_sm90` has always evaluated it
the other way -- incrementally, row `j = pos mod 64` out of the record's already-computed rows `[0, j)` --
and round 5's own decomposition of the chunk-form step said so twice without the conclusion being drawn:
**44% of a step was "moving the record's prefix in and RE-DERIVING from it"**, and the value-row split was
rejected on the grounds that **65% of the step was value-independent phase-1 work every slab would
recompute**. Both are symptoms of the same thing. The prefix is already in the record; re-deriving it is
what the chunk shape forces.

**What the recurrent step evaluates.** The record holds the open chunk's rows `[0, j)`: `k^`, `v`, the
deltas, the rows of `X`, the open 16-row block's rows of `P`, `G` and `beta` (`csrc/state.cuh`, a format
that has a zero diff for the FOURTH pass running -- everything the recurrent form needs was already
there). So the step computes row `j`'s own quantities and nothing else:

1. `k^_j`, `q^_j` by FOLD32 on two warps, and the gate on one thread, both over the record loads.
2. `KK_.j`, `KQ_.j` -- `CHAIN128` over `d` of key rows `[16w, 16w+16)` against the two columns
   `(k^_j, q^_j)`, warp `w` taking i-block `w` when `16w <= j`. The operand ROLES are the chunk form's, so
   this is not even a transpose: `A` is the `k^` tile and `B` is an n8 tile whose columns 0 and 1 are the
   token's own normalized rows.
3. `L_j.`, `M_j.`, `e(G_j - G_i)` and `e(G_i)` on 64 threads.
4. `X_j.` -- the recipe's blocked solve read literally: `P_jm = T16_c CH4_c(L_j., X_.m)` for `m < 16B` over
   the record's `X` rows, the diagonal block by `x_block`, then `X_jm = -T4 CH4(Y_j., P_.m)` over the `P`
   rows. Then `xu_j.`, `xw_j.`.
5. `w_j = rn(CHAIN64_i(k^_i, xw_ji))` over eight 16-row `d` tiles and
   `u_j = rn(CHAIN64_i(v_i, xu_ji))` over this CTA's value tiles, both with `B + 1` k-steps as a
   TEMPLATE constant per branch.
6. `d_j` and the output seed as ONE k-loop: `CHAIN128_d(S^, w_j)` and `CHAIN128_d(S^, q^_j)` share the A
   operand `S^` and differ only in the B column, so an n8 tile whose columns 0 and 1 are `w_j` and `q^_j`
   evaluates both.
7. `o_j = rn(CHAIN64_i(d_i, M_ji; seed))`, then row `j` appended to the record.
8. At `j = 63` only, the in-kernel resync: `S_{c+1} = CHAIN64_i(d~_i, k^_i; S_c e(G_63))` and its bf16
   image. Between boundaries the fp32 `S` is neither read nor written and only the bf16 `S^` is read.

**Why the bits do not move, and this is the whole licence for a second evaluator.** Every quantity above is
a `recipe.cuh` definition over the same operand vectors in the same order. Three things carry it:
* the chains of 5, 6, 7 and 8 are the chunk form's chains with the OPERAND ROLES EXCHANGED -- here the big
  matrix is `A` and the single column is `B` -- which is exactly the transpose by the measured
  swapped-operand fact. The chunk form already runs on that fact for every product it evaluates; round 6
  added the SEEDED form of it to `tests/test_mma_facts_gpu.py`, which the second review had asked for and
  which the `M d` chain and the boundary need because both are seeded.
* the k-step bound is the ROW'S OWN 16-row block, `NS = B + 1`, which is what the chunk form's j-block
  bound reduces to for a one-row call. Inside block `B` the operand elements past row `j` are masked to
  **+0 in registers** (`mask_rows`) where the chunk form zero-fills them on the load path: the recipe's
  zero extension needs the coefficient to be +0 and the other operand to be FINITE, and on this path the
  other operand is a shared-memory row the step never loaded, so it is made +0 on the A side instead.
* `x_block` here is the UNPRUNED form of `chunk.cuh`'s prefix-pruned diagonal loop, and they are equal bit
  for bit. The pruned form evaluates `ffma` only below the row's own index and keeps ONE explicit `+0` add
  at it; the unpruned form evaluates all sixteen with `L_ji = +0` for `i >= j` and `X_im = +0` for the
  absent rows, so the products at and past `r` are `+0` and each `ffma(+0, +0, part)` is `part + 0` --
  which is the add the pruned form keeps, and a chain seeded with +0 never holds -0, so no later add can
  reintroduce one. The operands of the absent rows are zeroed rather than left stale, which is what makes
  them finite.

**EXECUTION, tuned on a B200 rather than copied from sm90.** Four warps, 128 threads; **72,848 B of shared
memory against the chunk-form decode kernel's 194,816, and 146 registers with no spill, so
`cudaOccupancyMaxActiveBlocksPerMultiprocessor` returns THREE CTAs per SM where it returned one.** That is
most of where the large-batch rows come from: at `B = 2048` and 32 value heads a step is 65,536 CTAs, so the
row IS the wave count, and three resident CTAs is three times fewer waves.
`tests/test_composition_gpu.py::test_the_recurrent_decode_kernel_is_three_ctas_per_sm` asserts it against
the driver, because a growth in `DecSmem` that silently cost a CTA would show up only as a regression
nobody could attribute.

**`S^` IS READ STRAIGHT FROM GLOBAL INTO REGISTERS AS A OPERANDS, and that is the one place this kernel
differs from sm90's by more than a tile shape.** sm90 stores `S^` in the record as the mma A-FRAGMENT
image, so a decode step reads a fragment with one 16-byte load. This package's `sh` section is the byte
image of a `Tile<128,128>`, because the chunk-parallel prefill reads it as a `B` operand through
`ldmatrix` -- so the four words an m16k16 A fragment needs sit at four separate 4-byte offsets inside two
16-byte chunks of two rows (`(2ks) ^ (row & 7)` and `(2ks+1) ^ (row & 7)`, and `(row + 8) & 7 == row & 7`,
so both rows share the XOR pattern). **Four `LDG.E.32` per (value tile, k16 step), issued in the CTA
prologue under the `pos` load, with no shared-memory round trip and no `ldmatrix` at all**; the four loads
of a fragment touch the same 32-byte sectors pairwise, so nothing is over-fetched. Making it one load per
fragment means a second, FRAGMENT-ordered image of `S^` in the record, which is a RECORD FORMAT change and
is named in "Remaining gaps" rather than taken here.

**THE VALUE-ROW SPLIT, AND IT IS THE OPPOSITE TRADE FROM THE ONE THE CHUNK FORM REJECTED.** A head is
split over `R` CTAs (1 / 2 / 4 / 8), CTA `r` owning value rows `[128r/R, 128(r+1)/R)`, with the
value-INDEPENDENT key side (`k^_j`, `q^_j`, the gate, `KK`/`KQ`, `L`, `M`, `X_j.`, `xu`, `xw`, `w_j`)
repeated per CTA and CTA 0 appending the key-side record sections. Each CTA reads and advances only its own
copies of `pos` (`NPOS = 8`, `csrc/state.cuh`) and reads only rows `[0, j)` while row `j` is appended, so
the CTAs of a head need NO ordering between them and the launch stays graph-capturable with no cross-CTA
wait. **The chunk-form decode rejected a value-row split because 65% of its step was value-independent
PREFIX work every slab would recompute; the recurrent step has no prefix work at all, only row `j`'s own
key side, so the entry that killed it does not reach here.** Measured, `R = 2 / R = 1` at 16/32 heads:
**0.88 at 32 items** (7.39 us against 8.43), **0.95 at 128**, **1.56 at 256** and 1.10 at 512 -- the step is
exactly the resident-wave boundary (`2 x 256 = 512 > 3 x 148`), so the rule is `R = 2` while `2 N hv` fits
one resident wave and `R = 1` past it. `R = 4` and `R = 8` are built and gated and never chosen; they tie
`R = 2` within 1% on a four-to-eight-item grid and lose everywhere else, because two of four warps own no
value tile at `R = 4` and three of four at `R = 8`.

**THE SINGLE LARGEST MEASURED WIN OF THE PASS IS A BRANCH, AND IT IS THE SAME FINDING THIS FILE ALREADY
RECORDS TWICE.** `frag_b_cols` builds the B fragment of an n8 tile whose columns 0 and 1 are two bf16
vectors. Written the obvious way -- `const uint16_t *c = g == 0 ? c0 : (g == 1 ? c1 : nullptr); if (c) {two
loads} else {b = 0}` -- the test is LANE-DIVERGENT (lanes 0-7 read one array, 8-15 the other, 16-31
neither), so ptxas puts a `BSSY`/`BSYNC` reconvergence pair around every call, **and every call sits between
two dependent `mma.sync`, which are warp-synchronous and must reconverge before they issue.** The
signature was unmistakable once it was looked for: `KK_.j, KQ_.j` measured **1,940 cycles for eight
`ldmatrix` and eight dependent MMAs whose own latency floor is about 200**, and the cost did not change with
how many warps had a live tile. Rewritten branch-free -- every lane loads (the dead ones from `c0`, which is
always a live array) and the result is SELECTED -- the phase is **~400 cycles**, `d_j and the output seed`
went **1,830 -> 441**, the whole in-CTA step **10,223 -> 6,465 cycles** and the `B = 1` wall clock
**7.49 -> 5.87 us**. Hoisting every fragment load above the dependent chain, which is what this file would
have predicted was the fix, was worth **nothing on its own** (1,781 -> 1,942, i.e. slightly worse) and is
kept because it is right; the branch was the whole of it. That is the third place this package has paid for
a runtime or divergent predicate sitting between two dependent tensor-core instructions -- after the l2
norm's row guard (10,243 against 3,403 cycles) and the X solve's runtime widths -- and the first where the
divergence was in an operand HELPER rather than in the chain.

### What Blackwell changed, and why
* **No wgmma.** `wgmma` is an `sm_90a` instruction; it does not exist on `sm_100a`. Every contraction the
  sm90 package expressed as a warpgroup MMA is an `mma.sync` chain over a new tile and warp decomposition
  here. That also removes the reason sm90 needed three shared-memory layouts: wgmma descriptors dictate
  operand majorness, while with `mma.sync` the *fragment load* carries the transpose. `csrc/tile.cuh` has
  **one** tile type, `Tile<ROWS, COLS>`, and four ISA-forced fragment loaders.
* **Transposed products.** Every product is evaluated with the value rows as the MMA's N, so the state
  accumulator is `S^T [d][v]`. The swapped-operand fact makes these the recipe's chains bit for bit.
* **The token index is the MMA's M, not the warp's identity.** Phase 2's warp `w` owns the sixteen VALUE
  columns `[16w, 16w+16)` of every tile it touches and ALL sixty-four token rows — so its state share is
  all 128 d-rows by two n8 tiles of v, still 64 fp32 registers, and its chains are m16 tiles OF THE TOKEN
  INDEX. This kernel first did the opposite (warp `w` took sixteen token rows of all 128 value columns),
  and the difference is decode: a call that evaluates one token row now leaves every warp with one live
  m16 tile of four, where before it left seven warps of eight with nothing to do.
* **Phase 2 has no CTA barrier.** A warp's sixteen value columns are its private property for the whole
  phase — it writes them, and it is the only reader — so every loop there is indexed by `lane` over its own
  two 16-byte chunk columns and ordering against its own earlier writes is `fence.proxy.async.shared::cta`
  plus `__syncwarp()`. `bar.sync` itself turned out to be cheap (a measured 41 cycles including a
  `cp.async.wait_group`), so this is worth less than the decomposition that made it possible; it is
  recorded because it is the shape, not because it is the win.
* **Accumulator-order quantities are read back as FRAGMENTS.** `d = rn(bf(u) - D)` needs `u` at exactly the
  positions the accumulator holds, which is the layout `store_acc` wrote — so one `ldmatrix` of the u tile
  as an A operand delivers all sixteen values of an m16 tile for both n8 tiles, in the accumulator's own
  element order. Four `ldmatrix` replace thirty-two scalar swizzled `LDS.U16`, and the same argument writes
  `M` with one `stmatrix` per m16 tile instead of sixteen scalar stores. A timeline said that address
  arithmetic, not the MMAs, was what made the delta phase the most expensive part of a decode step.
* **k-step pruning, from the recipe's own zeros.** `X_ji` is `+0` for `i > j`, so for the sixteen rows of a
  j-block every coefficient in an i-block above it is `+0` and the step is skippable — the measured B-slice
  fact carried to the A operand by the measured swapped-operand fact. The `u`/`w` chains therefore stop at
  the j-block's own i-block and the `M d` output chain stops at the row block's own k-block: ten k-steps
  instead of sixteen, and twenty instead of thirty-two, over a full chunk. **The bound is a property of the
  TILE, never of the call's length**, so a one-row call and a full chunk prune identically and agree bit for
  bit whether or not the skipped step is exactly free.
* **Load pruning, from the same zeros.** `k^` and `v` are loaded only to the 16-row block boundary above
  `r_hi` (no chain reaches past it, once the k-steps are pruned); `q^` only for the call's own rows,
  because every product of another row lands in an accumulator element that is never stored, and an
  element that is discarded does not have to be finite; `X` only for the record's prefix. `X_jm = +0` above
  a row's own 16-column block is now written by one small explicit loop, because the `P` sum reads it and
  the load-side zero-fill used to be its only source.
* **RUNTIME ROW PREDICATES INSIDE A DEPENDENT CHAIN COST MORE THAN THE WORK THEY SAVE.** This is the
  single largest finding of the pass. An `if (r < nrow)` between two dependent shuffles made the l2 norm
  10,243 cycles on a full chunk where the same code without the predicate took 3,403: ptxas stops
  interleaving the independent chains and runs them one after another. So `l2norm_rows` takes its guard as
  a template parameter, and `wy_chunk` and `slab_step` are templated on `ALL` — this call evaluates the
  WHOLE chunk, true of every chunk of a prefill but the last — with `core.cu` instantiating both halves.
  Every row test folds to a constant in the `ALL` half; a partial chunk keeps the tests and the work they
  save. That one change took `T = 2048`, one sequence, from 558 to 516 us.
* **The delta tile sits OUTSIDE the phase union**, at a cost of 16 KB the 228 KB an SM has to give leaves
  free. The open chunk's delta rows come from the record, and while that tile shared storage with the
  phase-1 scratch the copy could not be issued until the `u` chain had finished reading `v` — which put it
  on the critical path, and as a register round trip rather than a `cp.async` at that (a decode step at
  chunk row 40 spent 3,000 cycles on 10 KB). It now rides in the same commit group as `v`, `X`, `P` and
  `S^`.
* **A record laid out for bulk copies.** Every bf16 section of the state record is the byte image of the
  tile that consumes it, so each is one `cp.async.bulk`-shaped copy and a ROW PREFIX of it — which is all
  an open chunk ever holds — is one contiguous range. v and the deltas are row-major in the token index
  here, where sm90's are value-major: with `mma.sync` one orientation serves the u chain, the state chain,
  the output chain and a decode step, and appending a row is one contiguous 256-byte store.
* **S^ read instead of S rounded.** A chunk that nothing will take an fp32 state from — a single
  incomplete chunk staying in its own slot, which is 63 decode steps out of 64 — loads the record's
  **bf16** `S^` image (32 KB per head) instead of its fp32 `S` (64 KB) and never writes either back. The
  prefetch rides in the SECOND of two `cp.async` commit groups: group 1 is k^ and q^, which the l2 norm
  reads immediately, and group 2 is v, the X and P rows and S^ -- about three quarters of the bytes, none
  of it touched until the X solve and the u chain, so its latency hides behind the l2 norm and the KK/KQ
  products. One group, which is what this kernel did first, drains all of it before the first arithmetic;
  a Fable scheduling review caught that the README claimed the overlap the code did not have.
* **Row pruning.** An m16 tile of the token index that holds no row of the call is skipped by every warp;
  a warp whose j-block holds none skips its u and w chains AND their stores, because nothing reads `u` or
  `w` at a row the call does not evaluate; `d` and `d~` are written only for the tiles some chain will read
  (one of four on a decode step); the `KK`/`KQ` blocks were already pruned. That is what keeps a one-row
  call from paying for 64 rows on the same code, and it also speeds up every partial chunk in prefill.
* **The l2 norm deals rows, it does not own them.** Which warp folds a row does not enter the bits
  (placement invariance), so the call's live rows `[r_lo, r_hi)` go round robin — warp `w` takes
  `r_lo + 8 rr + w` — and a warp folds only the rows it was dealt. A full chunk deals every warp eight
  rows, which is the shape this phase always had; a one-row call folds one row instead of folding eight and
  throwing seven away.
* **The dynamic shared-memory opt-in is raised per DEVICE, not once per process.** 190 KB is far above
  the 48 KB default, and a single process-wide flag would leave every device but the first at the default
  and fail the launch -- which is exactly the tensor-parallel case.
* **One CTA per SM -- and the binding wall is the REGISTER FILE, EXCEPT FOR LAUNCH A, WHICH IS NOW TWO.**
  255 registers x 256 threads is 65,280 of the SM's 65,536, so a second CTA of the one-launch kernel cannot
  be resident at ANY shared-memory footprint, and the predicated decode kernel's 240 joins it (240 x 256 x
  2 = 122,880). **Launch A of the prepared mode was the exception and round 5 collected it**: it holds no
  fp32 boundary state, compiles to **98** registers with no spill, and its shared memory is now a
  phase-1-only 112,896-byte layout (`sh_` and `dt_` absent, `u` and `w` overlaid on `L`/`X`/`P`) with the
  carveout asked for explicitly -- **two CTAs per SM, confirmed by
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor` and worth 1.41x on launch A.** The pre-kernel form of
  launch A is 74 registers and the (chunk, key head) pre-kernel itself 79, so both would reach three CTAs
  per SM on the register file; the pre-kernel form is not shipped (it loses) and `gdn_prep_k` runs at 3 CTAs
  per SM on 32 KB of shared memory when it is forced. (At 190 KB of
  228 the shared memory now forbids it too, but that is a consequence of spending the headroom the
  register wall had already made free, not an independent constraint: shrink the shared memory to 114 KB
  and the register file still says one.) The
  register-resident fp32 state is 64 of those 255 per thread and the phase-2 accumulators another 64. The
  190 KB of shared memory is then free to buy the whole chunk on chip, which it does. The measured
  `mma.sync` ceiling is reached by eight warps on one SM (551 TFLOP/s at 1 CTA/SM and at 2 CTAs/SM,
  `test_mma_facts_gpu.py`), so nothing is lost on MMA THROUGHPUT -- but the measured results below show the
  kernel is not throughput bound, and at two warps per sub-partition its scalar and shared-memory phases
  have almost no latency hiding. That is still the central performance finding.
* **The prefill kernels SPILL (280 bytes of stores and 604 of loads at plan 3; 272 / 620 at plan 0; the
  SAVE kernel 292 / 556), and that is the register allocator making the right trade rather than a regression
  to fix -- with a price tag this pass measured.** The 64 registers of fp32 state are live across the whole
  of phase 1 and used by none of it; at 255 registers with both `ALL` instantiations inlined, ptxas parks
  them in local memory for the duration and gives phase 1 the room to schedule. It is a measured win (516
  against 558 us at `T = 2048`), `__noinline__` on `wy_chunk` makes the spilling strictly worse, and the
  decode kernels -- 146 to 150 registers -- still spill nothing. The honest reading is that this kernel wants
  a place to park a register-resident state that is not the register file, which is the TMEM argument, and
  this pass put a number on it: `state in, S^, open d` costs **2,085 cycles on a chunk that reads no state at
  all**, and all it does there is write `S^ = rn(S)` out of a state the allocator has parked in local memory.

### What this pass changed (round 6): a SECOND EVALUATOR for decode, a split launch B, a branch, and a thermal gate
Nothing in the arithmetic moved. The recipe is still `sm100_cpr_v1`, `csrc/recipe.cuh` has a **zero diff**
and `csrc/state.cuh` -- the record format -- has a zero diff for the **fourth** pass running. What moved is
one evaluator, one launch shape, one divergent branch, two held-back fixes and the measurement policy.

**1. THE DECODE STEP IS RECURRENT (`csrc/decode.cu`, new, ~600 lines), and it is the pass.** Row
`j = pos mod 64` evaluated incrementally out of the record's rows `[0, j)` instead of the 64-row chunk kernel
asked for one row -- which is what `gdn_cpr_sm90` has always done and what round 5's own decomposition said
twice (44% of a step "moving the record's prefix in and RE-DERIVING from it"; 65% of it value-independent
work a split would duplicate). About **160 `mma.sync` per (token, head) against the chunk form's ~1,700**, a
tenth of the `ldmatrix`, **72,848 B of shared memory against 194,816 and therefore THREE CTAs per SM against
one**, 146 registers with no spill. The chunk-form decode kernel stays in the build as the before column and
as the bit-identity reference, which is what makes a second evaluator admissible at all.

**2. A LANE-DIVERGENT BRANCH IN AN OPERAND HELPER WAS WORTH MORE THAN EVERY OTHER CHANGE TO THE NEW KERNEL
COMBINED.** `frag_b_cols` built its B fragment behind `if (c != nullptr)`, whose test is lane-divergent, so
ptxas wrapped every call in a `BSSY`/`BSYNC` pair -- between two dependent `mma.sync`, which must reconverge
before they issue. `KK_.j, KQ_.j` measured 1,940 cycles for eight `ldmatrix` and eight dependent MMAs whose
floor is ~200, and did not move with the number of live warps. Branch-free it is ~400; `d_j and the output
seed` went 1,830 -> 441; the in-CTA step 10,223 -> 6,465 cycles; `B = 1` 7.49 -> 5.87 us. **Hoisting the
fragment loads above the chain -- the fix this file would have predicted -- was worth nothing on its own.**

**3. LAUNCH B OF THE PREPARED PREFILL SPLIT ACROSS CTAs ALONG THE VALUE COLUMNS** (the fifth review's top
item). Launch B **528.1 -> 340.5 us two-way** at `T = 8192` one sequence; four-way is 400.4 and therefore
WORSE than two-way, where the review estimated it best. `slab_step` gained one field and one line and the
one-launch kernel's SASS did not move. The rule is two-way while `2 nseq hv` fits one wave.

**4. THE TWO HELD-BACK FIXES ARE SHIPPED.** Launch A's second `ChunkRec` load is hoisted above the
`n < 0` exit test (it was two DEPENDENT round trips, not two independent ones), and `_use_prepared` reads
the LONGEST sequence from `cu_seqlens_cpu` when the host supplies it -- so `[8192] + 100 x [64]`, the worst
shape the prepared mode exists for, is no longer declined on a mean length of 144 tokens. The chunk-count
test is now written as `ceil(L / 64) >= 4`, which is round 5's rule everywhere except a mean length in
[193, 256).

**5. THE MEASUREMENT POLICY GAINED A THERMAL GATE, and it probably explains a hazard this file has carried
for four passes.** `tools/gpu_lease.py` selects on idleness alone; one of this box's seven B200s idles at
63 C against 24-31 C and one was caught serving a lease at 195 MHz of 1,965 with `HwThermalSlowdown` set.
Every row now refuses a device over 45 C or with a thermal bit and carries an NVML witness sampled through
its rotation. See "Measurement policy".

**6. THE BATTERY IS 381 TESTS** (308 in round 5), with the decode-evaluator equality gated at every
open-chunk offset 0 to 63 in addition to the seventy-step stream, the prepared split forms added to all five
prepared relations, and the SEEDED form of the swapped-operand transpose fact added to
`tests/test_mma_facts_gpu.py` -- which the second review asked for and which the recurrent step's `M d` chain
and boundary make load-bearing.

### What this pass changed (round 5): an occupancy, a table, a fusion, a refitted rule, and one settled question
Nothing in the arithmetic moved. The recipe is still `sm100_cpr_v1`, `csrc/recipe.cuh` has a **zero diff**
and `csrc/state.cuh` -- the record format -- has a zero diff for the **third** pass running. What moved is
an occupancy, a prologue, a k-loop, a deployment rule, and the answer to a question two passes had left
open.

**1. LAUNCH A AT TWO CTAs PER SM (gap 0a), and it is the pass's largest change.** A phase-1-only layout of
112,896 B -- `sh_` and `dt_` absent because phase 2 owns them, `u` and `w` overlaid on `L`/`X`/`P` because
their lifetimes do not meet -- plus `cudaSharedmemCarveoutMaxShared`, plus the carry's X and P copy moved
out of `publish` into `wy_chunk`. `wy_chunk` is templated on the shared-memory layout; the one-launch
prefill's SASS did not move. **Launch A 319.9 -> 226.3 us at `T = 8192` one sequence (1.41x)**, 1252.7 ->
877.2 at `T = 32768`, 82.9 -> 60.5 at tp4, 46.9 -> 35.1 at tp8.

**2. A PER-CHUNK-SLOT `ChunkRec` FROM THE PLAN KERNEL**, 32 bytes read as two independent `LDG.E.128`,
replacing launch A's three-deep dependent global prologue `cseq[slot]` -> `slot_in[n]` -> `pos(si, h)` --
the fourth review's item 3. It is inside the 1.41x above and was not measured apart from it.

**3. LAUNCH B'S DELTA AND OUTPUT-SEED CHAINS FUSED INTO ONE k-LOOP (gap 0c, part of it).** Same chains,
same k order, same seeds, one `S^` B fragment instead of two. **-3.4% to -4.2% on launch B**, which is a
quarter of the low end of the fourth review's estimate -- and the SASS says why (the LSU, not the fragment
count, is the binding pipe; see the launch B paragraph above).

**4. THE SELECTION RULE REFITTED FROM 65 MEASURED POINTS, AND THE CTA BOUND DROPPED.** Prepared /
one-launch is now 0.81-1.11 at 128 CTAs, 0.82-1.03 at 256 and 0.89-1.00 at 1024 where round 4 measured
1.07, 1.06 and 1.15, so the crossover left the machine and what is left is a chunk count: **four chunks a
sequence.** Four of the eighteen prefill rows change structure because of it, and they are the packed rows
this package was already winning.

**5. THE (chunk, KEY head) PRE-KERNEL: BUILT, GATED, AND REJECTED ON THE MEASUREMENT (gap 0b).** It does
what it was supposed to -- launch A 226.3 -> 176.1 us and phase 1 as a whole 226.3 -> 224.2 at `T = 8192`,
877.2 -> 839.4 at `T = 32768` -- and **launch B pays 3.7-4.5% for reading `k^`/`q^` out of a second
buffer**, which more than cancels it. It stays in the build as `PLANS["prepared_prekernel"]`. See "Rejected
variants".

**6. GAP 0e IS SETTLED AND THE INSTRUCTION-FETCH CLAIM THIS FILE WITHDREW IN ROUND 3 IS REINSTATED, with
the control the third review specified and neither round 3 nor round 4 ran.** `csrc/core.cu` gained `PAD`:
plan 4 plus **2,568 never-executed SASS instructions (40.1 KB)** behind a runtime guard. It costs
**+22.2% / +22.4% at `B = 1`, +12.6% / +13.5% at `B = 32` and +0.9% at `B = 256`** (two leases), while the
in-kernel `clock64` total does **not move at all** (14,434 against 14,517 cycles at chunk row 9). A bigger
kernel is slower on a cold pass, the effect amortizes over waves, and it is invisible to every cycle
counter inside the kernel. That is the whole account of why the phase-1 execution choices make a decode
step slower while making its own phases cheaper: **plan 7 is 7.4% FEWER in-kernel cycles than plan 4 at
chunk row 9 (13,448 against 14,517) and 3.4-4.6% slower in wall clock at `B = 1`**, then 2.0-2.5% faster at
`B = 32` and 4.6% faster at `B = 256`.

**7. THE DECODE STEP'S UNTIMED PART IS NOW TIMED.** Two `clock64` stamps at the kernel's first and last
instruction (`GDN_STAMP`, timeline slots 22 and 23) resolve the 1.5-3.7 us the fourth review found outside
the twenty-one ticks into **0.65-0.75 us of CTA prologue** (the two-deep `slot_in[n]` -> `pos(si, h)`
chain), **0.08-0.11 us of epilogue**, and the rest -- about **2.3 to 3.6 us** -- launch and drain OUTSIDE
the CTA, which the kernel does not control. See "The decode floor".

### What round 4 changed: a launch structure, an explicit predicate, and two deployment rules
Nothing in the arithmetic moved. The recipe is still `sm100_cpr_v1`, `csrc/recipe.cuh` gained one entry
(`mma_p`, the same contraction under a guard predicate) and lost nothing, and `csrc/state.cuh` -- the
record format -- has a zero diff for the second pass running. What moved is one launch structure and one
instruction encoding.

**1. The PREPARED TWO-LAUNCH PREFILL, `csrc/prepared.cu`.** Design and selection rule above. It is worth
**0.35x to 0.70x of the one-launch kernel on every row it is selected for** and it is what takes
`prefill_tp1_T2048_n1` from 1.80x of the baseline to 0.93x and `prefill_tp8_T32768_n1` from 5.6x to 1.9x.
It is the first thing in four passes to move the single-sequence rows at all, because they were never
limited by anything inside a chunk.

**2. EXPLICIT `@p` PREDICATION of the phase-2 chains** (`slab.cuh::chain_step`, `recipe.cuh::mma_p`,
`tile.cuh::ldsm4_p` / `frag_a_p`), which was item 1 of the third review's ranked list and of "Remaining
gaps". Three things came out of building it, and the first is a correction:

* **The if-conversion flip the third review found HAD ALREADY GONE, and nobody had re-read the SASS.**
  Its finding was that ptxas compiles `if (!ALL && !mneed[m]) continue;` as straight-line predicated code
  at plan 0 (205 instructions, 1 `BRA`) and as a branch per (k-step, tile) at plan 1 (328 with 25). On the
  code as it stands -- after the deal was given runtime tile coordinates, which that same review
  prompted -- `deltas: W S^T chain` is **208 instructions / 1 `BRA` at plan 0 and 209 / 1 at plan 1**. The
  premise of the top roadmap item had expired with the fix that was made for it. Recorded because the
  cost of not checking was a pass's worth of planning: **re-measure the thing an item rests on before
  building the item.**
* **The predication is still worth 3.8% to 6.0% on a decode step, and it is branches rather than
  if-conversion.** Decode kernel totals: `BRA` 157 -> 137, `BSSY`/`BSYNC` 83 -> 67, `outputs: seed chain`
  250 instructions / 5 `BRA` -> 244 / 1, and `deltas: u, d, d~ store` **391 / 20 -> 346 / 4** -- that last
  one because the same pass turned its LANE-DIVERGENT three-way `if / else if / else` (the record's row,
  the absent row, the computed delta) into three computed candidates and a select, which is what the
  third review asked for and the 100 `BRA` it counted. Measured in one rotation at tp1: decode `B = 1`
  **11.63 us at plan 4 against 12.10 at plan 0**, `B = 32` **78.27 against 82.83**, `B = 256` **566.4
  against 588.8**; reproduced to 0.3% in a second lease. In-kernel `clock64` agrees: a step at chunk row 9
  is 14,128 cycles against 14,800 and at row 40 17,097 against 17,797.
* **It costs the decode kernel 146 -> 240 registers and it must NOT be given to the prefill kernel.** With
  the guard an `@p` operand rather than a branch, ptxas hoists all four m16 tiles' `ldmatrix` across the
  whole unrolled eight-step chain instead of one tile's; 240 x 256 threads is 61,440 of 65,536, so at one
  CTA per SM the occupancy does not move and the decode kernels still spill nothing. The PREFILL kernel
  inlines both the `ALL` and the `!ALL` instantiation of `slab_step` under ONE register budget, and
  handing the `!ALL` half the same treatment took its local frame from 160 to 1,416 bytes and its spill
  from 54 `STL` / 122 `LDL` to **276 / 424**. So the predication is behind a `PRED` template parameter
  that is true for the decode kernel alone, and the prefill SASS is unchanged but for the four `BRA` the
  seed-scaling change removed. A prefill runs at most one partial chunk per sequence; a decode step is
  nothing else.

**3. Two deployment rules, both fixed at the call site, both licensed by the same kind of gate.** A
prefill takes the prepared mode when the call's shape says the one-launch grid does not fill the machine,
and a decode step now runs **plan 4** -- the predication, and NEITHER phase-1 execution choice. The
ten-tile deal and the compile-time widths **still cost a decode step 4-5% at `B = 1` and `B = 32`** (12.27
at plan 7 against 11.63 at plan 4; 79.89 against 78.27) while **winning 2.3% at `B = 256`** (553.4 against
566.4), and the rule is not allowed to read the batch size, so plan 4 it is: the two latency-critical
rows win and `B = 256` gives up 2.3%. What remains of the third review's item 2 -- "ship the deal to
decode and the deployment rule disappears" -- **did not happen, and the reason it gave is no longer the
cause.** See "Rejected variants".

### Round 3: three execution changes, no arithmetic change
Nothing in the arithmetic moved and the recipe is still `sm100_cpr_v1` -- `csrc/recipe.cuh` gained paired
forms of five entries and lost nothing, and `csrc/state.cuh`, the record format, has a zero diff. What
moved is execution: two phase-1 choices that `ops.PLANS` names and `csrc/core.cu` SELECTS PER CALL KIND,
and one change that wins on both kinds and is therefore not a plan at all.

* **`DEAL` (bit 0) -- the ten-tile KK / KQ deal.** `X_ji` and `M_ji` are `+0` for `i > j`, so of the
  sixteen (i-block, j-block) tiles of the chunk's two 64 x 64 products only the **ten** with
  `i-block <= j-block` carry anything. Ten tiles over four sub-partitions cannot be balanced better than
  3 / 3 / 2 / 2, and the previous pass's deal -- warp `w` takes j-block `w & 3` and i-blocks
  `32 (w >> 2) ..` -- gave them 2, 2, 4 and 4, so the critical sub-partition did a THIRD more work than it
  had to and two of the twelve tiles it computed were the all-zero (1,0) and (3,2). The new deal pairs
  `w` with `w + 4`: sub-partition 0 takes (0,3) (1,3) + (0,0), 1 takes (2,3) (3,3) + (2,2), 2 takes
  (0,2) (1,2) and 3 takes (0,1) (1,1); warps 6 and 7 have no tile, and their sub-partitions are the
  loaded ones. Which warp evaluates a contraction does not enter its bits.
* **`WIDTHS` (bit 1) -- compile-time phase-1 widths.**
  * The X earlier-block round is **templated on its block**, so `nq = 4 BL`, the round's task count and
    every `c < nq` test are compile-time. It was a runtime `for bl = 1..3` loop, which left SIXTEEN RUNTIME
    PREDICATES BETWEEN DEPENDENT FMAs inside the P sum -- the one shape this kernel may not have, and the
    same mistake that cost the l2 norm 6,800 cycles a pass ago.
  * `P_jm = T16_c CH4_c(L_j., X_.m)` is evaluated as a **streaming group-of-four reduction with the same
    operand pairs**. The adjacent-pairs tree over sixteen chunks pairs, at span 1, (4g, 4g+1) and
    (4g+2, 4g+3); at span 2, (4g, 4g+2); at span 4, (0,4) and (8,12); at span 8, (0,8) -- which is exactly
    `T16 = ((T4_0 (+) T4_1) (+) (T4_2 (+) T4_3))` with
    `T4_g = ((p_4g (+) p_4g+1) (+) (p_4g+2 (+) p_4g+3))`. Every `fadd` therefore has the IDENTICAL TWO
    ADDENDS it had before, so the sum is bit for bit the same, while the live set drops from sixteen
    partials by four columns (64 registers) to one group's four by four plus two folded pairs, and group
    `g + 1`'s four `LDS.128` issue while group `g` folds. Groups at or past `BL` have all four chunk
    partials `+0`, so their `T4` is `+0` by the zero-extension argument and is written as the constant
    rather than evaluated; the tree's leaves are unchanged. The `-X_bb P` step gets the same regrouping,
    and it IS `x_block` -- four columns at a time off one `LDS.128` per P row, where `pc[4][16]` was 64
    more registers.
  * `static_tasks<N>` gives the k^ / q^ / v copy loops, the S^ prefetch and the `xu` / `xw` loop
    **compile-time trip counts** (1,024 or 512 tasks over 256 threads, so four or two). A runtime bound
    between two iterations is what stopped ptxas issuing the second iteration's independent shared loads
    beside the first's.

* **The third change is NOT a plan, because it wins everywhere: PAIRED bf16 NARROWING.** The kernel was
  doing about **930 scalar `F2F.BF16.F32` per thread per chunk** -- every `rn()` one element at a time, with
  nvcc pattern-matching the packed form just 37 times. Narrowings share the SM's quarter-rate XU unit with
  `expf`'s `MUFU.EX2`, so at 16 results a clock an SM a warp-wide narrowing occupies its sub-partition's XU
  for eight cycles, and with two warps per sub-partition that is a FLOOR of 512 cycles for `xu, xw`, 1,024
  for `u, w`, 1,024 for the S^ rounding, 1,024 for the delta store and 1,536 for the l2 norm -- against
  1,096 / 1,459 / 2,085 / 1,318 / 3,404 measured. **That is the timeline's recurring "sixty warp
  instructions taking 1,200 cycles" pattern, phase by phase**, and the two previous readings of those
  phases (dependent-load latency, then `__frsqrt_rn`) were both looking at the wrong pipe. The third Fable
  review found it in the SASS.
  `recipe.cuh::rn2` is `cvt.rn.bf16x2.f32` (SASS `F2FP.BF16.F32.PACK_AB`), and the paired entry forms
  beside it -- `m_entry2`, `xu_entry2`, `xw_entry2`, `delta_entry2`, `dtilde_entry2`, `rn_pair`,
  `norm_pair` -- are where the kernel reads them, because **this file is the numerical contract and every
  quantity is evaluated through a definition in it**. The kernel now holds **0 `F2F` and 437 `F2FP`**, and
  the spill went from 280 bytes of stores / 604 of loads to **108 / 212** (the spill was the l2 norm's own
  `x[8][4]` and its `rn()` sites thrashing, which is the third review's answer to a question two reviews
  had left open).
  **It is applied unconditionally rather than behind a plan, because the equality it rests on is PROVED
  rather than sampled.** `cvt.rn.bf16x2.f32` is elementwise, so sweeping every one of the **2^32 float bit
  patterns** through one half is exhaustive for every pair -- there is no cross-element interaction to
  miss -- and `tests/test_mma_facts_gpu.py::test_the_paired_bf16_narrowing_is_the_scalar_one` does exactly
  that. Zero disagreements over the whole space, run once in full and every battery run at 2^26 strided
  plus the tie / overflow / denormal / NaN exponents at full density.
  **One hazard it cost eight reference relations to find**, and it is recorded on `m_entry2`: the pair
  makes both halves UNCONDITIONAL, so the mask that used to be a ternary around `m_entry` has to move
  INSIDE the multiply. `dec = e(G_j - G_i)` overflows to `+inf` for `i > j`, and `0.0f * inf` is NaN where
  the element-wise form wrote `0x0000`. The element-wise form was safe by accident -- a ternary evaluates
  only the branch it takes.

**The selection rule, and why there is one.** A prefill runs `DEAL | WIDTHS` (plan 3); a decode step runs
NEITHER (plan 0). Both choices make a decode step's own phases cheaper -- the deal takes `KK/KQ -> L, M`
from 2,203 to 566 cycles at chunk row 9, a 74% cut, because at that row only one tile is live and the old
deal put two m16 tiles on one warp -- and **both still make the step slower**: 11.98 us at plan 0 against
12.26 at plan 1 and 12.46 at plan 3, all three in one rotation.

**What the cause is NOT.** This README claimed, on the strength of a 94.5 -> 134.0 KB SASS measurement,
that a third more code is a third more instruction fetch on a kernel that makes ONE cold pass. **That claim
is withdrawn.** The third Fable review read the per-phase static counts and found that the deal changes
exactly two regions it has nothing to do with: `deltas: W S^T chain` goes from 205 instructions with 1 `BRA`
to 328 with **25**, and `outputs: seed chain` from 244 to 300, while every other region is identical within
sixteen instructions. In plan 0 that chain is straight-line predicated code -- `LDSM  @!P3 LDSM  @!P3 HMMA
HMMA` with hoisted addresses; in plan 1 **ptxas turns the same `if (!ALL && !mneed[m]) continue;` into a
branch per (k-step, tile)** with the address rematerialized inside each block. That is this file's own
catastrophe -- a runtime predicate between two dependent MMAs -- produced by an if-conversion heuristic
flipping under a different control-flow graph, not by the source. The decode timeline says the same thing
and had been misread: at row 9 the three phase-2 intervals grew by +454, +231 and +222 while `KK/KQ` fell
by 1,637.

Two things followed. The deal was rebuilt with **runtime tile coordinates and `NMT` alone as a template
parameter** -- two instantiations instead of six, decode SASS 126.0 -> 90.6 KB -- which took plan 1's decode
penalty from 12% to 2.3%. And the real fix, which is **not built**: explicit `@p` predication on the phase-2
chains through inline PTX, so ptxas cannot if-convert them the wrong way. Until that exists the rule stands,
and it is legitimate for one reason only: **the bits do not move.** `tests/test_identity_gpu.py` gates plans
0, 1 and 3 bit-identical on 36 prefill shapes across four geometries and on a 70-step decode stream
including its record, and a call is a prefill or a decode at its call site, so the rule is not
request-varying.

### Phases of a chunk
1. **`csrc/chunk.cuh`** — everything that does not depend on the boundary state, by all eight warps: the
   rows into shared memory (old rows from the record, this call's tokens from global, absent rows
   zero-filled by the same instruction, and the open chunk's delta rows prefetched for phase 2),
   `k^`/`q^` (FOLD32, the live rows dealt round robin), the gates and `G`, `KK`/`KQ` by `mma.sync` into `L`
   and `M`, the blocked `X = (I + L)^-1` solve in fp32, `xu`/`xw`, and `u`/`w` as two passes of 64x128
   chains, each stopped at its j-block's own i-block.
   Phase 1 is where the two selectable execution choices live (`DEAL`, `WIDTHS`); phase 2 has none.
2. **`csrc/slab.cuh`** — per WARP, for its sixteen value columns and all sixty-four token rows: `S^`, the
   deltas `D^T = W S^T`, `d~`, the boundary state `S^T += k^T d~`, the outputs
   `o^T = M d + q^ S^T e(G)`, the trainer saves, and the record. No CTA barrier.

The phase-1 scratch and the phase-2 `d~` tile overlay each other; `k^`, `q^`, `M`, `w`, `u`, `S^`, `d` and
the gates bridge the two, `d` having been moved out of the union so the record's rows can be prefetched.

**The two phases are the two launches of the prepared mode, and the bridge between them is the hand-off.**
What bridges phase 1 and phase 2 inside the one-launch kernel is exactly what launch A publishes and
launch B loads: `k^`, `q^`, `M`, `w`, `u` and the gate vectors `gam` and `lam`. (`S^` and the delta rows
come from the record in both modes, and `d~` and the outputs live in the slab region either way.) That
the bridge is 72 KB of tile images and nothing else is why the split is an execution change: the two
launches exchange the same bytes the one CTA would have left in its own shared memory.

## Measured results

Everything below is **this pass, the fifth**. In one line: **launch A at two CTAs per SM, its three-deep
prologue replaced by a plan-kernel table, launch B's delta and seed chains fused, the selection rule
refitted from 65 points with its CTA bound dropped, one variant built and rejected on the measurement, and
the instruction-fetch question settled with the control -- no arithmetic change.**

The pass's per-kernel effects, each measured with its own before in the same rotation: **launch A 1.41x**
(319.9 -> 226.3 us at `T = 8192` one sequence), **launch B 1.035x to 1.044x** (the fused chains), and on the
four prefill rows whose structure the refitted rule changes, the whole of the prepared mode's advantage
where round 4 ran the one-launch kernel. Nothing in the recipe moved; `csrc/recipe.cuh` and `csrc/state.cuh`
both have a **zero diff**.

The battery is **308 tests, all passing** (302 in round 4, 218 in round 3). Round 5 added five relations and
widened five: `tests/test_composition_gpu.py::test_launch_a_of_the_prepared_mode_is_two_ctas_per_sm` asserts
the 112,896-byte layout and `cudaOccupancyMaxActiveBlocksPerMultiprocessor == 2` against the hardware, and
every one of the five prepared relations now runs **four forms of phase 1** rather than one -- the shipped
two-CTA launch A, the round-4 launch A, the (chunk, key head) pre-kernel and the unfused launch B -- which
is what says that a shared-memory layout, a scalar's provenance, a k-loop's shape and a CTA's occupancy do
not enter the arithmetic. Four more close the coverage hole the fifth review found -- the prepared mode
gated at the chunk counts it actually ships at (64 and 128 a sequence, where every earlier relation stopped
at five), at a sequence count the refitted rule no longer bounds (320, with empty lanes first, middle and
last), out of a 0xFF-poisoned WORKSPACE rather than only a poisoned record, and with `pos` compared ACROSS
HEADS, which is the invariant `ChunkRec` rests on and which nothing checked.

Round 4's own 84 additions, which are still in, were the licence for the split and one hardware fact the
split made load-bearing:

* the prepared mode against the one-launch kernel on **36 prefill shapes across four geometries**, on a
  **stateful pack at every open-chunk offset from 0 to 63** (35 cases) with its record compared byte for
  byte, across a **slot move with a NULL lane**, and on a **70-step decode stream taken off a prepared
  prefill's record** in four geometries;
* the claim-(d) composition shapes the selection rule DECLINES -- a fork off one input slot, empty
  sequences, a stateful `T = 0` pack, a 0xFF-poisoned pool -- **forced through the prepared mode**, which
  is the hole the fourth Fable review found (the rule needs `T >= 128 nseq`, and every claim-(d) test is
  shorter than that);
* **`::test_a_nonfinite_a_row_reaches_only_its_own_output_row`**: NaN, +Inf and -Inf in A rows 0, 7 and
  15 at K = 64 and 128, with the other fifteen output rows compared bitwise. The load pruning always
  relied on "a discarded accumulator element does not have to be finite"; the prepared mode makes the
  stronger form load-bearing, because launch A's stale `q^` rows are a previous CTA's fp32 `X`/`L`
  scratch read as bf16 and are ROUTINELY NaN where the one-launch kernel's stale rows are finite. It was
  asserted in `chunk.cuh` and measured nowhere until now;
* the two new decode plans folded into the existing execution-plan relation (0 / 1 / 3 / 4 / 7).

`csrc/recipe.cuh` -- the file that IS the numerical contract -- gained ONE entry, `mma_p`: the same
`mma.sync` under a guard predicate, which is execution and not arithmetic because a step that runs is the
recipe's step and a step that does not run is one the caller has already established contributes nothing.
`csrc/state.cuh`, the record format, has a **zero diff for the second pass running**.

**Round 3's one-line summary, for the record**: three execution changes, no arithmetic change, a steady
chunk 14.2% cheaper (27,696 -> 23,758 cycles) and five rows at or under the baseline. The ten-tile KK/KQ
deal, the compile-time phase-1 widths and -- worth more than both together -- the paired bf16 narrowing.
Those are all still in, and this pass measures against them.

### What the machine says about the identity (`tests/test_mma_facts_gpu.py`, 51 tests, all pass on a B200)

| Quantity | Value | Where |
|---|---|---|
| `mma.sync m16n8k16` bf16 issue-rate ceiling | **551 TFLOP/s** (148 and 296 CTAs, unroll 4 / 8 / 16 all within 1%) | `::test_issue_rate_ceiling_is_recorded` |
| cuBLAS bf16 ceiling (the tcgen05 path), same device and lease | **1111 / 1623 / 1721 TFLOP/s** at `4096^3` / `8192^3` / `16384^3` | same |
| every invariance the identity rests on | holds, K = 64 and 128, ordinary and wide-exponent operands | the other 50 tests |
| **a NON-FINITE A row reaches only its own output row** | holds for NaN, +Inf and -Inf, rows 0 / 7 / 15, K = 64 and 128 | `::test_a_nonfinite_a_row_reaches_only_its_own_output_row` (round 4) |

### What the kernel costs to build

| | value |
|---|---|
| dynamic shared memory per CTA, **the RECURRENT decode step** | **72,848 B (71.1 KB) -> THREE CTAs per SM** (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`, with the carveout asked for); 128 threads |
| dynamic shared memory per CTA, one-launch prefill and the CHUNK-FORM decode | 194,816 B (190.25 KB) -> one CTA per SM (227 KB is the opt-in maximum) |
| dynamic shared memory per CTA, **launch A** | **112,896 B (110.25 KB) -> TWO CTAs per SM** (`sh_` and `dt_` absent, `u` and `w` overlaid on `L`/`X`/`P`, `cudaSharedmemCarveoutMaxShared`); round 4's was 194,816 |
| dynamic shared memory per CTA, launch B / the (chunk, key head) pre-kernel | 215,040 B (210 KB): the hand-off DOUBLE-BUFFERED plus `S^`, the deltas and the slab / 32,768 B |
| hand-off per (chunk, value head), full / SHORT (pre-kernel form) | 74,240 B / 41,472 B; the (chunk, key head) hand-off is 65,536 B |
| carry per (sequence, value head) / chunk table per chunk slot | 20,992 B / 32 B (`ChunkRec`, read as two `LDG.E.128`) |
| kernels | **32**, from `cuobjdump -res-usage` less the four `cub::EmptyKernel` copies (one per translation unit): prefill x {plan 0, 1, 3}, prefill+SAVE x {plan 3}, CHUNK-FORM decode x {plan 0, 1, 3, 4, 7} plus {plan 4 PADDED} (the instruction-fetch control), **the RECURRENT decode x {R = 1, 2, 4, 8}**, the trainer `chunk_base` kernel; launch A x {plan 0, 1, 3} x {round-4 form, two-CTA form} plus {plan 3, pre-kernel form}, **launch B x {unsplit, two-way, four-way} x {fused} plus {pre-kernel} x {fused, unfused}**, the (chunk, key head) pre-kernel, the chunk-table kernel |
| registers / local frame, prefill plan 3 / 1 / 0 / +SAVE | 255 / 255 / 255 / 255, frame 104 / 64 / 56 / 112 B, spilling 32 / 22 / 21 / 49 `STL` and 66 / 52 / 46 / 73 `LDL` |
| registers, **the recurrent decode step** at R = 1 / 2 / 4 / 8 | **146 / 110 / 110 / 112**, no spill; 3 CTAs/SM needs <= 170 at 128 threads and it is inside that |
| SASS, the recurrent decode step at R = 1 / 2 / 4 / 8 | 4,096 / 3,960 / 3,880 / 3,832 instructions = 64.0 / 61.9 / 60.6 / 59.9 KB, against the chunk-form decode plan 4's 5,440 = 85.0 KB |
| registers, CHUNK-FORM decode plan 0 / 1 / 3 / 4 / 7 / 4-PADDED | 146 / 146 / 142 / **242** / 240 / 240, **no spill on any of them** |
| registers, **launch A** plan 3, two-CTA / round-4 / pre-kernel form | **98** / 94 / **74**, no spill (it holds no fp32 boundary state); plan 1 and 0 are 120 and 122 |
| registers, launch B unfused / FUSED, and with the pre-kernel | 245 / **246** / 244 and 247, no spill |
| registers, the (chunk, key head) pre-kernel / the chunk-table kernel | 79 / 32, no spill |
| SASS, prefill plan 0 / 1 / 3 / +SAVE | 14,664 / 15,336 / 16,728 / 17,528 instructions = 229.1 / 239.6 / 261.4 / 273.9 KB |
| SASS, decode plan 0 / 1 / 3 / 4 / 7 | 5,480 / 5,808 / 6,424 / **5,440** / 6,376 = 85.6 / 90.8 / 100.4 / **85.0** / 99.6 KB |
| SASS, **decode plan 4 PADDED** | **8,008 = 125.1 KB**, i.e. +2,568 never-executed instructions (+40.1 KB) over plan 4 |
| SASS, launch A plan 3 two-CTA / round-4 / pre-kernel form | 12,080 / 12,080 / 6,824 instructions = 188.8 / 188.8 / 106.6 KB |
| SASS, launch B fused / unfused; the pre-kernel; the chunk table | 4,240 / 4,288; 4,328; 1,232 instructions = 66.2 / 67.0; 67.6; 19.2 KB |
| branches, decode plan 0 / 4 | 154 `BRA` and 84 `BSSY` / **138 and 68** |
| bf16 narrowings, prefill plan 3 / decode plan 4 / launch B | 437 / 164 / 229 `F2FP.BF16.F32.PACK_AB` and **zero** scalar `F2F.BF16.F32` anywhere (about 930 scalar ones two passes ago) |
| matrix pipe, launch B (fused, both `ALL` instantiations) | 424 `HMMA`, 256 `LDSM`, 56 `STSM` -- halve for one chunk: ~212 MMAs and ~128 `ldmatrix` a warp |
| state record per (slot, value head) | 168,704 B, the sm90 size and section set, **a zero diff for the third pass running** |

Twenty-four kernels is the price of measuring a before against an after IN ONE PROCESS (the
rotation-membership finding of round 3), of letting the two call kinds pick different plans, of the second
launch structure, and now of keeping **three rejected variants re-measurable in the shipped rotation** --
the round-4 launch A, the (chunk, key head) pre-kernel and the unfused launch B. Compile is about a minute
of `nvcc` on this box with the three files in parallel.

**The interesting numbers in this table are launch A's 98 registers against 112,896 bytes.** Round 4's entry
here read "launch A's 106 registers are the interesting number... the ONLY thing keeping it at one CTA per
SM is that it runs on the one-launch kernel's 194,816-byte `Smem`", and that is what round 5 collected: the
layout is phase-1-only, `u` and `w` overlay `L`/`X`/`P`, the carveout is asked for explicitly, and
`cudaOccupancyMaxActiveBlocksPerMultiprocessor` returns **2**. Two CTAs would need 128 registers each and
launch A uses 98; the pre-kernel form uses 74 and the pre-kernel itself 79, so both would reach THREE on the
register file and are held at two (or, for `gdn_prep_k` on 32 KB, three) by shared memory.

**And one number is a warning.** The decode kernels' 242 / 240 registers still forbid two CTAs per SM at
any footprint (240 x 256 x 2 = 122,880 of 65,536), and round 4 measured what capping them costs: 27%, 43%
and 49% slower at `B = 1 / 32 / 256`. The decode-occupancy route stays closed.

### Performance, round 6 (measured this pass): the production bar is met on every RL row that has a baseline

**Method.** `benchmark.py --drive --engine cupti`, providers `ours,ours_round5,fla` in ONE interleaved rotation,
`--iters 10 --warmup 25 --repeat 2`, one row per `tools/gpu_lease.py` lease, two runs inside it, accepted when the
runs agree on `ours/fla` within 4% and on `ours_round5/ours` within 3%, no thermal bit, busy clock >= 60% of
1,965 MHz, and (new this pass, below) the device at or under 45 C at every sample. Raw rows, every sample and
breakdown: `results_sm100_v7.json` (27-row table) and `results_sm100_v7_rl.json` (RL-batch table; the two share
`prefill_*_T8192_n8` and `prefill_*_T32768_n32`). `r5/ours` is `ours_round5 / ours`; `ours/fla` is by kernel-time sum.
`decode_tp1_B2048` has no baseline (FLA's grid z-dimension would be 65,536 > 65,535), so it ran with `ours,ours_round5`
only and the bar is not evaluable there.

**27-row table (comparable to round 5's).**

| row | round5 us | ours us | fla us | r5/ours | ours/fla | kernels | GPU/witness |
| decode_tp1_B1 | 11.6 | 5.8 | 1.583 | 2.00 | 3.669 | 1 | e56ad157-72b3 T26C clk1.00 |
| decode_tp1_B32 | 81.6 | 32.1 | 26.48 | 2.54 | 1.211 | 1 | feda1f0f-e1ab T27C clk1.00 |
| decode_tp1_B256 | 577.6 | 158.7 | 214.56 | 3.64 | 0.740 | 1 | feda1f0f-e1ab T28C clk1.00 |
| prefill_tp1_T2048_n1 | 196.8 | 149.2 | 238.351 | 1.32 | 0.626 | 3 | feda1f0f-e1ab T40C clk1.00 |
| prefill_tp1_T8192_n1 | 754.2 | 561.5 | 785.307 | 1.34 | 0.715 | 3 | 51c31609-c1ae T43C clk1.00 |
| prefill_tp1_T32768_n1 | 2982.3 | 2203.3 | 2950.955 | 1.35 | 0.747 | 3 | feda1f0f-e1ab T43C clk1.00 |
| prefill_tp1_T2048_n2 | 131.1 | 108.3 | 221.104 | 1.21 | 0.490 | 3 | 51c31609-c1ae T45C clk1.00 |
| prefill_tp1_T8192_n8 | 362.7 | 363.0 | 691.039 | 1.00 | 0.525 | 3 | feda1f0f-e1ab T43C clk1.00 |
| prefill_tp1_T32768_n32 | 1335.6 | 1336.0 | 2495.582 | 1.00 | 0.535 | 3 | feda1f0f-e1ab T44C clk1.00 |
| decode_tp4_B1 | 11.3 | 5.8 | 1.776 | 1.96 | 3.243 | 1 | ef5a8300-fa8a T24C clk1.00 |
| decode_tp4_B32 | 22.2 | 7.9 | 8.192 | 2.81 | 0.963 | 1 | 51c31609-c1ae T33C clk1.00 |
| decode_tp4_B256 | 154.0 | 52.6 | 53.536 | 2.93 | 0.983 | 1 | 51c31609-c1ae T38C clk1.00 |
| prefill_tp4_T2048_n1 | 153.1 | 105.0 | 139.197 | 1.46 | 0.754 | 3 | 51c31609-c1ae T38C clk1.00 |
| prefill_tp4_T8192_n1 | 593.1 | 397.1 | 398.977 | 1.49 | 0.995 | 3 | feda1f0f-e1ab T38C clk1.00 |
| prefill_tp4_T32768_n1 | 2342.7 | 1559.3 | 1423.887 | 1.50 | 1.095 | 3 | feda1f0f-e1ab T43C clk1.00 |
| prefill_tp4_T2048_n2 | 88.1 | 64.3 | 112.27 | 1.37 | 0.573 | 3 | 51c31609-c1ae T35C clk1.00 |
| prefill_tp4_T8192_n8 | 130.9 | 108.0 | 221.887 | 1.21 | 0.487 | 3 | 51c31609-c1ae T41C clk1.00 |
| prefill_tp4_T32768_n32 | 365.5 | 366.0 | 693.311 | 1.00 | 0.528 | 3 | feda1f0f-e1ab T44C clk1.00 |
| decode_tp8_B1 | 11.6 | 5.8 | 1.76 | 2.01 | 3.273 | 1 | ef5a8300-fa8a T25C clk1.00 |
| decode_tp8_B32 | 11.5 | 6.8 | 5.216 | 1.69 | 1.307 | 1 | e56ad157-72b3 T34C clk1.00 |
| decode_tp8_B256 | 82.4 | 32.1 | 27.953 | 2.57 | 1.148 | 1 | ef5a8300-fa8a T26C clk1.00 |
| prefill_tp8_T2048_n1 | 147.4 | 99.0 | 124.333 | 1.49 | 0.796 | 3 | 51c31609-c1ae T38C clk1.00 |
| prefill_tp8_T8192_n1 | 568.5 | 372.4 | 328.846 | 1.53 | 1.132 | 3 | 51c31609-c1ae T38C clk1.00 |
| prefill_tp8_T32768_n1 | 2233.4 | 1447.3 | 1149.772 | 1.54 | 1.259 | 3 | ef5a8300-fa8a T36C clk1.00 |
| prefill_tp8_T2048_n2 | 81.9 | 58.3 | 100.206 | 1.41 | 0.581 | 3 | feda1f0f-e1ab T35C clk1.00 |
| prefill_tp8_T8192_n8 | 105.1 | 82.2 | 140.944 | 1.28 | 0.583 | 3 | 51c31609-c1ae T39C clk1.00 |
| prefill_tp8_T32768_n32 | 189.2 | 189.6 | 371.502 | 1.00 | 0.510 | 3 | feda1f0f-e1ab T41C clk1.00 |

**RL-batch table (the bar: `ours/fla <= 1.00`; a row in (1.00, 1.10] FAILS too).**

| row | round5 us | ours us | fla us | r5/ours | ours/fla | kernels | GPU/witness | bar |
| decode_tp1_B512 | 1141.8 | 297.5 | 430.061 | 3.84 | 0.692 | 1 | ef5a8300-fa8a T26C clk1.00 | PASS |
| decode_tp1_B1024 | 2276.1 | 579.4 | 860.893 | 3.93 | 0.673 | 1 | e56ad157-72b3 T38C clk1.00 | PASS |
| decode_tp1_B2048 | 4534.5 | 1135.5 | n/a | 3.99 | n/a | 1 | ef5a8300-fa8a T26C clk1.00 | N/A (no FLA) |
| prefill_tp1_T4096_n8 | 189.3 | 189.9 | 378.142 | 1.00 | 0.502 | 3 | feda1f0f-e1ab T41C clk1.00 | PASS |
| prefill_tp1_T4096_n64 | 178.6 | 183.5 | 407.326 | 0.97 | 0.450 | 1 | feda1f0f-e1ab T41C clk1.00 | PASS |
| prefill_tp1_T8192_n8 | 362.7 | 363.0 | 691.039 | 1.00 | 0.525 | 3 | feda1f0f-e1ab T43C clk1.00 | PASS |
| prefill_tp1_T8192_n64 | 363.8 | 368.8 | 705.114 | 0.99 | 0.523 | 1 | 51c31609-c1ae T41C clk1.00 | PASS |
| prefill_tp1_T16384_n8 | 710.7 | 710.9 | 1307.816 | 1.00 | 0.544 | 3 | 51c31609-c1ae T43C clk1.00 | PASS |
| prefill_tp1_T16384_n64 | 679.8 | 680.0 | 1305.119 | 1.00 | 0.521 | 3 | feda1f0f-e1ab T42C clk1.00 | PASS |
| prefill_tp1_T32768_n8 | 1400.7 | 1401.5 | 2543.885 | 1.00 | 0.551 | 3 | feda1f0f-e1ab T44C clk1.00 | PASS |
| prefill_tp1_T32768_n64 | 1337.5 | 1338.0 | 2513.883 | 1.00 | 0.532 | 3 | feda1f0f-e1ab T44C clk1.00 | PASS |
| prefill_tp1_T32768_n32 | 1335.6 | 1336.0 | 2495.582 | 1.00 | 0.535 | 3 | feda1f0f-e1ab T44C clk1.00 | PASS |
| decode_tp4_B512 | 295.6 | 88.1 | 107.904 | 3.36 | 0.816 | 1 | feda1f0f-e1ab T29C clk1.00 | PASS |
| decode_tp4_B1024 | 582.0 | 158.9 | 214.928 | 3.66 | 0.739 | 1 | feda1f0f-e1ab T28C clk1.00 | PASS |
| decode_tp4_B2048 | 1152.6 | 300.1 | 431.631 | 3.84 | 0.695 | 1 | 087b0f09-0d22 T27C clk1.00 | PASS |
| prefill_tp4_T4096_n8 | 72.2 | 62.0 | 137.312 | 1.16 | 0.452 | 3 | feda1f0f-e1ab T37C clk1.00 | PASS |
| prefill_tp4_T4096_n64 | 52.8 | 58.4 | 141.646 | 0.90 | 0.412 | 1 | 51c31609-c1ae T38C clk1.00 | PASS |
| prefill_tp4_T8192_n8 | 130.9 | 108.0 | 221.887 | 1.21 | 0.487 | 3 | 51c31609-c1ae T41C clk1.00 | PASS |
| prefill_tp4_T8192_n64 | 106.2 | 112.2 | 223.374 | 0.95 | 0.502 | 1 | 51c31609-c1ae T41C clk1.00 | PASS |
| prefill_tp4_T16384_n8 | 251.3 | 204.5 | 389.199 | 1.23 | 0.525 | 3 | 087b0f09-0d22 T40C clk1.00 | PASS |
| prefill_tp4_T16384_n64 | 190.7 | 191.1 | 380.894 | 1.00 | 0.502 | 3 | feda1f0f-e1ab T41C clk1.00 | PASS |
| prefill_tp4_T32768_n8 | 492.8 | 398.1 | 724.513 | 1.24 | 0.549 | 3 | feda1f0f-e1ab T44C clk1.00 | PASS |
| prefill_tp4_T32768_n64 | 364.7 | 364.9 | 692.541 | 1.00 | 0.527 | 3 | 51c31609-c1ae T45C clk1.00 | PASS |
| prefill_tp4_T32768_n32 | 365.5 | 366.0 | 693.311 | 1.00 | 0.528 | 3 | feda1f0f-e1ab T44C clk1.00 | PASS |
| decode_tp8_B512 | 153.3 | 52.5 | 53.728 | 2.92 | 0.978 | 1 | e56ad157-72b3 T35C clk1.00 | PASS |
| decode_tp8_B1024 | 295.4 | 87.8 | 107.743 | 3.36 | 0.815 | 1 | e56ad157-72b3 T34C clk1.00 | PASS |
| decode_tp8_B2048 | 581.5 | 158.7 | 216.543 | 3.66 | 0.733 | 1 | 51c31609-c1ae T30C clk1.00 | PASS |
| prefill_tp8_T4096_n8 | 55.7 | 44.3 | 100.88 | 1.26 | 0.439 | 3 | feda1f0f-e1ab T35C clk1.00 | PASS |
| prefill_tp8_T4096_n64 | 27.2 | 31.7 | 99.697 | 0.86 | 0.318 | 1 | feda1f0f-e1ab T35C clk1.00 | PASS |
| prefill_tp8_T8192_n8 | 105.1 | 82.2 | 140.944 | 1.28 | 0.583 | 3 | 51c31609-c1ae T39C clk1.00 | PASS |
| prefill_tp8_T8192_n64 | 55.1 | 60.7 | 133.149 | 0.91 | 0.456 | 1 | feda1f0f-e1ab T39C clk1.00 | PASS |
| prefill_tp8_T16384_n8 | 197.5 | 150.3 | 236.528 | 1.31 | 0.635 | 3 | 51c31609-c1ae T40C clk1.00 | PASS |
| prefill_tp8_T16384_n64 | 100.1 | 100.6 | 215.869 | 0.99 | 0.466 | 3 | 51c31609-c1ae T41C clk1.00 | PASS |
| prefill_tp8_T32768_n8 | 384.7 | 288.7 | 422.209 | 1.33 | 0.684 | 3 | feda1f0f-e1ab T42C clk1.00 | PASS |
| prefill_tp8_T32768_n64 | 191.0 | 191.4 | 374.462 | 1.00 | 0.511 | 3 | 51c31609-c1ae T43C clk1.00 | PASS |
| prefill_tp8_T32768_n32 | 189.2 | 189.6 | 371.502 | 1.00 | 0.510 | 3 | feda1f0f-e1ab T41C clk1.00 | PASS |

**Reading it.** Every RL row with a baseline passes: the worst is `decode_tp8_B512` at 0.978 (a 2% margin, inside the 4%
acceptance band, so read it as parity), then `decode_tp4_B512` 0.816 and `decode_tp8_B1024` 0.815. Large-batch decode is
2.9-3.9x faster than round 5's chunk form and 0.67-0.74x of FLA at tp1/tp4. The legacy rows still above 1.00 are the
small-batch decodes (B=1 is 3.2-3.7x, B=32 0.96-1.31x, `decode_tp8_B256` 1.15x) and three single-sequence prefills
(`tp4_T32768_n1` 1.095, `tp8_T8192_n1` 1.132, `tp8_T32768_n1` 1.259); none is an RL row.
**An anomaly this pass did not resolve:** on the 1-kernel n=64 rows (`tp8_T4096_n64` 0.86, `tp4_T4096_n64` 0.90,
`tp8_T8192_n64` 0.91, `tp4_T8192_n64` 0.95) `ours_round5 / ours` is below 1 although both providers run the same
one-launch kernel at plan 3; it is 17% on a 32 us row and shrinks with duration, so it is most likely a rotation-position
or launch-gap effect on very short rows, but it was not isolated.

**Measurement-policy fixes made this pass (benchmark.py only, no kernel).** (1) `ClockWitness.wait_until_ready` required
90% of the maximum SM clock before the first warmup, which an idle B200 (120 MHz, `GpuIdle`) can never meet, so every row
waited 180 s and then measured anyway; pre-flight is now temperature and thermal bits only, as this README's policy says.
(2) The gate only reported: two rows were accepted on `GPU-e8754e6d` at 66 C. A device over `--max-temp-c` now exits 75
before the row starts and `accepted` also requires `temp_c_max <= --max-temp-c`; the hot rows were discarded and retaken.
(3) `enumerate_rows` gained `prefill_*_T2048_n2`, the one legacy row the RL sweep does not generate.

### The decode step after round 6, re-measured (`clock64` ticks of CTA 0, tp1 16/32, B = 1, R = 2, SM clock 1,965 MHz)

Median of 20 fresh-pool steps per row (a prefill of j tokens opens the chunk, then one decode step with `timeline=`).
Cycles, microseconds in brackets.

| interval | row 0 | row 9 | row 40 | row 63 | class |
|---|---|---|---|---|---|
| CTA prologue | 1856 (0.94) | 1792 (0.91) | 1824 (0.93) | 1788 (0.91) | D |
| issue row loads | 496 (0.25) | 1284 (0.65) | 1368 (0.70) | 1516 (0.77) | B |
| k^_j, q^_j, gate, wait | 418 (0.21) | 418 (0.21) | 418 (0.21) | 418 (0.21) | A+B |
| KK_.j, KQ_.j | 426 (0.22) | 389 (0.20) | 408 (0.21) | 556 (0.28) | A |
| L_j., M_j., decays | 229 (0.12) | 229 (0.12) | 229 (0.12) | 230 (0.12) | A |
| X_j. (P, blocks), xu, xw | 646 (0.33) | 702 (0.36) | 889 (0.45) | 1134 (0.58) | A |
| record: key side | 413 (0.21) | 413 (0.21) | 577 (0.29) | 164 (0.08) | C |
| w_j, u_j | 315 (0.16) | 320 (0.16) | 474 (0.24) | 697 (0.35) | A |
| d_j and the output seed | 424 (0.22) | 424 (0.22) | 440 (0.22) | 445 (0.23) | A |
| o_j and the output out | 245 (0.12) | 245 (0.12) | 291 (0.15) | 345 (0.18) | A |
| record: value side | 255 (0.13) | 254 (0.13) | 254 (0.13) | 63 (0.03) | C |
| boundary / state move | 102 (0.05) | 102 (0.05) | 102 (0.05) | 4573 (2.33) | A |
| **whole CTA** | **5825 (2.96)** | **6578 (3.35)** | **7287 (3.71)** | **11953 (6.08)** | |

Four classes at row 9: **A** recipe arithmetic (KK/KQ, L/M, X, w/u, d, o, boundary test) 2,411 cycles (1.23 us, 37%);
**A+B** l2 norm / gate / wait 418 (0.21 us, 6%); **B** prefix in 1,284 (0.65 us, 20%); **C** record out 667 (0.34 us, 10%);
**D** prologue 1,792 (0.91 us, 27%). The table earlier in this file was a draft written before this measurement; this run
agrees with it within about 5% per interval except that its class A is larger (it counts the decays and the 102-cycle
boundary test) and its B smaller.

**Launch overhead against CTA spread.** New `%globaltimer` stamps at entry and exit of EVERY CTA (`csrc/decode.cu`,
`GDN_CTA_STAMP`), written after the 24 fixed slots of the `timeline` tensor (the caller allocates
`TIMELINE_SLOTS + 2 * grid`), null-tested on `p.tl` like every tick, bit-gated by the battery. 64 CTAs, median of 20:

| j | CTA 0 (ns) | first entry -> last exit (ns) | CTA spread = span - CTA 0 (ns) | entry spread (ns) | exit spread (ns) |
|---|---|---|---|---|---|
| 0 | 2,964 | 3,328 | 364 | 224 | 640 |
| 9 | 3,348 | 4,096 | 748 | 288 | 864 |
| 40 | 3,708 | 4,576 | 868 | 288 | 880 |
| 63 | 6,083 | 7,248 | 1,165 | 288 | 1,408 |

CUPTI charges the `B = 1` row 5.81 us per call over a stream of steps (j advances through the row) against a 3.3-4.6 us
first-entry-to-last-exit span at j = 0-40, so roughly **1.2-2.5 us is launch and drain outside every CTA** and
**0.4-0.9 us is CTA spread**; together they are the ~2.6 us the section above named as one term, and launch is the larger
part. The launch figure is an inference (stream median against fixed-j span), not a same-call measurement: a CUDA-event
window around one call measured 18-22 us because it includes the host launch path, and is not a kernel duration.

### Nsight Compute on the shipped kernels (`docs/sm100-profiling.md` recipe; `ncu` under the lease, one launch of each)

| kernel | grid x block | duration | DRAM % | L2 % | L1/TEX % | shared wavefronts % of peak (all-SM average) | compute % | warp cycles / issue | occupancy |
|---|---|---|---|---|---|---|---|---|---|
| `gdn_decode_rec<1>`, B=1024 tp1 (first call, j=0) | 32768x128 | 520.5 us | 28.6 | 25.3 | 37.3 | 17.6 | 27.0 | 10.35 | 17.9% (theoretical 18.75% = 3 CTAs x 4 warps) |
| `gdn_decode_rec<2>`, B=1 tp1 | 64x128 | 8.58 us (ncu clocks) | 1.7 | 1.4 | 11.2 | 1.5 | 2.4 | 8.94 | - |
| `gdn_prep_a<3,1>`, T=8192 n=1 tp1 | 4160x256 | 228.2 us | 21.9 | 13.7 | 66.8 | 59.4 | 35.0 | 10.66 | 24.0% |
| `gdn_prep_b<0,0,1,2>`, T=8192 n=1 tp1 | 64x128 | 345.0 us | 13.6 | 7.8 | 62.3 | 23.8 | 14.8 | 3.87 | 6.2% |
| `gdn_prep_b<0,0,1,2>`, T=8192 n=8 tp4 | 128x128 | 47.8 us | 22.5 | 13.9 | 58.1 | 41.2 | 25.3 | 4.02 | - |

What it shows. The large-batch decode is **latency-bound, not bound on any pipe or on DRAM**: 18% occupancy, ~10 cycles between
issues per warp, nothing above 37%; the three-CTAs-per-SM figure is confirmed in hardware. The next decode lever is therefore more
resident warps or less latency per warp (bulk copies, plan 4.5), not bandwidth. For launch B the review's binding-resource claim is
only **partly** supported: the shared-memory wavefront figure is averaged over all 148 SMs while launch B occupies 64 (or 128), so
scaled to the busy SMs it is about 55% (n=1) and 48% (n=8), and L1/TEX is 58-62% averaged, i.e. near saturation on the busy SMs; high,
but not the 85-100% the review reported. `sm__pipe_tensor_op_hmma_cycles_active` is n/a for `mma.sync` in this ncu, so a tensor-pipe-active
figure was not obtained. One launch per kernel, no replay statistics.

**Battery after this pass: 382 passed, 0 failed** (381 + `test_a_wide_decode_batch_agrees_with_the_chunk_form`; the
`cu_seqlens_cpu`-composed assertion sits inside the existing selection-rule test), re-run after the `GDN_CTA_STAMP` change.
**Not built, because no RL row is above the bar:** plan 3.2 (launch-B (2,4) blocking) and plan 4.5 (bulk-copy row loads; `DecSmem`
trim toward 4 CTAs/SM). **SASS finding, not edited (plan section 2 says no further edit):** in the shipped `gdn_prep_a<3,1>` ptxas
places `LDG.E.128` (r0) -> test -> `@!P0 EXIT` -> `LDG.E.128` (r1 at +0x10): only ONE 16-byte load precedes the exit test, so the
"two independent loads" source-level fix is sunk back into two dependent round trips by the compiler; the gate is the prepared
bit-identity relations, which pass, but the intended latency win is not in the binary.

### Performance, round 5 (PRIOR PASS, kept as a record; ours_round4 is its before column): eleven rows at or under the baseline, and 1.03x to 1.19x on every prefill row

One row per lease, **both runs inside it**, all three providers -- `ours`, `ours_round4` (round 4's shipped
kernel AND round 4's shipped rule, in this build, gated bit-identical) and `fla` -- in ONE interleaved
rotation per sample; ten samples each, median. Twenty-seven rows, **twenty-five accepted on the first lease
and two on the second**. See "Measurement policy" for why one rotation and why a row is accepted on its
ratios, and "Caveats" for the envelope that survives on `ours/base`.

**Read the columns in this order.** `vs round 4` is `ours_round4 / ours`, both in the same build and the
same rotation cycle, so it is a measurement and not an inference -- and this pass it carries the RULE as
well as the kernel, because round 5 refitted the selection rule (`benchmark._round4_rule` reproduces round
4's). `ours/base` is a RANGE over the two runs of the row's lease; the absolute columns are the LESS
THROTTLED of the two runs, taken as a pair, and **they are a property of their lease and nothing else**.
`kernels` is how many device kernels one call launches: **1 is the one-launch kernel, 3 is the prepared mode**
(chunk table, launch A, launch B), and `ours` takes the refitted rule while `ours_round4` takes round 4's.

| row | hk/hv | ours (us) | baseline (us) | ours/base | vs round 4 | kernels | GPU |
|---|---|---|---|---|---|---|---|
| decode B=1 | 16/32 | 10.7 | 1.7 | 6.31-6.33 | 1.000 | 1 | `4e6d-624` |
| decode B=32 | 16/32 | 77.7 | 26.5 | 2.93-2.95 | 1.006 | 1 | `4e6d-624` |
| decode B=256 | 16/32 | 576.6 | 214.4 | 2.68 | 0.996 | 1 | `4e6d-624` |
| prefill T=2048, 1 seq | 16/32 | 194.5 | 240.1 | **0.81** | 1.134 | 3 | `8300-fa8` |
| prefill T=2048, 2 seqs | 16/32 | 139.2 | 233.2 | **0.60** | 1.175-1.184 | 3 | `4e6d-624` |
| prefill T=8192, 1 seq | 16/32 | 1125.0 | 1191.7 | **0.93-0.94** | 1.154-1.175 | 3 | `4e6d-624` |
| prefill T=8192, 8 seqs | 16/32 | 359.9 | 690.6 | **0.52** | 1.194 | 3 | `8300-fa8` |
| prefill T=32768, 1 seq | 16/32 | 3655.2 | 3662.6 | 1.00-1.03 | 1.157 | 3 | `4e6d-624` |
| prefill T=32768, 32 seqs | 16/32 | 1325.2 | 2494.5 | **0.53** | 1.120 | 3 | `8300-fa8` |
| decode B=1 | 4/8 | 10.9 | 1.6 | 6.95 | 1.022 | 1 | `8300-fa8` |
| decode B=32 | 4/8 | 21.1 | 8.2 | 2.58-2.60 | 1.002-1.009 | 1 | `8300-fa8` |
| decode B=256 | 4/8 | 151.4 | 53.3 | 2.84-2.85 | 0.986-0.991 | 1 | `8300-fa8` |
| prefill T=2048, 1 seq | 4/8 | 151.3 | 139.2 | 1.09 | 1.064 | 3 | `d157-72b` |
| prefill T=2048, 2 seqs | 4/8 | 86.5 | 113.1 | **0.76** | 1.089 | 3 | `d157-72b` |
| prefill T=8192, 1 seq | 4/8 | 662.5 | 449.9 | 1.46-1.47 | 1.072 | 3 | `4e6d-624` |
| prefill T=8192, 8 seqs | 4/8 | 264.4 | 419.7 | **0.63** | 1.172 | 3 | `4e6d-624` |
| prefill T=32768, 1 seq | 4/8 | 3295.2 | 2009.3 | 1.64-1.66 | 1.074 | 3 | `4e6d-624` |
| prefill T=32768, 32 seqs | 4/8 | 363.1 | 694.2 | **0.52** | 1.184 | 3 | `8300-fa8` |
| decode B=1 | 2/4 | 11.0 | 1.5 | 7.15-7.22 | 1.010-1.016 | 1 | `8300-fa8` |
| decode B=32 | 2/4 | 11.3 | 5.2 | 2.20-2.21 | 1.001 | 1 | `8300-fa8` |
| decode B=256 | 2/4 | 77.9 | 28.1 | 2.77-2.80 | 1.002 | 1 | `8300-fa8` |
| prefill T=2048, 1 seq | 2/4 | 146.0 | 127.3 | 1.15 | 1.034 | 3 | `8300-fa8` |
| prefill T=2048, 2 seqs | 2/4 | 81.2 | 100.0 | **0.81** | 1.032 | 3 | `8300-fa8` |
| prefill T=8192, 1 seq | 2/4 | 560.0 | 328.5 | 1.70 | 1.057 | 3 | `8300-fa8` |
| prefill T=8192, 8 seqs | 2/4 | 104.9 | 142.0 | **0.74** | 1.129 | 3 | `8300-fa8` |
| prefill T=32768, 1 seq | 2/4 | 2192.1 | 1150.0 | 1.90 | 1.060 | 3 | `8300-fa8` |
| prefill T=32768, 32 seqs | 2/4 | 188.4 | 370.7 | **0.51** | 1.162 | 3 | `8300-fa8` |

**Verdict.** **`vs round 4` is 1.03 to 1.19 on all eighteen prefill rows and 0.99 to 1.02 on all nine decode
rows**, and the decode column is exactly the rotation's own noise floor -- `ours` and `ours_round4` run the
SAME decode kernel at the same plan, so those nine numbers are the calibration the table needs and they come
in at **under 2.2%**, tighter than round 4's 2.5% band. The number of rows at or under the baseline goes
**from ten to eleven** and the whole distribution tightens: the best row is **0.51x** (from 0.60), the worst
**1.90x** (from 2.01), `prefill_tp1_T8192_n1` crosses the line at **0.93x** (from 1.09) and
`prefill_tp1_T32768_n1` lands on it at **1.00-1.03x** (from 1.16).

**Where the 1.03-1.19 comes from, row by row.** On the nine rows where BOTH passes run the prepared mode
(every single-sequence row and `T = 2048, 2 seqs`) it is the two-CTA launch A plus the fused launch B:
**1.03 to 1.18**, largest at 16/32 where launch A is the biggest share of the row (32 CTAs of hand-off per
chunk) and smallest at 2/4 where it is 4. On the four rows where ROUND 4'S RULE DECLINED and round 5's fires
-- `tp1_T8192_n8`, `tp1_T32768_n32`, `tp4_T32768_n32`, `tp8_T32768_n32` -- it is 1.12 to 1.19 and it is the
refitted rule doing the work, which is the direct payoff of dropping the CTA bound. And on the five
remaining multi-sequence rows it is 1.09 to 1.18 from the kernel again.

**What is still missed.** Decode (2.20x to 7.22x) and six single-sequence prefill rows (1.09x to 1.90x).
The shape of what is left has changed again and is now very concentrated: at `T = 8192`, one sequence,
16/32, the row is **launch B 71%, launch A 30%** and launch B is 128 serial chunks whose per-chunk cost is
**shared-memory-port bound at 85-100% of a PER-SM resource** -- so the value-column split across CTAs, which
this file had closed on a wrong premise, is worth an estimated 0.66-0.76x of the baseline on that row and is
the top of the roadmap. The determinism contract is met everywhere and the record format did not move.

**THE PER-CHUNK INVARIANT NOW HAS A PREDICTED VALUE, which makes it a sharper contamination test than round
4's.** The prepared mode's cost per chunk at one sequence is `hv/(2 SMs) x tA2 + tB`, i.e. **5.72 us at
16/32, 4.47 at 4/8 and 4.26 at 2/4**. Measured `ours / chunks` on the nine single-sequence rows: 6.08 /
**8.79** / **7.14** at 16/32, 4.73 / 5.18 / **6.44** at 4/8, and 4.56 / 4.38 / 4.28 at 2/4. **The four
bolded ones are throttled leases and the baseline moved with them** -- `fla` on `prefill_tp1_T8192_n1`
measured 1,191.7 us against the 786.7 the same shape gives on a clean lease, +51%, and our own 1,125 against
763. Both runs of that lease agreed on the RATIO to 1.0%, which is the whole reason the acceptance rule is on
ratios. An absolute microsecond in this table is a property of its lease; the ratios are the measurement.

### The decode floor after round 6: the ROW-J form, decomposed, against the baseline's 1.6-1.8 us

**ROUND 5 MEASURED THE CHUNK FORM'S FLOOR AND CALLED 5.0-5.6 US OF IT "THE RECIPE". THAT NUMBER WAS A
PROPERTY OF THE SHAPE, NOT OF THE RECIPE, AND ROUND 6 IS THE PROOF.** The recurrent step evaluates the same
recipe -- the same row `j` of the same chunk arithmetic, bit for bit, which the battery gates at every
`j0` from 0 to 63 -- and its row-`j` arithmetic is **about 2,100 cycles, 1.07 us**, against the chunk form's
9,774-10,960. What the chunk form was paying was 64-row tiles for one row: 64-row chains, the whole X solve,
the whole l2-norm deal, four m16 tiles predicated down to one. The recipe never asked for any of it.

**The in-CTA anatomy of a recurrent step**, `clock64` at each phase boundary of the timed CTA plus the two
CTA stamps, 16/32 heads, `R = 2` (the shipped split at `B = 1`), SM clock pinned at 1,965 MHz so cycles
convert. Slot 0 is taken after the CTA prologue, so the prologue is `timeline[0] - timeline[22]`:

| interval | row 0 | row 9 | row 40 | row 63 | class |
|---|---|---|---|---|---|
| CTA prologue (`slot_in[n]` -> `pos(si, h)`, and the `S^` fragment issue) | 1,751 | 1,762 | 2,230 | 1,931 | **D** |
| issue row loads (`k^`, `v`, `d`, `X`, `P` rows [0, j) and `v_j`) | 492 | 1,166 | 1,787 | 1,572 | **B** |
| `k^_j`, `q^_j`, the gate, then the row wait | 419 | 420 | 419 | 419 | A + B |
| `KK_.j`, `KQ_.j` | 396 | 392 | 417 | 452 | **A** |
| `L_j.`, `M_j.`, the decays | 225 | 225 | 225 | 227 | **A** |
| `X_j.` (P, the blocks), `xu`, `xw` | 518 | 574 | 809 | 1,246 | **A** |
| record: the key side | 425 | 429 | 596 | 176 | **C** |
| `w_j`, `u_j` | 309 | 309 | 494 | 708 | **A** |
| `d_j` and the output seed (`CHAIN128_d(S^, [w_j q^_j])`) | 441 | 441 | 442 | 462 | **A** |
| `o_j` and the output out | 244 | 244 | 296 | 382 | **A** |
| record: the value side | 258 | 258 | 259 | 105 | **C** |
| boundary / state move | 102 | 102 | 102 | **4,778** | **A** |
| **whole CTA, entry -> exit** | **5,723** | **6,465** | **8,219** | **12,605** | |
| | **2.91 us** | **3.29 us** | **4.18 us** | **6.42 us** | |

At `R = 1` the same rows are 6,531 / 7,743 / 8,372 / 16,593 cycles: the split halves the `S^` read and the
value-side chains and leaves the key side alone, which is exactly what it is for.

**THE DECOMPOSITION, at chunk row 9 and `R = 2`, in the four classes round 5 established:**

| class | cycles | us | share | what is in it |
|---|---|---|---|---|
| **A. the recipe's arithmetic for ONE row** | 2,117 | **1.08** | 33% | `KK_.j`/`KQ_.j`, `L`/`M`/decays, `X_j.` + `xu`/`xw`, `w_j`/`u_j`, the delta and seed chains, `o_j`, plus the l2 norm and the gate inside the wait interval |
| **B. moving the record's prefix IN** | 1,586 | 0.81 | 25% | the `cp.async` issue for `k^`, `v`, `d`, `X` and `P` rows [0, j) and `v_j`, and the wait on them |
| **C. writing the record's open sections BACK** | 687 | 0.35 | 11% | row `j` of `k^`, `X`, the `P` row, `G_j`, `beta_j` (CTA 0), and row `j` of `v` and `d` (per CTA) |
| **D. the CTA prologue and epilogue** | 1,905 | 0.97 | 29% | the two-deep dependent `slot_in[n]` -> `pos(si, h)` chain, the `S^` fragment issue, the `pos` store |
| total | 6,465 | 3.29 | | |

**And the step's wall clock is 5.87 us at `B = 1`, so ~2.6 us -- 44% -- is OUTSIDE THE TIMED CTA.** Round 5
called the same term "launch and drain" and that is not quite what it is: CUPTI charges a kernel from the
first CTA starting to the last finishing, and only CTA 0 is ticked, so the 2.6 us is launch, scheduling and
**CTA SPREAD together** -- the slowest of the 64 CTAs against the one that is timed. It is named honestly
here because the two have different remedies and this file cannot yet separate them (a `%globaltimer` stamp
in every CTA, minimum and maximum reduced on the host, would; it is ten lines and is not built).

**SO THE HONEST STATEMENT OF THE `B = 1` DECODE ROW.** 5.87 us against the baseline's 1.54-1.82:
**1.08 us the recipe's arithmetic for one row (18%), 0.81 us the record's prefix in (14%), 0.35 us out (6%),
0.97 us the CTA prologue (17%) and ~2.6 us launch, scheduling and CTA spread (44%)**. The recipe-mandated
part is now the SMALLEST of the four. What is left is:
* **the prologue's two-deep global chain**, `slot_in[n]` then `pos(si, h)`, which is ~1,300 of its 1,762
  cycles and which a decode step has no plan kernel to hoist into -- giving it one would put a launch
  boundary on a 3 us critical path. `gdn_cpr_sm90`'s decode pays exactly the same chain. **0.7 us, and this
  file does not know how to remove it.**
* **the record traffic, 1.16 us in and out**, which a PERSISTENT decode kernel would remove by keeping the
  prefix in shared memory across steps. That is the item round 5 named and it is still not built; it costs
  the graph-capturability and the forward-progress independence `core.cu` opens by claiming, and the engine
  captures decode per step (`gdn/shared`), so a CTA set cannot span steps inside one replay.
* **the 44% outside the CTA**, which no scheduling inside the kernel reaches and which a wider grid
  amortizes -- which is why `B >= 256` is under the baseline and `B = 1` is not.

**THE RECIPE'S DECODE FORM IS NOW A DECISION THE READER CAN MAKE WITH NUMBERS, WHICH IS THE POINT OF THIS
TABLE.** A truly recurrent decode -- two stages, `S <- S e(lg) + beta (v - S k) k^T` then `o = S q` -- is
~33,000 MAC per (token, head) against the chunk form's row `j` at ~73,000, and it would be a DIFFERENT
accumulation order: recipe v2, with no bit-identity to prefill and none of the claim this package exists to
make. The measured price of keeping one recipe is now **1.08 us of arithmetic against roughly 0.5 us**, i.e.
about 0.6 us of the 4.3 us gap to the baseline at `B = 1`. **The other 3.7 us is execution**, and most of it
is the launch model rather than anything inside the kernel. That is a much better trade than round 5's
numbers implied, and it is the number to decide the recipe's decode form on.

### The chunk form's decode floor, kept because it is what the recurrent step is measured against
### The decode floor, measured rather than estimated: 5.0-5.6 us of it is the recipe

**ROUND 5 ANSWERED THIS QUESTION WITH NUMBERS INSTEAD OF A MODEL, because it finally measured the whole
CTA.** Two `clock64` stamps at the kernel's first and last instruction (`GDN_STAMP`, timeline slots 22 and
23) close the hole the fourth review found -- "1.5 to 3.7 us of a decode step is OUTSIDE the twenty-one
ticks, and every decode model in this file is built on the ticked cycles alone". **The SM clock was sampled
through the run and is pinned at 1,965 MHz**, so cycles convert.

| chunk row | ticked, tick 0 -> 21 | **whole CTA, entry -> exit** | CTA prologue | CTA epilogue |
|---|---|---|---|---|
| 0 | 14,613 | 16,063 (8.18 us) | 1,287 | 163 |
| 9 | 14,517 | **16,004 (8.15 us)** | 1,291 | 196 |
| 40 | 17,387 | **18,799 (9.57 us)** | 1,189 | 223 |
| 63 (the chunk closes) | 14,475 | 15,953 (8.12 us) | 1,321 | 157 |

So the untimed part of a CTA is **0.65-0.75 us of prologue and 0.08-0.11 us of epilogue**, not the 1.5-3.7
us the estimate allowed: the prologue is the two-deep dependent `slot_in[n]` -> `pos(si, h)` chain and the
298 instructions before the first `LDGSTS`, and the epilogue is the `pos` store. **The rest of the gap is
launch and drain OUTSIDE the CTA**: a `B = 1` step measures 11.73 us of kernel time against 8.15 us of CTA,
so **~3.6 us, 31% of the step, is the launch itself** -- one wave of 32 CTAs on a 148-SM machine, with
nothing to amortize it against. At `B = 256` it is 581 us over 55.4 waves = 10.49 us a wave against the
same 8.15 us of CTA, i.e. **~2.3 us a wave**. That is not a scheduling problem this kernel can reach, and
it is 20-31% of every decode number in this file.

**THE DECOMPOSITION THE BRIEF ASKED FOR: what is the recipe's, and what is the record's.** Taking the
twenty-three intervals of one step and sorting them into four classes -- and the per-interval attribution
drifts (an MMA issued in one phase retires in the next, and a warp that finishes early shows its idle time
in the next barriered interval), so the CLASS SUMS are what this table claims and not its rows:

| class | chunk row 9 | chunk row 40 | what is in it |
|---|---|---|---|
| **A. the recipe's chunk-form arithmetic for ONE row** | **10,960 (68%)** | **9,774 (52%)** | the l2 norm of the token's `k`, `q`; the gate scalars and `G`; `KK`/`KQ` for the token's tile; `X_j.` -- the diagonal block AND the earlier-block rounds; `xu`/`xw`; `u`, `w`; the delta chain `W S^T` and the delta store; the output seed and `M d`; `outputs out`; the boundary chain when the chunk closes |
| **B. moving the record's prefix IN** | 1,832 (11%) | **5,683 (30%)** | `issue loads`, `wait v/X/P/S^`, `wait k^/q^`, `state in, S^, open d` |
| **C. writing the record's open sections BACK** | 1,725 (11%) | 1,930 (10%) | `record: open k^/G/beta`, `record: open X/P`, and the `v` / `d` open rows |
| **D. the CTA prologue and epilogue** | 1,487 (9%) | 1,412 (8%) | the two-deep `slot_in[n]` -> `pos(si, h)` chain; the `pos` store |
| total | 16,004 | 18,799 | |

**A IS 5.58 us at row 9 and 4.97 us at row 40, and A is the floor the determinism contract fixes.** Round
4's estimate for it was "nine strictly ordered stages at ~1,200 cycles, ~11,000 cycles, about 6.5 us"; the
direct measurement is **9,774 to 10,960 cycles, 5.0 to 5.6 us**, so the estimate was 15-30% pessimistic and
its shape was right. Every one of those cycles is the CHUNK FORM evaluating row `j`, and the chunk form is
not negotiable while decode and prefill are one evaluator: a recurrent decode is two stages and ~33,000 MAC
per (token, head) against the chunk form's ~73,000, but it is a DIFFERENT accumulation order and therefore
recipe v2, with no bit-identity to prefill and none of the claim this package exists to make. **Two items
inside A are worth naming as the recipe's own price rather than the row's**: `X: earlier blocks` (358 cycles
at row 9, **1,866 at row 40**) multiplies the RECORD's 48 X rows to get the one row the step needs, and the
delta and seed chains are 128 deep over `d` where a recurrent form would be 1. Both scale with the open
chunk's length; neither is avoidable in the chunk form.

**B AND C -- 3,557 cycles (1.81 us) at row 9 and 7,613 (3.87 us) at row 40 -- ARE AVOIDABLE, AND NOT BY
CHANGING THE RECIPE.** They are the record's prefix crossing global memory in both directions: at row 40
that is 48 rows of `k^`, `v` and `d` (36 KB) plus the `X` and `P` rows (~13 KB) plus `S^` (32 KB) per
(slot, value head). A stateless launch cannot avoid them, because shared memory does not survive a launch
and every one of those rows is a live operand. **The one structural route is a PERSISTENT decode kernel** --
one resident CTA per (slot, value head) that keeps the prefix in its shared memory across steps and takes
tokens through a doorbell -- which is a change of LAUNCH MODEL and not of recipe, so the bits would not
move. It would also cost the graph-capturability and the forward-progress independence that
`csrc/core.cu` opens by claiming, and it is not built. **D, 0.72-0.76 us, is the decode analogue of the
prefill's `ChunkRec`** and it has no cheap form: a decode step has no plan kernel to hoist the chain into,
and giving it one would put a launch boundary on a 6 us critical path.

**So the honest statement of the decode row, in round 5's numbers.** A `B = 1` step is 11.73 us: **5.6 us
the recipe's arithmetic for one row (48%), 1.8 us the record's prefix in and out (15%), 0.8 us the CTA
prologue (7%) and 3.6 us launch and drain (31%)**; at chunk row 40 the record's share grows to 3.9 us and
the arithmetic falls to 5.0. The recurrent baseline's 1.6 us is two stages against the chunk form's nine,
and **no version of this kernel reaches it while decode and prefill are one evaluator.** What is reachable
without touching the recipe is the 15% of record traffic (a persistent kernel) and some part of the 31% of
launch overhead (a wider grid per launch, which `B = 256` already gets); the arithmetic is the floor and it
is 5.0-5.6 us.

**And the phase-1 execution choices on a decode step are now EXPLAINED, not just measured.** See the
instruction-fetch control below: plan 7 is **7.4% FEWER in-kernel cycles** than plan 4 at chunk row 9
(13,448 against 14,517) and **3.4-4.6% slower in wall clock at `B = 1`**, then 2.0-2.5% faster at `B = 32`
and 4.6% faster at `B = 256`. A 40 KB pad of never-executed code reproduces the same signature exactly. The
rule stands on the measurement AND on a mechanism.

### The instruction-fetch control, and the claim round 3 withdrew is reinstated

**The third review asked for this control, round 3 and round 4 both left it unrun, and it is decisive.**
`csrc/core.cu` gained a `PAD` template parameter: decode plan 4 with **2,568 never-executed SASS
instructions (40.1 KB, 5,440 -> 8,008)** behind a guard on a runtime diagnostic parameter, so ptxas cannot
prove the block dead and its values depend on `threadIdx.x` so it cannot be folded. `ops.PLANS` exposes it
as `pred_padded` and it is a diagnostic plan only.

| `B` | plan 4 | plan 4 **PADDED** (+40.1 KB, never executed) | plan 7 (+14.6 KB, all executed) | plan 0 |
|---|---|---|---|---|
| 1 | 11.73 us | **14.35 (+22.4%)** | 12.27 (+4.6%) | 12.02 (+2.5%) |
| 32 | 81.63 | **92.66 (+13.5%)** | 80.00 (-2.0%) | 81.63 (0.0%) |
| 256 | 581.0 | **586.0 (+0.9%)** | 554.5 (-4.6%) | 589.3 (+1.4%) |

Reproduced on a second lease to within 0.3% on every entry (+22.2%, +12.6%, +0.9%). **In-kernel `clock64`
does not move at all**: 14,434 cycles against 14,517 at chunk row 9 and 17,434 against 17,387 at row 40, so
the cost is invisible to every counter inside the kernel and must be paid before the first instruction
retires or in fetch stalls the stamps cannot see. Three things follow:

* **Static code size costs wall clock on this kernel, and the claim this file withdrew in round 3 is
  reinstated** -- with the control rather than with the 94.5 -> 134.0 KB inference that was rightly
  withdrawn.
* **It amortizes over waves**, which is the whole shape of the plan rule: 22% at one wave, 13% at seven,
  1% at fifty-five. That is why plan 7's own phases being 7.4% cheaper still loses at `B = 1` and wins at
  `B = 256`.
* **It is not linear in the padding** (0.55%/KB at 40 KB against 0.23%/KB at 14.6 KB), so the control
  settles the QUESTION -- does size cost time here -- without pinning the mechanism down to
  launch-time image fetch versus per-wave instruction-cache refill. Separating those would need a padding
  sweep at 8, 16, 32 and 64 KB against wave count, which is an hour and is not run.

**The deployment consequence, and it is not taken.** Plan 7 now WINS at `B = 32` (-2.0 to -2.5%) and at
`B = 256` (-4.6%) and loses only at `B = 1` (+3.4 to 4.6%). A rule on the batch size would collect that,
and its licence would be the bit gate -- exactly the prepared mode's licence, since `B` is batch
composition. It is **not** taken: `B = 1` is the latency-critical row, the gain at large batch is 2-5%, and
one more request-varying rule for that is not a trade this pass wanted to make. It is named in "Remaining
gaps" so the next pass can.

### Where a chunk's cycles go (`clock64`, twenty-one phases), and round 3's before and after

CTA 0 thread 0 stores `clock64()` at each phase boundary of ONE chunk of its sequence; the diagnostic path
is `ops.prefill(..., timeline=..., timeline_chunk=k)` / `ops.decode(..., timeline=...)` with an
`int64[len(PHASE_LABELS) + 1]` tensor, one predicated null test per phase and `nullptr` in production.
`ops.PHASE_LABELS` names the intervals.

**`timeline_chunk` is new and it matters: chunk 0 is not a steady chunk.** Chunk 0 alone reads the fp32
boundary state from global memory -- 64 KB a head, 64 `LDG.E` a thread -- so a per-chunk cost read off
chunk 0 overstates `state in, S^, open d` by about two thousand cycles, and the previous pass's table is
chunk 0. Everything below is **chunk 3**, and both plans were measured in ONE process so the two columns are
comparable. Two cautions on reading any of it, unchanged: a phase where thread 0's warp finishes early shows
its idle time in the next interval that has a barrier, and an MMA issued in one phase can retire in the
next -- take the TOTALS as sound and individual phase-2 intervals as indicative (the previous Fable review's
finding 4, and `boundary state` at 881 cycles for four k-steps of nine `ldmatrix` and sixteen MMAs a warp is
still the example).

| phase | plan 0, before this pass | plan 0, with the paired narrowing | plan 3 (shipped for prefill) |
|---|---|---|---|
| X: earlier blocks | 5489 | 5425 | 4434 |
| l2 norm (FOLD32) | 3547 | 3385 | 3738 |
| KK/KQ -> L, M | 2233 | 2509 | 2999 |
| state in, S^, open d | 2387 | 927 | 1516 |
| u, w | 1510 | 1020 | 853 |
| deltas: u, d, d~ store | 1415 | 780 | 671 |
| deltas: W S^T chain | 1370 | 1302 | 1442 |
| boundary state | 1369 | 1062 | 1350 |
| issue loads | 1267 | 1305 | 620 |
| outputs: seed chain | 1216 | 1724 | 1347 |
| outputs out | 1178 | 888 | 950 |
| xu, xw | 1115 | 825 | 792 |
| X: diagonal blocks | 1105 | 1099 | 1088 |
| wait v/X/P/S^ | 632 | 553 | 68 |
| G serial chain | 391 | 403 | 397 |
| gate scalars | 385 | 386 | 467 |
| wait k^/q^ | 316 | 398 | 455 |
| outputs: M d chain | 290 | 387 | 422 |
| record: open X/P | 52 | 45 | 62 |
| trainer saves + record | 48 | 65 | 46 |
| record: open k^/G/beta | 41 | 41 | 41 |
| **total** | **27696** | **24529** | **23758** |

The middle column is the paired narrowing ALONE (same plan, same phase decomposition, a different build) and
it is **-3,167 cycles, -11.4%**; the right column adds the two phase-1 execution choices for a further
-771 and **-3,938 from where the pass started, -14.2%**. The narrowing's effect is concentrated exactly
where the XU model said it would be -- `state in, S^, open d` 2,387 -> 927, `deltas: u, d, d~ store`
1,415 -> 780, `xu, xw` 1,115 -> 825, `u, w` 1,510 -> 1,020, `outputs out` 1,178 -> 888 -- five phases whose
work is almost entirely narrowing, summing to -2,585 of the -3,167.

Two cautions when reading a single column: these are one-sample `clock64` readings with a few percent of
spread, and an MMA issued in one phase retires in the next, so `outputs: seed chain` at 1,216 / 1,724 /
1,347 and `boundary state` at 1,369 / 1,062 / 1,350 are drifting against each other and neither is to be
read alone (the second review's finding 4). The totals are sound.

**THE PHASE SPLIT THIS FILE PRINTED FOR TWO PASSES PUT ONE INTERVAL ON THE WRONG SIDE, and the fourth
Fable review caught it.** `state in, S^, open d` is the interval from tick 13 to tick 14, and tick 13 is
the LAST line of `wy_chunk` while tick 14 is inside `slab_step` after the `S^ = rn(S)` store: the
interval is phase 2's prologue, not phase 1's epilogue. Corrected, phase 1 (`issue loads` through
`u, w`) is **17,885 -> 16,014** and phase 2 (`state in` through `outputs out`) **9,811 -> 7,744**, so
the split of a steady chunk is **67 / 33, not 74 / 26**. The paired narrowing is the only change that
reaches phase 2, and it reaches phase 1 as well; the two execution choices touch phase 1 only.

**This is not a cosmetic correction, because the prepared mode's model is built on it.** Launch A runs
phase 1 and launch B phase 2, and 1,516 cycles (0.85 us) belong to B. With the split right, launch B's
own work is 7,744 cycles = **4.33 us against 4.27 measured** -- i.e. **the double-buffered hand-off is
FULLY HIDDEN and launch B carries no overhead at all**, where this file first said 0.8 us. And launch A
carries **2.45 us a CTA over bare phase 1** (11.4 measured against 8.95), not 1.6. Where that 2.45 goes
is "Remaining gaps" 0a, and the largest single term in it is a three-deep dependent global chain --
`cseq[slot]` then `slot_in[n]` then `pos(si, h)` -- which launch A pays ONCE PER CHUNK where the
one-launch kernel pays a two-deep one once per sequence.

**What the timeline says now.** The tensor pipe is still not the constraint -- about 2,500 MMAs a chunk
against a measured ceiling of one `m16n8k16` per ~15.5 cycles per warp with eight warps is a ~4,900-cycle
floor, 20% of the total -- and the previous review's sharper denominator still holds: ~736 KB of `ldmatrix`
a chunk is a ~5,750-cycle shared-memory floor, so the kernel runs at roughly **23% of the LSU** and two of
its phases (the delta chain and the output seed) are at 72% of their own LSU floor and cannot be helped by
adding warps. What this pass adds to that picture is where the OTHER 77% is, phase by phase:

* **`X: earlier blocks`, 4,410 cycles, is understood and near the end of what 256 threads can do.** After
  the rewrite it is 984 static instructions a thread, fully unrolled so static equals dynamic: 576 FFMA,
  180 `LDS.128`, 148 FADD. The fp32 floor is ~640 cycles (57,344 FMAs over 128 lanes) and the
  critical-sub-partition ISSUE floor ~1,200, so it sits at 3.7x its issue floor on dependent shared-load
  latency with one or two warps per sub-partition -- and the round cannot be given more threads, because
  `16 j x 4 bl` float4 tasks is 64, 128 and 192 of 256 and both ways to fill the rest lose (see "Remaining
  gaps" 3).
* **`l2 norm`, 3,404 cycles, is NOT the folds and is near its floor.** The region is ~1,033 instructions of
  which the 80 `SHFL.BFLY` -- 2 operands x 8 rows x 5 butterfly levels, exactly right -- are 8%. The rest is
  64 `F2F.BF16.F32`, 126 `FMUL`, 167 `FFMA` and, the answer to the previous review's question, **32
  `MUFU.RSQ` with about twenty `BSSY`/`BSYNC.RECONVERGENT` pairs and 21 `BRA`: `__frsqrt_rn`**, a
  ~15-instruction correctly-rounded software sequence called sixteen times a thread and fixed by the recipe.
  At two warps per sub-partition 1,033 instructions is 2,066 issue cycles and 3,404 is 1.65x of it.
* **`state in, S^, open d` costs 2,085 cycles on a chunk that reads NO state.** It writes `S^ = rn(S)` out
  of the register state, and the 255-register kernel has parked that state in local memory across phase 1
  (280 bytes of spill stores, 604 of spill loads). This is the TMEM-as-storage argument, now with a price
  tag.

**ROUND 4'S TIMELINES, and the first thing to say about them is that a steady PREFILL chunk did not
move.** This pass changed no phase of the one-launch prefill: the chunk-3 total measures 21,975 and
22,455 cycles on two different leases against round 3's 23,758, which is lease-to-lease clock variation
and not a change -- the SASS of `gdn_kernel<false, false, 3>` differs from round 3's by the four `BRA`
the seed-scaling change removed, and by nothing else. **In-kernel cycle counts are comparable ACROSS
BUILDS only within one lease**, which is the same lesson the wall clock taught in round 3 and which this
pass had to learn again for `clock64`.

What did move is a decode step, and the two plans below were taken in ONE process on one lease:

| phase | decode at chunk row 9, plan 0 | plan 4 (shipped) | row 40, plan 0 | row 40, plan 4 |
|---|---|---|---|---|
| KK/KQ -> L, M | 2,106 | 1,990 | | |
| issue loads | 1,526 | 1,529 | 2,044 | 2,065 |
| outputs: seed chain | 1,526 | 1,459 | 1,486 | 1,307 |
| deltas: W S^T chain | 1,383 | 1,359 | 1,373 | 1,093 |
| wait v/X/P/S^ | | | 2,449 | 2,221 |
| X: earlier blocks | | | 1,874 | 1,799 |
| state in, S^, open d | | | 1,367 | 1,372 |
| X: diagonal blocks | 1,094 | 1,194 | 1,164 | 1,152 |
| **total** | **14,800** | **14,128** | **17,797** | **17,097** |

-4.5% at row 9 and -3.9% at row 40, against -3.8% to -6.0% of wall clock in the rotation -- the two
agree, which is the check. And the row-40 column is where the decode floor's arithmetic comes from:
`issue loads` + `wait v/X/P/S^` + `X: earlier blocks` + `state in` is **7,457 of 17,097, 44% of the
step, moving the record's prefix in and re-deriving from it**.

### Measurement policy: the THERMAL GATE round 6 added, and the three things two passes had to change

**0. THE LEASE SELECTS ON IDLENESS AND THAT WAS NEVER ENOUGH, AND IT IS PROBABLY THE MECHANISM BEHIND THE
HAZARD FIVE PASSES OF THIS FILE DESCRIBE.** `tools/gpu_lease.py` hands out a device no other process is
using; it does not look at the temperature or at the clock. On this box **one of the seven B200s idles at
63 C against 24-31 C for the other six**, and a sibling agent's drift witness caught one serving a lease at
**195 MHz of 1,965 with NVML's `HwThermalSlowdown` set at 89 C** -- a 10x collapse, not a 15% one. That is
exactly the shape of the fourth hazard in "Caveats": "the absolute microseconds of a long row do not
reproduce inside one ACCEPTED lease, and the baseline moves alongside". A throttled device slows every
provider in the rotation, which is why the RATIOS survived it and the absolute numbers did not, and why the
per-chunk invariant flagged rows the lease had accepted.

So every timed row now:
* **refuses the device** rather than waiting it out, if the temperature is over 45 C or any NVML thermal bit
  is set -- exit 75, the lease's own "contaminated" code, and the driver retakes the row on a fresh lease,
  which lands on one of the six cool devices. Waiting does not work: 63 C at idle is airflow, not a
  transient.
* carries an **NVML witness sampled every 20 ms through its rotation**, and the row is rejected if a thermal
  bit appears or if the busy-sample clock falls below 60% of the 1,965 MHz maximum. `SwPowerCap` is KEPT and
  marked: a B200 at its power limit under a saturating kernel is the shape's real operating point and every
  provider in the cycle meets it.
* **The clock is only evidence when the device is BUSY.** An idle B200 reports 120 MHz with NVML's `GpuIdle`
  bit set -- ordinary clock gating, not a throttle -- so the pre-flight check is temperature and the thermal
  bits, and the clock fraction is judged only over the samples taken while the rotation runs. The first
  version of this gate required 90% of maximum before the first warmup iteration and waited forever.

Every row of the table below carries `temp_c_max`, `sm_clock_frac_min`, the throttle reasons and the
witness's sample count. The implementation (`benchmark.ClockWitness`) is ported from
`isoexec/ops/logprobs/logprobs_sm100/bench_logprobs.py`, whose author found the hazard.
**What it still cannot catch**: interference shorter than a sample interval, a neighbour on the same NVLink
or HBM fabric rather than on the same die, and a device that is cool at the start of a row and heats into a
throttle inside it -- the last of which the through-rotation sampling DOES see, which is why it is sampled
rather than only checked twice.

### Measurement policy, and the three things two passes had to change about it

The policy of `docs/sm100-bringup.md` section 6 stands: nonreplaying device kernel durations, warmup outside
the measured scope, the kernel-time SUM for a multi-kernel provider, the median of ten samples with the
spread, candidate and baseline on ONE lease and ONE GPU UUID, `--engine cupti` (see the previous pass on why
`nsys` re-parents its child and the lease then reads it as a neighbour). Two things are new, and both are
findings rather than conveniences.

**1. EVERY PROVIDER OF A ROW RUNS IN ONE INTERLEAVED ROTATION, AND A "BEFORE" BINARY IN ANOTHER PROCESS IS
NOT A MEASUREMENT.** A provider's CUPTI number depends on the MEMBERSHIP of the rotation cycle it was taken
in, because a shorter cycle leaves its input L2-resident: the same kernel measures ~13.8 us alone and
~11.9 us inside a longer cycle with a torch witness flat across both. So the previous pass's structure --
provider A's ten samples, then provider B's ten -- is comparable within a row and NOT comparable across
passes, which is exactly what a "was" column is. This pass therefore puts the previous pass's phase-1 plan
in the SAME BUILD under a distinct kernel instantiation (`ops.PLANS["round2"]`, gated bit-identical) and
runs `ours`, `ours_round2` and `fla` once each per sample, in one cycle, inside one profiler session
(`benchmark.cupti_rotation`). The before/after column is then a measurement, not an inference. The price is
that the absolute microseconds of this table are NOT comparable to `results_sm100_v3.json`'s, because that
table's cycle had two members and this one's has three; `ours_round2` is the bridge, and where it differs
from v3's `ours` the difference IS the bias.

**2. THE ACCEPTANCE TEST IS ON THE RATIOS, BECAUSE THE ABSOLUTE NUMBERS DO NOT REPRODUCE AND THE RATIOS DO.**
The first attempt at the tp1 group ran the nine rows twice inside one lease and was rejected: the two runs
disagreed by up to **30.9%** on absolute microseconds (`prefill_tp1_T32768_n32`: 2,000.9 then 2,618.8 us,
with `fla` moving 3,163 -> 4,032 alongside it, i.e. the machine and not the kernel). Over the same nine rows
the two runs agreed on **ours/fla to within 1.1%** and on **ours/round2 to within 0.9%**. That is what an
interleaved rotation buys: providers that share a cycle see the same machine, so the ratio divides it out
while an absolute number does not. A row is accepted when its two runs agree on `ours/fla` within 4% and on
`ours/round2` within 3%; the table reports the ratios and the second run's absolute numbers, and the
absolute column is to be read as indicative of that lease only.

**3. ROUND 4 WENT ALL THE WAY TO ONE ROW PER LEASE, MEASURED TWICE INSIDE IT, AND THE `ours_round3`
PROVIDER IS WHAT MAKES THE "BEFORE" COLUMN A MEASUREMENT.** Round 3's caveat already said a long lease is
not merely more likely to be contaminated but is KILLED when the lease notices, so a twenty-seven-row run
that trips at row twenty loses all twenty. This pass therefore ran **one row per lease and both runs of
that row inside it**, twenty-seven leases; a row is accepted when the two runs agree on `ours/fla` within
4% and on `ours_round3/ours` within 3%, and a rejected row was retaken on a fresh lease rather than
averaged. Thirteen of the twenty-seven leases were rejected on the first attempt (exit 75) and retaken.
`ours_round3` is the ROUND-3 SHIPPED KERNEL in this build -- a one-launch prefill forced to plan 3 and a
decode step forced to plan 0 -- so `ours` and its before share a rotation cycle and the before/after
column is a measurement and not an inference, exactly as `ours_round2` was for round 3.

A useful by-product: on the rows where the deployment rule does NOT fire, `ours` and `ours_round3` are
the SAME KERNEL, and the table's `vs round 3` column reads 0.99-1.00 there (`prefill_tp1_T8192_n8`
431.8 against 428.2, `prefill_tp1_T32768_n32` 1,495 against 1,490). That is the rotation's own noise
floor measured against itself, and it is under 1%.

Groups are seven rows, not twenty-seven: the previous pass established that a twenty-seven-row run is long
enough that a neighbour appears inside it more often than not, and a rejected lease loses everything
measured in it. Round 4 went further, to one.

```sh
# ROUND 5: ONE ROW PER LEASE, both runs inside it, all three providers in one interleaved rotation.
for r in 1 2; do
  python tools/gpu_lease.py -- python -m isoexec.ops.gdn.gdn_cpr_sm100.benchmark \
      --drive --engine cupti --providers ours,ours_round4,fla --rows decode_tp1_B1 --out run_$r.json
done
# accept when ours/fla agrees within 4% AND ours_round4/ours within 3%; otherwise retake on a fresh lease
# (round 4 ran the same shape against ours_round3; round 3 a seven-row geometry group against ours_round2)
```

**`ours_round4` TAKES ROUND 4'S OWN SELECTION RULE, NOT ROUND 5'S, and that distinction is new.** Every
previous before-column was a forced PLAN, so the rule never entered it. Round 5 refitted the prepared
mode's rule and dropped its CTA bound, so `ours` and `ours_round4` now differ in TWO ways on some rows --
the kernel and the rule -- and on four of the eighteen prefill rows the rule is the whole of it.
`benchmark._round4_rule` reproduces `3 nseq hv <= 2 SMs` and two chunks a sequence verbatim, because a
before column that mixed round 4's launch A with round 5's rule would be neither pass. The
`vs round 4` column is therefore **this pass's deployment, kernel and rule together**, which is what the
column is for.

The whole twenty-seven-row table, its two runs per row, every sample of every provider, the per-kernel
breakdown and the attempt count per row are in **`results_sm100_v6.json`**; `v5` is round 4's, `v4` round
3's and `v3`, `v2`, `v1` the passes before them. Three more files carry this pass's other measurements, so
none of them has to be re-derived from this text: **`results_sm100_v6_crossover.json`** (the 65-point
prepared / one-launch sweep the selection rule was refitted from),
**`results_sm100_v6_decode_timeline.json`** (the twenty-three-interval decode anatomy at chunk rows 0, 9, 40
and 63 for plans 4, 0, 7 and 20, including the two new CTA stamps) and
**`results_sm100_v6_padding_control.json`** (the instruction-fetch control).

`--providers` is what makes the rotation: the listed providers are measured TOGETHER or not at all, one
call each per sample in one profiler session, and only providers that shared a cycle may be compared.
The default is `ours,ours_round2,fla`; `ours_p0`, `ours_p1` and `ours_p3` force a phase-1 execution plan
and are how the deployment rule was chosen (`--providers ours,ours_p1,ours_p3,fla` on the decode rows).
`--provider` (singular) is the `--engine nsys` child's flag and is unrelated.

## Rejected variants

* **THE (chunk, KEY head) PRE-KERNEL, round 5: BUILT, GATED BIT-IDENTICAL, AND A MEASURED LOSS.** This was
  item 7 of the fourth review's ranked list and "Remaining gaps" 0b, worth "~38% of launch A's 16,014 cycles
  at `hv/hk = 2`". `k^`, `q^`, `KK` and `KQ` are functions of the KEY head and at Qwen3.5's 16/32 both
  value-head CTAs of a key head recompute all four. `csrc/prepared.cu::gdn_prep_k` is one CTA per
  (chunk, key head): it publishes the two normalized tile images and the two 64 x 64 products **in the
  m16n8k16 ACCUMULATOR'S OWN FRAGMENT ORDER**, one 32-byte record per (tile, lane) indexed by the
  (i-block, j-block) TILE so the layout is deal-independent and the read is two coalesced `LDG.E.128` a
  lane; the six `i > j` tiles the ten-tile deal proves are `+0` are zero-filled by the deal's two idle
  warps. Launch A's form 2 then evaluates neither the l2 norm nor the products and never touches `q^`, and
  `publish` carries 40.5 KB instead of 72.5 because `k^` and `q^` travel per key head.
  * **It does what it was built to do.** Launch A **226.3 -> 176.1 us** at `T = 8192` one sequence and
    **877.2 -> 659.5** at `T = 32768`; launch A at 74 registers instead of 98.
  * **And the pre-kernel costs exactly what launch A saved.** 48.1 us at `T = 8192` and 179.9 at
    `T = 32768`, so phase 1 as a whole is **224.2 against 226.3** (a 2 us win) and **839.4 against 877.2**
    (a 38 us win). The mechanism: launch A at two CTAs per SM is not arithmetic-bound, so removing a third
    of its work bought a fifth of its time, while the pre-kernel pays the full price of that work PLUS a
    64 KB publish and a launch of its own.
  * **Then launch B pays 3.7-4.5% for reading `k^` / `q^` out of a second buffer** (542.7 -> 562.9 at
    `T = 8192`, 2,160.9 -> 2,250.8 at `T = 32768`), which more than cancels it. The row goes **763.0 ->
    786.8 us** and 3,021 -> 3,097; at tp4 605.3 -> 633.4 and at tp8 580.6 -> 626.7. Four rows, one sign.
  * It stays in the build as `ops.PLANS["prepared_prekernel"]` and is gated on every prepared relation, so
    the next pass can re-measure it in the shipped rotation rather than re-derive it. `ops._use_prekernel`
    documents the numbers and returns the `hv > hk` precondition, not the decision.
* **Removing launch B's split-source penalty with a four-entry base-pointer table -- worse in BOTH forms.**
  The four bf16 tiles of the hand-off are `k^`, `q^`, `u`, `w`, consecutive in one record without the
  pre-kernel and in two records with it, so the load is two `static_tasks` loops instead of one. Replacing
  them with one loop over `const uint16_t *src[4]` should have been free -- `static_tasks` unrolls to a
  COMPILE-TIME `t = it >> 2`, so the index is constant-folded -- and **ptxas put the array in local memory
  anyway**: 32 bytes of stack on a 244-register kernel, and launch B measured **542.7 -> 570.5 us without
  the pre-kernel and 562.9 -> 593.8 with it, 5% worse both ways**. Reverted. The lesson is the one this file
  records for the third time: on a kernel at the register cap, a change that looks like pure addressing
  lands in the allocator.

* **tcgen05 (UMMA) for the chunk GEMMs, this pass.** The measured ceilings on one leased B200 are
  **551 TFLOP/s** bf16 for `mma.sync m16n8k16` against **1721 TFLOP/s** for the tcgen05 path (cuBLAS,
  `8192^3` and `16384^3`, same device, same lease) — a 3.1x issue-rate advantage. It was not built here,
  and the reason has changed shape since the measurements came in, so both versions are recorded:
  * **The premise this was first rejected on is probably wrong.** The Fable review states that
    `tcgen05.mma`'s K is fixed by the input width and is **16 for `.kind::f16` (bf16/f16)**, 32 only for
    8-bit — CUTLASS's `SM100_MMA_F16BF16_SS` atom is `M x N x 16`. The bringup document's "tcgen05's
    k-step is 32" is the 8-bit figure. **This has NOT been verified here** (no `tcgen05` code was
    compiled in this pass), and if it holds, a UMMA chain over K = 128 is eight ascending k16 steps into
    one fp32 accumulator, which is `CHAIN128`'s definition. The open question then is not "does k32
    equal two k16 steps" (it cannot) but "does one k16 step on the 5th-generation datapath give the same
    bits as one on the legacy path" — an empirical fact of exactly the kind `tests/test_mma_facts_gpu.py`
    already gates, and the same kind the sm90 package already relies on to mix wgmma with `mma.sync`
    inside one identity. **Settling that probe is the first thing to do before writing any UMMA code**,
    and it is cheap: TMEM alloc, SMEM descriptors, one 64xNx16 chain of eight steps, `tcgen05.ld`, compared
    bitwise against `mma.sync` over the same operand sets including the wide-exponent one.
  * **The reason that survives the measurements is that the 3.1x is not where the time is**, and this
    pass sharpened that rather than softening it. A full chunk now uses **18% of the tensor pipe**
    (4,900 MMA cycles of 25,642); a 3.1x issue rate on 19% of the time is 1.15x. The real argument for
    TMEM is not the issue rate at all: it is that a place to put the 128 x 128 fp32 state that is not the
    register file is the only route to a second resident CTA -- and this pass produced a second, sharper
    piece of evidence for it, which is that ptxas now SPILLS that state to local memory across phase 1 of
    its own accord, and is right to.
  * If the k16 probe FAILS, the original objection stands in full: prefill on UMMA and decode on
    `mma.sync` could not share one identity, so claim (c) would stop being structural and a second recipe
    would have to be certified.
* **~~Copying the sm90 four-launch structure~~ -- NO LONGER REJECTED: BUILT, in two launches rather than
  four (`csrc/prepared.cu`).** This entry stood for three passes on the grounds that the structure exists
  on sm90 only to keep chunk parallelism for a pack of few long sequences and costs a chunk hand-off
  workspace. Both halves of that turned out to be true and neither is a reason: few long sequences are
  exactly the rows this package lost, and the hand-off is 74,240 B per (chunk, value head), which the
  second review's correction had already put at a quarter of the 0.9 GB this file used to cite. What
  killed it twice was an ESTIMATE that lost to the baseline, and the estimate was right at the time --
  launch B at the round-2 phase-2 cost of 4.9 us a chunk is 627 us at `T = 8192`, against a 790 us
  baseline, before launch A is paid at all. The paired bf16 narrowing of round 3 and the double-buffered
  hand-off of round 4 took launch B to 4.27 us a chunk measured, and the thing became worth building.
  Two launches rather than sm90's four, because `mma.sync` lets one CTA own a (sequence, value head)
  outright and phase 2 needs no parallel output units.
* **A separate hand-written decode kernel.** Roughly 2x fewer MMA instructions per decode step than the
  shared evaluator with pruning, and a much smaller shared memory footprint — a decode-shaped layout
  comes out near 115 KB, which is the side of 114 KB that makes two CTAs resident. Rejected because a
  second evaluator is a second thing that can drift from the recipe: claim (c) would go back to being
  argued rather than structural. **The other half of the original rationale — "decode is state-read bound,
  not MMA bound" — the measurements refute.** Decode at B = 256 is latency-serialized at 1 CTA/SM, not
  bandwidth- or MMA-bound. What this pass did instead is take the pruning as far as it goes inside the one
  evaluator (value-column decomposition, k-step pruning, load pruning, compile-time row predicates), which
  is 1.3x; the remaining gap to the baseline is occupancy, and a second kernel does not buy occupancy
  without also buying a second recipe.
* **Specializing the phase-2 chains on a single live m16 tile.** For decode exactly one row block is live
  and a dedicated loop over it would drop the three dead tiles from the unrolled chains outright, rather
  than predicating them. It needs a runtime tile index into a register-resident accumulator array, which
  forces the accumulators to local memory, and the `ALL` templating already removes the predicate cost
  from the case that dominates (a prefill chunk). Not built.
* **`__noinline__` on `wy_chunk`** to stop the two `ALL` instantiations inflating one register allocation.
  Measured worse: ptxas then spills 368 and 408 bytes inside the callees on top of 96 in the kernel, where
  inlining spills 288 and 348 in total. Recorded because it is the obvious thing to try.
* **A value-row split across CTAs for decode** (sm90's `split` of 1/2/4/8). With the value-column
  decomposition this is now the natural split -- the record's `S^` image is contiguous per value slab and
  a CTA would simply own 64 columns instead of 128 -- and it is the move the direction for this pass named
  for filling the machine at `B = 1`, where 32 CTAs sit on 148 SMs. It was NOT built, and the reason is
  the measured phase timeline rather than the old one (that `B = 1` is already cheap, which at 12.5 us
  against a 1.8 us baseline it is not): a decode step spends 65% of its cycles in phase 1 --
  the loads, the l2 norm, `KK`/`KQ`, the X solve, `xu`/`xw`, `w` -- and ALL of that is value-independent
  and would be recomputed in full by every slab. Splitting the value rows four ways gives a critical path
  of `phase1 + phase2/4` = 0.74x for 4x the CTAs and 3.4x the total work. The serial phase-1 chain,
  not the CTA count, is what `B = 1` is waiting on. `choose_decode_split` returns 1 and `split` is
  accepted and ignored, for API parity. **AND THIS ENTRY DOES NOT CARRY OVER TO LAUNCH B, which is the
  fifth review's top item: a value-column split of LAUNCH B duplicates no phase 1 at all**, because launch
  B has none -- launch A already ran it -- so the argument that killed the split for decode does not reach
  it. The two changes look like one change and are not. See "Remaining gaps" 0c.

* **Removing the seven `fence.proxy.async.shared::cta` calls -- free, and therefore kept.** The reasoning
  looked sound: `ldmatrix` and `stmatrix` are ordinary warp-level shared-memory accesses, not the ASYNC
  proxy (which is what `cp.async.bulk`, `wgmma` and `tcgen05.mma` read shared operands through), and the
  ordering every phase here needs is generic-store-then-generic-load across a barrier -- which `bar.sync`
  and `bar.warp.sync` each give on their own, the PTX ISA saying every memory operation requested before
  the barrier by a participating thread is performed before it completes and is visible to the other
  participants. The fence compiles to `MEMBAR.ALL.CTA` + `FENCE.VIEW.ASYNC.S`, and two intervals looked
  like they were paying for it: `xu, xw` measured 1,096 cycles for about a hundred instructions and
  `state in, S^, open d` 2,085 on a chunk that reads no state. **Built on both halves of the A/B and
  measured: the full-chunk total went 24,611 -> 24,889 cycles, i.e. nothing outside run-to-run spread.**
  `MEMBAR.ALL.CTA` is as cheap here as `bar.sync` is (41 cycles), those intervals are waiting on something
  else, and a fence that costs nothing and might be load-bearing stays. Recorded so nobody pays to
  rediscover it.
* **A column deal for the u / w chains on a single-live-j-block call.** Every decode step, and the tail of a
  chunked prefill more often than not, has its live rows inside ONE 16-row block, and under the standing
  deal that leaves six of eight warps idle: only the two warps holding the live j-block have `jneed`, each
  running a 64-column chain. Dealt by columns instead -- warp `w` takes the one live j-block and columns
  `16 w .. 16 w + 16`, eight warps on a quarter of the MMAs and a quarter of the B fragments each, the
  k-step bound unchanged -- `u, w` fell from 1,462 to 1,233 cycles on a decode step at row 9 **and the step
  got 3.8% slower** (18,178 against 17,511 cycles; 13.55 against 13.14 us of kernel time). The decode kernel
  went from 146 to 154 registers and its phase-2 and wait intervals grew by about 2,300 cycles between them.
  Removed. Same lesson as the plan selection: on a kernel with two warps per sub-partition, an execution
  change that adds code pays for it somewhere no phase timeline names.
* **Both of round 3's phase-1 choices, ON DECODE -- still rejected after the predication, and the reason
  the third review gave is no longer the cause.** They are kept for prefill and switched off for a decode
  step. Round 3's reading was that ptxas if-converts `slab.cuh`'s phase-2 chains differently under the
  control-flow graph the deal creates; round 4 wrote the guard as an explicit `@p` operand so the
  heuristic has nothing to convert, AND found that on the current code the flip had already gone (208
  instructions / 1 `BRA` at plan 0 against 209 / 1 at plan 1). With both, the deal plus the widths still
  measure **12.27 us against 11.63 at `B = 1` and 79.89 against 78.27 at `B = 32`**, and **553.4 against
  566.4 at `B = 256`** -- a loss at small batch, a win at large. What is left of the explanation is the
  static size of the region the deal itself changes, `KK/KQ -> L, M` at 588 -> 920 instructions on a
  5,416-instruction kernel that makes ONE cold pass, which is the instruction-fetch claim this file
  WITHDREW in round 3 and which is therefore not a claim it may make again without the control the third
  review named: pad the plan-4 decode kernel with never-executed code and time it. Nobody has run it. The
  rule stands on the measurement, not on an explanation, and the bit gate is what makes that legitimate.
* **Letting the prepared mode take a wide grid.** It loses: prepared / one-launch is 1.07 at 128 CTAs,
  1.06 at 256 and 1.15 at 1024. Launch A pays the chunk grid's wave count whatever the sequence count, so
  once the one-launch grid is itself several waves the split buys nothing and costs a full extra pass over
  72 KB a chunk in each direction. The rule's bound is set from those numbers.
* **Windowing the prepared mode's workspace.** The hand-off is the whole call's chunks at once -- 1.2 GB
  at `T = 32768`, 16/32 heads -- and a window would bound it. It was not built: a window serializes launch
  A against launch B without making either narrower, and the rows this mode exists for are the ones with
  the FEWEST sequences, where the workspace is smallest per token of useful parallelism. `PREP_BUDGET_BYTES`
  (4 GiB) sends anything larger back to the one-launch kernel instead, which is a correctness-free
  fallback because the two are bit-identical.

## The Fable scheduling reviews

### First review (round 2)

A Fable subagent was given this kernel, the sm90 predecessor, the measured ceilings, the ptxas report and
my own analytic model, and asked to attack the model rather than the code. What it changed:

**Three things it found that were simply wrong here**, all now fixed or corrected above:
1. The S^ prefetch did not overlap anything — it shared one `cp.async` commit group with the row loads and
   was drained before the l2 norm, while this README claimed the overlap. Fixed (two commit groups); the
   timeline now shows 63 cycles on that wait.
2. The occupancy wall is the **register file** (255 x 256 = 65,280 of 65,536), not shared memory. No
   shared-memory budget makes a second CTA resident. The README said shared memory.
3. `tcgen05.mma`'s K for bf16 is 16, not 32 (see "Rejected variants"), which changes the whole shape of the
   identity argument against UMMA. Unverified here, and the probe that settles it is now the top item.

**Where it corrected my model:** the per-chunk MMA work is 5.77 M MAC (2,816 `m16n8k16`), not 5.2 M
(after this pass's k-step pruning it is about 2,500 `m16n8k16`); KK and
KQ are **not** shared across the value heads of a key head in this kernel (every value-head CTA recomputes
them and the l2 norm — 18% of the MAC at 16/32); the KK/KQ phase is shared-memory-pipe bound rather than
tensor bound, so fragment count is its cost (fixed: KK and KQ now share their A fragments); and the decode
bandwidth argument in this README was wrong — a CTA has bytes in flight only during its load phase, so at
1 CTA/SM the memory duty cycle is ~30%, decode is latency-serialized, and 55 waves x per-CTA latency is the
model. The measured 907 us at B = 256 against a ~65 us bandwidth floor confirmed its version, not mine --
and 644 us after this pass, with the traffic unchanged, confirms it again.

**Its ranked recommendations**, which are this package's performance roadmap:
1. Split the `cp.async` commit groups. **Done this pass**; the timeline confirms it.
2. Instrument a per-phase `clock64()` timeline and measure decode at B = 1 and B = 256. **Done this
   pass**; it is the table above, and it is what reframed everything else.
3. Double-buffer k / q / v across chunks (+48 KB). ~15% on multi-chunk prefill. Low risk. **Not done**,
   and the new timeline argues against it: the intra-chunk waits are 486 and 68 cycles of 27,000, and at
   190 KB the second buffer no longer fits under 228 KB without displacing something.
4. Merge the KK and KQ loops to share A fragments. **Done this pass.**
5. Port the sm90 **prepared two-launch** structure (chunk-parallel WY, then one CTA per (sequence, head)
   streaming those tiles with the state in registers), windowed to bound the workspace, selected on host
   lengths when `nseq * hv` is under ~2 waves. Its estimate is 2-3x on every single-sequence row and every
   tp8 prefill row — the rows this package loses worst — and the identity argument is already made on sm90,
   because the hand-off tiles are the bf16 values the recipe already rounds. Not done.
6. The tcgen05 per-k16 bit-identity probe. **Still not done** -- no `tcgen05` instruction has been
   compiled in this package, so the recipe stays `sm100_cpr_v1` and no `sm100_cpr_v2` question has
   been opened. Nothing about UMMA should be written before it, and the second review below argues
   it is not the next thing to write anyway.
7. k-step pruning in the u / w and M d chains (`xu_ji = 0` for `i > j`, so block `b` needs only
   `ks <= b`). **Done this pass**, and it is not only for partial chunks: the bound is a property of the
   j-block, so a FULL chunk runs ten k-steps instead of sixteen in u / w and twenty instead of thirty-two
   in M d. `tests/test_mma_facts_gpu.py` gained the A-slice form of the skip fact as a gate.
8. Defer a chunk's output chain into the next chunk's phase 1 so it runs on the warps the X solve leaves
   idle. ~10-14% on full chunks, medium-high risk. Not done.
9. A phase-2 decomposition giving each warp 16 **value** rows instead of 16 token rows, so a one-row call
   spreads over all eight warps. **Done this pass** -- and on its own it was worth almost nothing (decode
   16.35 -> 15.94 us, prefill 611 -> 661, i.e. WORSE), because the delta phase turned out to be bound by
   thirty-two scalar swizzled shared reads per thread and by the runtime row predicates the new shape
   introduced, not by warp count. It became a win only once those two were fixed (fragment reads,
   compile-time predicates). Recording that order matters: the decomposition was necessary and nowhere
   near sufficient, and the first measurement of it would have read as a refutation.

**What it said not to do:** a producer warpgroup with `setmaxnreg` (no work for it that `cp.async` does not
already do asynchronously, and no registers for a third warpgroup); TMA tensor maps for q / k / v (no win
at 48 KB per chunk, and a per-call tensor map complicates graph capture); a DSMEM cluster split of one
(sequence, head); two CTAs per SM of this kernel (impossible by registers); and a value-row split across
CTAs that redoes the WY work per slab (1.5x for 1.8x the work). The new timeline agrees with the last of
these and sharpens it: 65% of a decode step is value-INDEPENDENT phase-1 work that every slab would
recompute.

### Second review (round 3's input), whose ranking round 3 followed

A Fable subagent was given the new code, the new twenty-one-phase timeline, my resource model and my
ranking, and asked to break them. It did, in five places that matter.

**1. The binding resource is the SHARED-MEMORY pipe, not the tensor pipe, and the "18% of the tensor
pipe" figure above is therefore the wrong denominator.** `mma.sync` shares no operand between warps: every
warp re-reads the A fragment it needs. Counting `ldmatrix` bytes from the code, a full chunk moves about
**736 KB** of fragments -- KK/KQ 98 KB, u/w 102, the delta chain 160 (W 16 KB x 8 warps plus S^ 32), the
boundary 144, the output seed 160, M d 56, the u fragments 16 -- which at an inferred 128 B/cycle/SM is
**~5,750 cycles**, plus ~1,400 for the X solve's float4 traffic and ~1,000 for the tile stores. So the
kernel is at roughly **30% of the LSU**, and two phases are already at 72% of their own LSU floor: the
delta chain (1,787 measured against a 1,280 floor) and the output seed (1,759 against 1,280). **Those two
cannot be made faster by adding warps, and any decomposition that adds fragment traffic makes them
slower.** That is a sharper statement than anything in this README before it, and it is what rules out the
8-value-column variant of a 512-thread CTA (every warp would then read the whole A tile, taking the delta
chain from 160 KB to 288).

**2. My two-launch estimate was wrong by 4.6x, and the two-launch structure is the only path to the
single-sequence rows.** I compared "28 waves of phase-1 latency" against "128 serial chunks" as if they
were the same width; a wave is 148 CTAs and the serial chain is one. Its arithmetic: launch A for
`T = 8192`, one sequence, is 4,096 CTAs = 27.7 waves x ~10.5 us = ~290 us at 1 CTA/SM, or 150-200 at
2 (a phase-1-only CTA holds no fp32 state, ~120 registers, ~110 KB); launch B is 128 chunks x ~5.5 us =
~700 us; total ~900-1,000 us against 2,098 today and a 783 us baseline. The hand-off is 72 KB per (chunk,
head) = 0.6 GB read and written at `T = 8192`, about 85 us of HBM time and much of it L2-resident -- an
order of magnitude less than the 0.9 GB this README used to cite, because it counted tiles the prepared
form does not need to hand off. **A single-launch kernel has a hard floor of (chunks) x (full-chunk
latency): even a 512-thread 20,000-cycle chunk leaves `T = 8192` at 1.45 ms.**

**3. TMEM does not buy a second resident CTA, so my argument for it was wrong too.** Shared memory is an
independent wall: two CTAs need 114 KB each and the 64-row tile set is 120 KB before any scratch. What
tcgen05 would actually buy is the `ldmatrix` traffic of finding 1 above -- UMMA reads shared-memory
operands directly -- on the ~10,000 cycles of MMA phases. The case for TMEM *as storage* survives on its
own terms and is item 2 of its ranking.

**4. The `boundary state` interval of the timeline is not to be believed.** It issues four k-steps of nine
`ldmatrix` and sixteen MMAs per warp, structurally the same size as the delta chain at 1,787 cycles, and
the table above reports 52. Its cost is retiring inside a later interval. The same effect inflates
`deltas: u, d, d~ store`. Take the phase TOTALS as sound and individual phase-2 intervals as indicative.

**5. The bit-identity battery is STRUCTURALLY BLIND to a wrong k-step prune.** The prune is a function of
the tile and not of the call, which is exactly what makes every call shape agree -- and therefore what
makes the cross-shape tests unable to see it if a skipped step were not free. The `+-1.5e-2` float64
comparison cannot see a last-bit change either. The A-slice fact is now measured end to end
(`tests/test_mma_facts_gpu.py`), which is the part that matters; what is NOT in place, and should be, is a
`GDN_NO_PRUNE` build that keeps every k-step and is bit-compared against the pruned one once on the
existing fixtures. It also notes that the transpose fact is used on SEEDED chains (the boundary and output
chains) while the test seeds `+0`, and that the "q^ garbage is discarded" argument is untested against
NaN/Inf specifically (mode 4 uses finite garbage; a fresh CTA's stale `q_` rows can be any bit pattern).

**What it agreed with:** the `rmax` bound against the pruned chains, the X upper-block zero loop, the P
rows of a partial open block, the `keep_open` paths, "registers unchanged" for the re-decomposition, the
soundness of the A-slice derivation, and that `tcgen05.mma`'s K for bf16 is 16.

**On the spill (my question 3), it declined to agree.** My reading -- ptxas parks the idle state across
phase 1 -- fits two data points (288 B is 64 floats plus eight; 2,186 cycles in `state in` on chunk 0). Its
competing reading fits at least as well: the `ALL` instantiation unrolls the X and l2 loops, ptxas hoists
loads to cover their latency, blows through 255 and spills the hoisted loads or the tree partials. The
decode kernel's 133 registers are explained without any parking story, since `nch = 1` leaves no state live
across phase 1. **`cuobjdump -sass` settles it in an hour and nobody has run it**: `STL` at the top of
`wy_chunk` with `LDL` at the boundary chain means parking, `STL`/`LDL` inside the P loop means thrashing.

**Its ranking, which is this package's roadmap now:**
1. **A phase-1 efficiency pass at 256 threads.** Its floor table puts phase 1 at ~19,200 cycles against
   ~7,300 of resource floors and phase 2 at ~9,000 against ~4,700, so **the 11,000-cycle gap is in phase 1
   and it is a compiler-and-placement problem, not an occupancy problem.** Concretely: read the SASS first;
   re-write the `T16` tree of the X earlier-block step as a streaming reduction (same two operands per
   `fadd`, so bit-identical, but the live set drops from 64+ registers to ~20 and the loads can run ahead)
   for 6,157 -> ~2,500; find out why sixteen l2-norm folds cost 3,403 cycles before touching them; deal the
   `KK`/`KQ` tiles as ten upper-triangle (i16, j16) tiles 3/3/2/2 across sub-partitions. Estimate -5 to -6k
   per full chunk. **Two items of this list are DONE this pass** (the L/M scatter gated on `dneed`, and the
   u/w j-block deal made complementary across sub-partitions), and they are in the numbers above.
2. **Park the fp32 state in TMEM with `tcgen05.st`/`tcgen05.ld` and no UMMA.** 128 lanes x 512 columns x
   32 bit; warps `w` and `w+4` share a lane quadrant and take columns 0 and 64, so one 128-column
   allocation holds the whole state. Pure storage, bits untouched, no recipe change, and independent of
   `tcgen05.mma`. ~3% direct, and 64 registers of scheduling room for item 1.
3. **The prepared two-launch mode for under-filled grids**, selected when `nseq * hv` is under about two
   waves. 2.1-2.3x on every single-sequence row, and the identity argument is already made on sm90.
4. **512 threads, PAIRS only** (`vg = w >> 1` owns sixteen value columns, `w & 1` splits M), after 1 and 2,
   for about -15% of whatever remains and nothing on decode.
5. **Defer the output chain into the next chunk's X window** on the warps the solve leaves idle
   (+40 KB for the previous chunk's `q^`, `M` and `d`): ~-13%. Its budget of 214 KB was computed against
   the 174 KB this kernel had when the review started; at 190.25 KB it is 230 and over the 228 an SM has,
   so it would have to displace something -- the delta tile back into the union, which costs the prefetch
   that bought it, or the X and P scratch.
6. **Decode occupancy**: decode holds no fp32 state (133 registers), so its wall is shared memory alone.
   Reading the S^ B-fragments straight from a fragment-ordered record image drops `sh_` (-32 KB) and moving
   `u`/`w` into the slab region with one CTA barrier drops another 32, reaching ~110 KB and two CTAs per SM
   -- against the 174 KB of the code it read, so from 190.25 the delta tile goes back into the union too
   (a decode step has one chunk, so it has nothing to prefetch across) -- worth ~1.6x at `B >= 64`. `B = 1` barely moves, because a one-token step cannot hide ~2,000 cycles of
   global latency.

**What it said not to do:** the 8-column 512-thread variant; a 512-thread two-head CTA to share `KK`/`KQ`
(316 KB does not fit, and it halves the CTA count on exactly the under-filled rows -- a two-CTA cluster
sharing them over DSMEM would save ~10% at high risk, parked); cross-chunk double buffering now (the
measured waits total 554 cycles, 2%, upper bound ~6% -- do it inside launch B of item 3, where it is free);
UMMA now; more k-step pruning; and anything that puts a runtime predicate back between two dependent MMAs
or shuffles.

### Third review (round 3)

A Fable subagent was given this pass's code, the before/after timeline, the plan-selection finding and my
resource model, and asked to break them. It broke two of the three things I was most confident about.

**1. It could not break the streaming T16 regrouping, and said why in detail.** Every pairing checked
against `p_entry`: same operands in every `fadd`, same seed and operand roles in the chains, the
constant-`+0` groups are the same leaves the old tree computed, `add.rn.f32` may not be contracted or
reassociated by ptxas regardless of `--fmad`, and `add.rn.f32` canonicalizes NaN so a NaN payload cannot
distinguish them either. Its one residual is procedural: nothing gates that a future edit keeps the
property, and a `GDN_T16_REF` build bit-compared once would -- the same shape as the `GDN_NO_PRUNE` build
that is still missing.

**2. MY CODE-SIZE EXPLANATION FOR THE DECODE REGRESSION IS WRONG, and the SASS says what is really
happening.** Per-phase static instruction counts between the tick sites, decode plan 0 against plan 1:
`KK/KQ -> L, M` 598 -> 2,459 (six bodies, one executes, as expected) -- and then **`deltas: W S^T chain`
205 instructions with 1 `BRA` -> 328 with 25 `BRA`**, and `outputs: seed chain` 244 -> 300. Every other
region is identical within sixteen instructions. **The deal changed two phase-2 regions it has nothing to
do with.** In plan 0 the delta chain is straight-line predicated code -- `LDSM  @!P3 LDSM  @!P3 HMMA HMMA
@!P4 LDSM  @!P4 HMMA HMMA` with the addresses hoisted into immediates. In plan 1 ptxas turned the same
`if (!ALL && !mneed[m]) continue;` into **a branch per (k-step, tile)** with the address rematerialized
inside each block. That is this file's own catastrophe -- a runtime predicate between two dependent MMAs --
produced by an if-conversion heuristic flipping under a different control-flow graph, not by the source.
My own decode timeline agrees and I had not read it that way: at row 9 the three phase-2 intervals grew by
+454, +231 and +222 while `KK/KQ` fell by 1,637.
*What was done about it:* the deal was rebuilt with RUNTIME tile coordinates and `NMT` alone as a template
parameter, which is two instantiations instead of six (decode SASS 126.0 -> 99.8 KB). Fable said not to
build a runtime version, but its objection was to a runtime TRIP COUNT on the `mt_` loop, which this is
not. Its own remedy -- explicit `@p` predication on the phase-2 chains through inline PTX, so ptxas cannot
if-convert them the wrong way -- is the real fix and is NOT built. The deployment rule stands until it is.
*The claim the README used to make -- that a third more SASS is a third more instruction fetch on a
single-pass kernel -- is withdrawn.* Fable's control for it, which nobody has run, is to pad the plan-0
decode kernel with ~40 KB of never-executed code and time it.

**3. The l2 norm is not near the recipe's floor; it is near the floor of SCALAR CONVERSIONS, and so are
five other phases.** This is the pass's largest finding and it came from this review. The kernel was doing
about **930 scalar `F2F.BF16.F32` per thread per chunk** (nvcc had pattern-matched the packed form just 37
times), and narrowings share the SM's quarter-rate XU unit with `expf`'s `MUFU.EX2`. At 16 results a clock
an SM, a warp-wide narrowing occupies its sub-partition's XU for eight cycles, and with two warps per
sub-partition that is a floor of 512 cycles for `xu, xw`, 1,024 for `u, w`, 1,024 for the S^ rounding,
1,024 for the delta store and 1,536 for the l2 norm -- against 1,096 / 1,459 / 2,085 / 1,318 / 3,404
measured. That is the timeline's recurring "sixty warp instructions taking 1,200 cycles" pattern, phase by
phase, and **my previous two readings of those phases (dependent-load latency, then `__frsqrt_rn`) were
both looking at the wrong pipe.** *What was done about it:* `recipe.cuh::rn2` and the paired entry forms
(see "What this pass changed"), which took the prefill kernel from 928 `F2F` + 37 `F2FP` to **0 `F2F` +
437 `F2FP`**.

**4. The spill is thrashing in the l2 norm, not the state being parked -- which settles the second
review's open question in its favour.** Static attribution of the 70 `STL` / 149 `LDL`: 63 `LDL` at the
`ALL` l2norm call, 21 inside `l2norm_rows`, 14 at its store-back, 52 `STL` inside `rn()` -- the l2 norm's
own `x[8][4]` and row pointers -- and only about 27 `LDL` of state-shaped values. So TMEM-as-storage is
worth **-500 to -1,000 cycles**, not 3%, and its real value is register room rather than the round trip.
*Confirmed by construction:* the paired narrowing alone took the spill from 280 stores / 604 loads to
**108 / 212**.
It also corrected me on `state in, S^, open d`: at 2,085 cycles it is not a state cost at all, it is 64
scalar narrowings (1,024 XU cycles) plus the CTA barrier at the end of `u, w`.

**5. The two-launch estimate the previous review gave LOSES to the baseline, and it said so.** Launch B is
128 chunks x today's 4.9 us of phase 2 = **627 us**, so the predecessor's 900-1,000 us total is a loss
against a 783 us baseline and the README should have said so. Its own arithmetic: launch A at 1 CTA/SM is
27.7 waves x 9.1 us = ~252 us, and two CTAs/SM is reachable (a phase-1-only CTA is 158 KB as the tiles lie
today; overlaying u/w on the dead L/X/P and reusing q^'s 16 KB after the norm gets under 114 KB, registers
~140-150 without the state). The prize it identified is that **launch B's serial chain is only S^ rounding
-> delta chain -> d~ -> boundary chain**; the seed and `M d` chains are OFF the recurrence and, with no
phase 1 between chunks, overlap the next chunk's delta chain. Tensor floor ~1,250 cycles a chunk, realistic
~2,500-3,000 = 1.5-1.7 us **after the conversion fix**, so ~220 us for launch B and **~400-450 us total,
0.5-0.6x of baseline**. Without the conversion fix it is ~800-900 us and not worth building. It also notes
that `k^`, `q^`, `KK` and `KQ` are per KEY head and every value-head CTA recomputes them, so a
(chunk, key head) pre-kernel would cut launch A by a third at tp1.

**What it agreed with:** the T16 bit-identity, that the fence experiment's null result is consistent with
the XU model (those intervals wait on conversions, not `MEMBAR`), that `boundary state` and
`outputs: seed chain` moving by 488 and 434 in opposite directions is retirement drift and neither is to be
read alone, and that `X: earlier blocks` is genuinely hard at 256 threads.

**Where it disagreed with my floor for `X: earlier blocks`:** it showed ptxas already software-pipelines
the loads (steady-state `L1 F3 L1 F3` with ~10 loads of lead), so the 3.4x gap is NOT exposed latency --
which is what the predecessor's rewrite was meant to buy, and explains why 6,157 went to 4,410 rather than
2,500. Its candidate floor is the shared-memory pipe under the assumption that an `LDS.128` costs four
quarter-warp phases whatever the address duplication: 320 / 960 / 1,920 cycles for the three rounds,
~3,450 with barriers, within 25% of the measured 4,410 -- and it fits `X: diagonal blocks` too. **The
microbenchmark that settles it** (one warp, 10k `LDS.128`, all lanes the same address vs 12 distinct vs 32
distinct) was not run. If the four-phase model holds, the remedy is register blocking over ROWS, not
columns: a thread owning two j-rows by four columns reuses each X quad across its rows, taking round 3 from
~1,900 to ~900, bit-identical. Its second lever is to give rounds 1 and 2's idle warps the later blocks'
early T4 groups, whose rows are already final -- same leaves, same pair adds, 6-9 KB of scratch out of the
38 KB unspent.

**Its ranked list, and what round 4 did with it:**
1. **Conversions off the XU pipe: -2,000 to -4,500 a chunk.** DONE in round 3 (item 3 above); what remains
   of it is to confirm with `smsp__inst_executed_pipe_xu` that `F2FP` is not itself XU-bound. STILL NOT
   CONFIRMED.
2. **Decode: explicit `@p` predication on the phase-2 chains**, then ship the deal to decode: the 74%
   `KK/KQ` cut, ~-1,600 cycles a step, and the deployment rule disappears.
   **ROUND 4: the predication is DONE and worth 1.02x-1.05x; the second half did NOT follow.** The
   if-conversion flip this item rests on had already gone (208 instructions / 1 `BRA` at plan 0 against
   209 / 1 at plan 1 on the current code), the deal still costs a decode step 4-5% at small batch with
   the predication in, and the deployment rule stands. See "Remaining gaps" 0e for the one control that
   would explain it and has not been run.
3. **The `G serial chain`** (386 cycles, one thread, seven warps idle) moved above `cp_wait<1>` onto the
   641-cycle load wait; `lg` is ready and it needs a 64-thread named barrier. -386, trivial.
4. **l2 norm**: one `__frsqrt_rn` per warp instead of 32 redundant ones (lane `r` takes `ss[r]`, eight
   shuffles back), -400 to -500; and the k and q folds interleaved in one `l2norm_rows<16>`, -300 to -600.
5. **`KK/KQ`**: the critical sub-partition's warps do 48 `expf` a thread in the scatter; warps 6 and 7 have
   no tiles and could write those `dec` values into 6 KB of free shared memory during the MMAs. -400 to -700.
6. **`X: earlier blocks`**: -1,000 to -1,900, after the `LDS.128` microbenchmark says which lever.
7. **TMEM parking**: -500 to -1,000, after 1 and 4.
8. **The two-launch structure**, then 512 threads. **ROUND 4: the two-launch structure is BUILT and it
   was the most valuable item on this list by a wide margin** -- eighth place is where it sat because the
   estimate attached to it lost to the baseline, and the estimate was right about the kernel it was made
   for and wrong about the kernel that existed a pass later. 512 threads is untouched.

**Two more things it found that are not on the list** -- the first of which round 4 fixed, and the count
was already stale when it was written (the round-3 build's decode kernels carry about 20, not 100; plan 4
carries **4**): `deltas: u, d, d~ store` carried **100 `BRA` in every decode kernel** from the lane-divergent per-element `i < r_lo` / `i >= r_hi` tests, which should compute all
three candidates and select (this pass halved the count by pairing, since a pair shares its row test, but
did not remove the branch); and the decode half of the execution-plan gate runs at 16/32 only where the
prefill half covers four geometries.

### Fourth review (round 4)

A Fable subagent was given this pass's code, the prepared mode's design and measurements, the `@p`
predication and my three explanations of it, and asked to break them. It broke two of the three, found
the coverage hole in the battery, and named one hardware fact the whole prepared mode leans on that
nobody had measured. It could not find a race.

**1. My phase 1 / phase 2 split was wrong by one interval, and the prepared mode's model rests on it.**
`state in, S^, open d` is tick 13 -> 14, which spans the last line of `wy_chunk` and `slab_step`'s
`S^ = rn(S)` prologue: it is phase 2. Corrected, a steady chunk is **16,014 / 7,744, a 67/33 split and
not 74/26** -- and therefore **launch B carries NO overhead** (7,744 cycles = 4.33 us predicted against
4.27 measured; the double-buffered hand-off is fully hidden) while **launch A carries 2.45 us a CTA, not
the 1.6 I claimed**. It then told me where the 2.45 goes, from the SASS: a **three-deep dependent global
chain** before any `cp.async` can issue (`cseq[slot]` -> `slot_in[n]` -> `pos(si, h)`, 338 instructions
and 1,800-2,700 cycles at 148 concurrent CTAs), which launch A pays ONCE PER CHUNK where the one-launch
kernel pays a two-deep one once per sequence; then `publish`'s 18 `LDS.128` + 18 `STG.128` a thread with
nothing to overlap; then CTA turnaround at one CTA per SM. The diagnostic it proposes is a `%globaltimer`
+ `%smid` stamp at entry and after `publish`, which separates all three.

**2. THE PREDICATION DID NOT CHANGE WHETHER THE CHAINS ARE PREDICATED, ONLY WHEN PTXAS SEES THEM AS ONE
BLOCK -- and my 240-register reading, while right about the mechanism, missed what it forecloses.** Every
decode kernel in this build, plan 0 included, already carries **230 `@p`-guarded `LDSM`/`HMMA`**: plan 0's
delta chain is `LDSM / @!P0 LDSM / @!P3 LDSM / @!P4 LDSM / @P5 LDSM / @!P0 HMMA / ...` with the four tile
predicates. So the `@p` rewrite changed no instruction's predication. What it changed is the scheduling
window: in plan 0 the A fragments cycle through ~40 registers one k-step ahead of their MMAs; in plan 4
the chain's 32 `LDSM` go into **distinct registers R80..R219**, three to four k-steps ahead. That is the
+94. *What follows, and I had not drawn it:* **240 x 256 x 2 = 122,880 of 65,536, so the predicated decode
kernel cannot be two CTAs per SM at any shared-memory footprint**, which is the third review's
decode-occupancy item (~1.6x at `B >= 64`, the largest decode lever there is). It asked for the control
that separates "the win was the branches" from "the win was the hoisting". **I built it and it is
decisive**: an instantiation capped at 128 registers by `__launch_bounds__(THREADS, 2)` spills 544 bytes
and measures **14.53 / 114.7 / 847.9 us at B = 1 / 32 / 256 against plan 4's 11.44 / 79.95 / 567.2, 27%,
43% and 49% SLOWER** (one rotation of a throwaway build, since the second `__launch_bounds__` argument
changes the codegen of every kernel in the file and cannot ship beside this table). **The hoisted
schedule is load-bearing and the decode-occupancy route is closed for this evaluator**, not merely
blocked on shared memory: two CTAs would have to overcome a 1.3-1.5x per-CTA penalty before the second
one bought anything.

**3. It could not break the prepared mode, and it walked every pair to say so.** Launch A's CTAs write
only their own hand-off slot and, for the one CTA per (sequence, head) with `g.last() && !g.complete()`,
their own carry; `keep_open` is compiled out by `PREP`; the `SAVE` writes are never instantiated; every
other global access in `wy_chunk` is a read, so a FORK (two sequences reading one input slot) is
read/read. It checked the five record sections launch B writes against the one-launch `keep_open` line by
line, including the `jf` a multiple of 16 case (both sides empty). It checked the grid bound
(`chunks_of(len, j0) <= len//64 + 2` and `sum floor <= floor sum`, so `T//64 + 2 nseq` is tight but
valid) and the binary search against empty sequences in first, middle and last position. Two exposures
rather than bugs: a `cu_seqlens` describing more tokens than `T` reads `hand` out of bounds instead of
the input tensors, which is the same caller error with a different victim; and a FORCED `plan=11` with
`nseq > 12,288` would fail to launch the plan kernel, whose dynamic shared memory is `nseq * 4` bytes
with no opt-in (unreachable through the rule).

**4. The bit-identity argument leans on a hardware fact that was asserted and never measured, and the
prepared mode is what makes it load-bearing.** Stale bits in the one-launch kernel are the previous
CHUNK's own tiles and are finite; in launch A they are a fresh CTA's predecessor, whose `q^` rows are a
previous CTA's fp32 `X` or `L` scratch reinterpreted as bf16 pairs and are **routinely NaN**. The
argument needs "a NaN in A row `i` reaches D row `i` and no other row", which `chunk.cuh` states and
`tests/test_mma_facts_gpu.py` did not check -- the measured fact next to it is the weaker "a FINITE junk
operand is irrelevant". **Added this pass**:
`::test_a_nonfinite_a_row_reaches_only_its_own_output_row`, NaN / +Inf / -Inf in rows 0, 7 and 15 at
K = 64 and 128, the other fifteen rows compared bitwise. It passes, and the battery could not have seen
this by luck because `torch.empty` and stale shared memory usually hold benign bits.

**5. The prepared coverage stopped exactly where the rule does.** `_use_prepared` needs `T >= 128 nseq`,
so none of the claim-(d) shapes in `test_splits_and_slots_gpu.py` -- the fork, the empty sequences, the
stateful `T = 0` pack, the 0xFF-poisoned pool -- took the prepared path. **Added this pass**:
`::test_the_prepared_mode_on_the_composition_shapes_the_rule_would_decline` forces all four through
`plan=11` and compares outputs and records against the one-launch kernel.

**6. It corrected my language about the selection rule**, which is the item above in "The prepared
two-launch prefill": the rule reads batch composition, so the "not request-varying" argument `ops.PLANS`
rests on may not be borrowed for it, and the bit gate is the whole licence.

**What it agreed with:** that launch B carries no hidden cost (its own arithmetic, not mine), that
scoping the predication to decode is right and that `__noinline__` or a `"memory"` clobber would not
help the prefill, that the grid bound and the chunk table are correct, and that the prepared mode's
hand-off argument -- a copy is not a rounding -- holds.

**Its ranked list, which is this package's roadmap now** (estimates for tp1, `T = 8192`, one sequence:
today 866 us = plan 2.4 + A 315 + B 547, baseline 788):
1. **Launch A at two CTAs per SM.** Registers are already 102-106. Overlaying `u`/`w` on the dead
   `L`/`X`/`P` (37,888 B, and `X`'s last reader is `xu`/`xw` behind a barrier) reaches **112,896 B**
   without touching `q^` -- one change required, moving the carry's X/P copy out of `publish` and into
   the `keep_open` site under `PREP`, since `publish` would otherwise read bytes `u`/`w` had destroyed.
   Launch A 315 -> ~200-230 us; `T = 8192` one sequence to parity, `T = 32768` to ~3,000 against 2,959.
   Low-medium risk. (My own version of this reached the same budget by publishing `q^` early; its
   overlay is cheaper.)
2. **Launch B's critical path.** The seed chain reads the SAME `S^` B fragment as the delta chain
   (`slab.cuh` loads `frag_b2(b, sh, v0, 16*ks)` in both), so the two can be fused into one k-loop with
   eight accumulators a step -- same chains, same k order, same seeds, and -32 KB of fragment traffic a
   chunk. Interleave `M d` with the boundary chain; issue `outputs out` after the next chunk's load.
   7,744 -> ~5,800-6,200 cycles a chunk, launch B 547 -> ~410-440. Risk: launch B is at 243 registers
   already. Medium. **After 1 + 2: `T = 8192` one sequence ~620-680 us, 0.8-0.86x of the baseline.**
3. **A per-slot chunk record from the plan kernel** ({n, k, cs, len, j0, si, so}, one 32-byte load)
   replacing launch A's three-deep dependent chain. -0.7 to -1.0 us a CTA; thirty lines, no risk.
4. **Measure the untimed part of a decode CTA** (see below), then L2-prefetch under the `pos` round
   trip: -3 to -7% at `B = 1`, -15 to -40 us at `B = 256`.
5. ~~The 128-register decode experiment~~ -- **DONE this pass, negative** (item 2 above).
6. **Fuse the decode seed and delta chains** as in 2: -800 to -1,100 cycles a step, but it will spill at
   240 registers, so it depends on what item 5 found (and item 5 says the registers cannot be given up).
7. **The (chunk, key head) pre-kernel** for `k^`, `q^`, `KK`, `KQ` (`L` and `M` stay per value head,
   since `beta_j` and `G` are per value head): ~38% of launch A's 16,014 cycles at `hv/hk = 2`, for one
   more launch and 64 KB more traffic per (chunk, key head). -40 to -60 us after item 1.
8. **Ship plan 7 to decode at large batch** (it wins 2.3% at `B = 256` and loses below), after the cause
   in 0e is named. A rule on `N` is an execution choice under the same licence as `PLANS`.
9. Windowing the workspace: memory only, no speed. 10. TMEM parking and 512 threads, last.

**And one thing it found that is not on the list: a decode step spends 1.5 to 3.7 us OUTSIDE the
twenty-one ticks, and every decode model in this file is built on the ticked cycles alone.** At `B = 1`
the row-9 total is 14,128 cycles = 7.9 us against 11.63 us measured; at `B = 256`, 566.4 us over 56 waves
is 10.1 us a CTA-wave against ~8.7 ticked, so **~1.5 us a CTA survives when launch and drain are
amortized**. In the SASS that is 298 instructions before the first `LDGSTS`, containing the two-deep
`slot_in[n]` -> `pos(si, h)` chain, plus the `pos` store after tick 21. The 1.3x-1.55x "chain floor"
figures above and the 55-waves model are therefore both optimistic about what the kernel controls. Ticks
at entry and after the `pos` store would settle it in an hour. **ROUND 5 BUILT THEM** (`GDN_STAMP`, timeline
slots 22 and 23) and the answer is that only **0.65-0.75 us of prologue and 0.08-0.11 us of epilogue** are
inside the CTA; the remaining 2.3-3.6 us is launch and drain, which the kernel does not control. See "The
decode floor".

### Fifth review (round 5, this pass)

A Fable subagent was given this pass's code, the two-CTA overlay, the pre-kernel, the fusion, the refitted
rule and my model of launch B, and asked to break them. **It broke the model, and that is the pass's most
valuable finding**; it also falsified two claims in this file, corrected two of my instruction counts,
proved the overlay and the head-0 induction correct, and found a coverage hole of the same family as round
4's. It read only the SASS and the sources; it took no lease.

**1. MY MODEL OF LAUNCH B WAS WRONG IN THE PART THAT MATTERS, AND THE CONSEQUENCE IS THE LARGEST UNBUILT
ITEM IN THE PACKAGE.** I wrote that launch B's 4.2 us a chunk "is a per-warp dependent-chain LATENCY and
not a throughput, so more CTAs do not shorten it", and used that to close the value-column split. It
measured the phases against their own latency floors instead: the fused loop's floor is eight k-steps of
accumulate latency with sixteen independent accumulators covering it, ~300 cycles, and the phase is ~2,500;
the boundary chain's is ~140 against ~1,200. **The chain phases are four to nine times above their latency
floors and at 85-100% of the shared-memory port, which is a PER-SM resource.** So splitting a (sequence,
value head) across two or four CTAs of four or two warps -- each owning 64 or 32 of the 128 value columns,
per-warp code unchanged -- divides the port, tensor and XU traffic per SM and leaves every warp's chain
alone, and it is bit-identical by placement invariance. **Estimate: launch B 542 -> 300-350 us at two-way
and 230-270 at four-way**, i.e. the `T = 8192` one-sequence row to 0.66-0.76x of the baseline, for 150-250
lines. It also noted that launch B's own ticks 14-21 (the diagnostic already emits them) would check the
per-phase floors before anything is built, and that this file has only ever printed the ONE-LAUNCH table.

**2. TWO CLAIMS IN THIS FILE ARE FALSE AND ARE CORRECTED ABOVE.** (a) `u` and `w` do **not** overlay `P`:
`u` starts at `L`'s base and `w` ends 1,024 B into `X`'s last row, so `P`'s lifetime never entered the
argument and the union is 37,888 B only because `L + X + P` is the larger member. (b) The `ChunkRec`
prologue is **two dependent** `LDG.E.128`, not two independent ones: `if (n < 0) return;` sits between
them, so the second is issued after the exit test. Both were my sentences and neither changes a bit; the
second is a five-line fix that is deliberately NOT in this build (see the launch A paragraph).

**3. It corrected two of my instruction counts and confirmed the pipe.** The `M d` chain is **20** MMAs a
warp and not 40 (`if (m < ks) continue` leaves 4 + 3 + 2 + 1 k-steps), so launch B is 212 `HMMA`, 126
`LDSM.x4`, 20 `STSM.x4` and 80 `F2FP` a warp a chunk, of which **106** loads are warp-invariant A operands
rather than 116 of 140. It also gave the model that predicts the fusion quantitatively -- the phases do not
overlap each other, so the chunk is the SUM of per-phase floors (~3,900) plus the XU (~1,280) plus ~2,500
of phase transitions at two warps a sub-partition, and the fusion removed 8 `LDSM` of the loop's 80 = 256
cycles = 3.3% against 3.4-4.2% measured. And it corrected the "four quarter-warp phases" language: that is
the `LDS.128` mechanism, while what is true of `ldmatrix.x4` is that it moves 512 B through a 128 B/clk
port, so **4 cycles is a per-SM bandwidth floor and not a per-warp cost** -- and the swizzle
(`c ^ (r & 7)`, every tile base a multiple of 128 B) is what keeps it conflict-free for every loader in
`tile.cuh`, the `.trans` ones included.

**4. It named a blocking I had not seen, and showed that the decomposition I rejected for decode was worth
rejecting.** A warp owning `Mb x Nb` of (d-rows x n8 value tiles) loads `Mb + Nb/2` fragments per k-step
for `Mb x Nb` MMAs. The current (4, 2) is 5 loads per 8 MMAs; the (1, 8) decomposition this file rejected
(a warp owning token rows) is also 5, so rejecting it cost nothing. **(2, 4) -- 64 d-rows by 32 value
columns, the same 64 registers -- is 4**: 126 -> 105 loads a warp, every chain phase tensor-bound instead of
port-bound, -6 to -8% of launch B, for a 64-thread named barrier where a `__syncwarp` is now and a second
`slab_step` instantiation (a one-row decode call would leave one warp of each pair idle). It dismissed the
rest of my list: `ldmatrix.trans` changes no count, the B fragment is already shared (that was the fusion),
a 4-warp CTA at 2 CTAs per SM keeps eight warps an SM and therefore the same port traffic, and TMA for the
hand-off saves ~2% of issue slots and no bandwidth.

**5. THE OVERLAY IS CORRECT AND SO IS THE HEAD-0 INDUCTION, and it walked both.** `L`'s last reader is the
first half of `x_earlier_round<3>` with two `__syncthreads()` between it and the first `store_acc(w)`;
`X`'s readers are step 4, the carry copy and step 5's `row` lambda, all before the step-5 barrier;
`keep_open` is compiled out under `PREP` and `SAVE` is never instantiated with it; the carry race cannot
happen because a thread storing `w` has passed a barrier a thread still reading `X` has not; `keep_carry`
and `x_earlier_round`'s early return are both CTA-uniform so the barrier counts match on every path; every
tile base is a multiple of 128 B so the swizzle holds. For `pos` it enumerated the writers -- `gdn_kernel`,
`gdn_prep_b`, `move_record`, `State.reset` and `State.load` -- and found each produces the same value for
every head of a slot from inputs equal across heads, so the induction closes; the only violation route is a
caller writing one head's `pos` or breaking the slot contract. It also pointed out that **two CTAs per SM
have 5,632 B of headroom** (2 x (112,896 + 1,024 reserved) of 233,472), so a 1 KB growth in `PrepASmem`
silently drops to one CTA and only the new occupancy relation would see it.

**6. (B) and (C) move no bit, and it walked those too.** The pre-kernel's read of the KEY LEADER's `kb` is
exact because the record's `kb` rows `[0, jf)` are written only from the key head's own normalized rows, by
three writers, all per head; the six zero-filled `KK`/`KQ` tiles are never read at all, because
`static_assert(!PREK || DEAL)` forces the ten-tile deal and every tile it loads has i-block <= j-block --
so zero is correct and also irrelevant, and `+inf` would do. For the fusion: every accumulator sees its
eight k16 steps in ascending order with the same B and A fragments, and moving `out_seed_scale` from after
the boundary chain to right after the loop reorders independent instructions.

**7. THE COVERAGE HOLE, and it is round 4's finding with the sign flipped: the prepared coverage has moved
from "stops where the rule does" to "STOPS BEFORE THE RULE STARTS".** The forced-`plan=11` relations top out
at 257 tokens -- five chunks, four sequences -- while the mode ships at 128 to 512 chunks and, since round 5
dropped the CTA bound, at any sequence count. **Added this pass**, four relations:
`::test_the_prepared_mode_agrees_at_the_chunk_counts_it_actually_ships_at` (64 and 128 chunks in one
sequence, two geometries, all four forms against `plan=0`);
`::test_the_prepared_mode_agrees_at_a_sequence_count_the_rule_no_longer_bounds` (320 sequences with empty
lanes first, middle and last, which is what the plan kernel's one-thread prefix sum and its binary search
disagree about if either is wrong); `::test_the_prepared_mode_agrees_out_of_a_0xff_poisoned_workspace` (the
hand-off, carry and table are `torch.empty`, and "the stale rows travel verbatim" was tested against a
poisoned RECORD and never against a poisoned WORKSPACE); and
`::test_every_head_of_a_slot_holds_the_same_position`, with `state_equal` now asserting cross-head `pos`
equality on every record the battery compares -- the invariant `ChunkRec` rests on, argued by induction in
round 5 and checked nowhere until the review asked.

**8. One non-coverage weakness of the refitted rule.** `_use_prepared` divides `T` by `nseq`, i.e. it reads
the MEAN length, so `[8192] + 100 x [64]` (T = 14,592, nseq = 101) is DECLINED and the 8,192-token prompt
walks 128 serial chunks on one CTA while the other hundred finish in one wave. `prefill` already accepts
`cu_seqlens_cpu` and deletes it; using the MAXIMUM length when it is supplied fixes this with no device
sync, in about twenty lines. Not built -- it changes the rule, and the rule is what the
twenty-seven-row table below was taken under.

**What it agreed with:** that the overlay, the carry move and the head-0 table are correct; that the
pre-kernel's rejection is sound and its mechanism correctly named; that the fusion is bit-identical and its
measured size is what the port model predicts; and that the decode-occupancy route stays closed.

**Its ranked list, which is this package's roadmap now:** (1) split launch B's (sequence, head) across two
or four CTAs -- launch B 542 -> 230-350 us, the row to 0.66-0.76x; (2) hoist the second `ChunkRec` load
above the `n < 0` exit, five lines; (3) use `cu_seqlens_cpu`'s maximum in the rule, twenty lines; (4) the
(2, 4) warp blocking of the state, -6 to -8% of launch B; (5) the battery items in 7 plus a `__trap` in
launch B on a `j0` mismatch against the table; (6) two microbenchmarks -- `ldmatrix.x4` and
`F2FP.BF16.F32.PACK_AB` rates on this SM -- to replace the assumed 128 B/clk and 16/clk floors that (1) and
(4) are sized on; (7) **the off-recurrence overlap is now mostly foreclosed by the fusion** (the seed chain
is inside the loop; what is left off the recurrence is `M d` plus the outputs, ~18%, and hiding it needs 32
more live registers on a 246-register kernel), so deprioritize it.

## Remaining gaps

### Round 5's own gaps, at the top because they are the live ones

**LAUNCH B IS NOW THE WHOLE PROBLEM.** At `T = 8192`, one sequence, 16/32 the row is 763 us of which launch
B is **542 (71%)**, launch A 226 (30%) and the chunk table 2.5. Launch B is 128 SERIAL chunks at ~4.24 us on
32 of the machine's 148 SMs. **This file's first reading of that 4.24 was that it is a per-warp
dependent-chain LATENCY, so more CTAs could not shorten it, and the fifth review disproved it**: the chain
phases are four to nine times above their own latency floors and sit at 85-100% of the SHARED-MEMORY PORT,
which is a per-SM resource. So the value-column split across CTAs -- which the one-launch decode rejected
for a different reason that does not reach launch B -- is the largest item in the package and is estimated
at launch B 542 -> 230-350 us.

0a. **~~Launch A at two CTAs per SM~~ -- DONE, and it is 1.41x on launch A.** 112,896 B, the carveout asked
   for explicitly, the carry's X/P copy moved into `wy_chunk`, `wy_chunk` templated on the layout, the
   one-launch prefill's SASS unmoved. 319.9 -> 226.3 us at `T = 8192` one sequence. Two things are left of
   it, both from the fifth review:
   * **THE PROLOGUE IS TWO DEPENDENT LOADS AND NOT TWO INDEPENDENT ONES**, because `if (n < 0) return;`
     sits between them, so the second `LDG.E.128` waits on the exit test. **Five lines** -- read `r1`
     before the test; the table entry exists for every slot -- and ~0.3 us of a ~15 us CTA, so ~2% of
     launch A and 0.6% of the row. **It is deliberately not in this build**: the twenty-seven-row table was
     taken on this binary and a CUPTI number is comparable only inside the rotation and the binary it was
     taken in, so a five-line improvement landed after the table would make the table describe a kernel
     nobody measured. First item of the next pass.
   * **Three CTAs per SM is closed on the REGISTER FILE and not on shared memory**, which is the symmetric
     statement to round 4's. Three would need 65,536 / (3 x 256) = 85 registers and launch A uses 98; the
     footprint would also have to fall to 77,824 B from 112,896. The pre-kernel form is 74 registers, so
     THAT form could reach three -- and it is not shipped.
   * And a warning the review left: two CTAs have **5,632 B of headroom** (2 x (112,896 + 1,024 reserved)
     of 233,472). A 1 KB growth in `PrepASmem` silently drops to one CTA per SM and only
     `test_launch_a_of_the_prepared_mode_is_two_ctas_per_sm` would see it. Keep that relation.
0b. **~~The (chunk, KEY head) pre-kernel~~ -- BUILT, GATED, REJECTED ON THE MEASUREMENT.** It moves the
   work it was supposed to move and launch B pays more than launch A saves; see "Rejected variants" for the
   four rows and the mechanism. It stays in the build as `PLANS["prepared_prekernel"]`. **The one form of it
   that was NOT tried**: publish only `k^` and `q^` (not `KK`/`KQ`) and have launch A publish them onward to
   its own record, so launch B's hand-off is untouched and the split-source penalty never appears. The
   arithmetic says it is a wash (the l2 norm is ~2/3 of what the full form removed, and the pre-kernel would
   still pay a 32 KB publish), which is why it was not built, but it is the only version whose loss is not
   already measured.
0c. **LAUNCH B, AND IT IS THE PACKAGE'S LARGEST ITEM BY A WIDE MARGIN.** The fusion of the delta and
   output-seed chains is in and worth 3.4-4.2%; the fifth review then broke this file's model of what is
   left and produced a much bigger item.
   * **SPLIT A (SEQUENCE, VALUE HEAD) ACROSS TWO OR FOUR CTAs.** This file closed that on the grounds that
     4.2 us a chunk is a per-warp dependent-chain latency; the review measured the phases against their own
     latency floors and found them **four to nine times above them and at 85-100% of the shared-memory
     port, which is a PER-SM resource** (the fused loop's latency floor is ~300 cycles against ~2,500
     measured; the boundary chain's ~140 against ~1,200). A CTA owning 64 or 32 of the 128 value columns
     with four or two warps runs the same per-warp code on a quarter or an eighth of the per-SM port
     traffic, and it is bit-identical by placement invariance -- only which CTA hosts a warp changes.
     **Estimate: launch B 542 -> 300-350 us at two-way and 230-270 at four-way**, i.e. `T = 8192` at one
     sequence to **0.66-0.76x of the baseline**. It fires exactly where SMs are idle, which is exactly the
     rows this package loses. 150-250 lines in `prepared.cu` plus a `v0` offset and a thread count in
     `slab_step`; the A operands (`k^`, `q^`, `w`, `M`) are read by every sibling CTA so the hand-off read
     is 1.8x or 3.3x, hitting L2; the record's `S`, `S^`, `vb` and `db` writes are already column-
     partitioned per warp; the carry copy, `move_record` and the `pos` store go to CTA 0 of the head.
     **Medium risk, top of the list.**
   * **(2, 4) WARP BLOCKING OF THE STATE**, which composes with the split. A warp owning `Mb x Nb` of
     (d-rows x n8 value tiles) loads `Mb + Nb/2` fragments per k-step for `Mb x Nb` MMAs: the current
     (4, 2) is 5 per 8 and so is the (1, 8) decomposition this file rejected for decode's sake, but
     **(2, 4) -- 64 d-rows by 32 value columns, the same 64 registers -- is 4 per 8**. 126 -> 105 loads a
     warp and every chain phase tensor-bound instead of port-bound: **-6 to -8% of launch B**. The price is
     a 64-thread named barrier where a `__syncwarp` is now and a second `slab_step` instantiation, since a
     one-row decode call would leave one warp of each pair idle.
   * **The A operands are still warp-redundant**: 106 of the 126 `ldmatrix` a warp a chunk are `w`, `q^`,
     `M` and `k^` fragments that all eight warps load identically. (2, 4) collects part of it; collecting
     the rest would need a token-row decomposition, which makes the boundary chain a cross-warp reduction
     and destroys the register-resident fp32 state.
   * **The off-recurrence OVERLAP is now mostly foreclosed by the fusion**, and that is a change of ranking.
     The seed chain is inside the loop now, so what is left off the recurrence is `M d` plus the outputs --
     ~1,370 cycles, 18% -- and hiding it under the next chunk's loop needs 32 more live registers on a
     246-register kernel. The fourth review's 7,744 -> 5,800-6,200 estimate was the fusion plus this;
     the fusion delivered a quarter of the low end and the rest should be read down accordingly.
   * **Two microbenchmarks would replace the two assumed constants everything above is sized on**: the
     `ldmatrix.x4` rate (a 512-byte move through a 128 B/clk per-SM port -- and the review corrected this
     file's "four quarter-warp phases", which is the `LDS.128` mechanism and not `ldmatrix`'s) and the
     `F2FP.BF16.F32.PACK_AB` rate, one warp then eight, cycles per instruction. Ten minutes each and still
     unrun after three passes of asking. **And launch B's OWN per-phase ticks (14-21 from its CTA 0) have
     never been printed** -- the diagnostic already emits them, this file has only ever shown the
     one-launch table, and they would check the per-phase floors before anything is built.
0d. **The prepared mode has no window and no graph story, and round 5 made the first half worse.** Dropping
   the CTA bound means the prepared mode now fires on wide grids, where `maxch x hv x 74,240 B` is largest:
   `T = 32768` at 32 sequences is 1,088 chunk slots x 32 heads x 74,240 = **2.6 GB**, against round 4's
   1.2 GB worst case. `PREP_BUDGET_BYTES` (4 GiB) still catches it and the fallback is bit-identical, but
   the headroom is now 1.5x and not 3x. Windowing is still not built and still would serialize A against B.
   Three launches instead of one is also three to capture; nothing production captures a prefill.
0e. **~~The instruction-fetch question~~ -- SETTLED, AND THE WITHDRAWN CLAIM IS REINSTATED.** 40.1 KB of
   never-executed code costs +22.4% at `B = 1`, +13.5% at `B = 32` and +0.9% at `B = 256` with the in-kernel
   cycle count unmoved. See "The instruction-fetch control". **What is left is the mechanism** (launch-time
   image fetch versus per-wave instruction-cache refill -- the effect is superlinear in the padding, so it is
   not one constant), which a padding sweep at 8 / 16 / 32 / 64 KB against wave count would separate in an
   hour; and **the deployment rule it now licenses**: plan 7 wins 2.0-4.6% at `B >= 32` and loses 3.4-4.6%
   at `B = 1`, so a rule on the batch size would collect it under the bit gate, exactly as the prepared
   mode's rule is licensed. Not taken.
0f. **THE DECODE FLOOR IS NOW MEASURED AND 31% OF A `B = 1` STEP IS OUTSIDE THE CTA.** The recipe's own
   arithmetic for one row is **5.0-5.6 us** of the 11.73; the record's prefix in and out is 1.8-3.9 us; the
   CTA prologue 0.75; and **~3.6 us is launch and drain**, which no scheduling inside the kernel reaches.
   The two things that would move it are both launch-model changes rather than recipe changes: a
   **persistent decode kernel** (one resident CTA per (slot, value head) keeping the record's prefix in
   shared memory across steps, taking tokens through a doorbell) would remove the 15-33% of record traffic
   and cost the graph-capturability and the forward-progress independence `core.cu` opens by claiming; and
   nothing at all removes the launch overhead at `B = 1` except a wider grid, which `B = 1` does not have.
   **Neither is built and the first is a real design decision, not a scheduling item.**

0g. **THE RULE READS THE MEAN SEQUENCE LENGTH AND SHOULD READ THE MAXIMUM.** `_use_prepared` divides `T`
   by `nseq`, so a pack like `[8192] + 100 x [64]` (T = 14,592, nseq = 101) is DECLINED and the
   8,192-token prompt walks 128 serial chunks on one CTA while the other hundred finish in one wave. That
   is the worst shape this mode exists for and the rule sends it to the one-launch kernel. `prefill`
   already accepts `cu_seqlens_cpu` and deletes it; taking the MAXIMUM length from it when it is supplied
   fixes this with no device sync, in about twenty lines. Not built, because it changes the rule and the
   rule is what the twenty-seven-row table was taken under. The fifth review found it.

0. **Performance: the bar is still missed on decode (2.20x to 7.22x) and on six single-sequence prefill
   rows (1.09x to 1.90x).** Round 5 is worth **1.03x to 1.19x on all eighteen prefill rows** and 0.99x to
   1.02x on the nine decode rows, which is the rotation's own noise floor because decode is the same kernel
   in both columns; **eleven rows are at or under the baseline against ten**, the best 0.51x and the worst
   1.90x. Nothing in the arithmetic moved. What the roadmap looks like now is different from every previous
   pass, and much more concentrated: at `T = 8192`, one sequence, 16/32 the row is **launch B 71% and launch
   A 30%**, and the fifth review's measurement of launch B's phases against their latency floors says it is
   **shared-memory-port bound on a PER-SM resource** -- so 0c's value-column split across CTAs is worth an
   estimated 0.66-0.76x of the baseline on that row and everything else on the list is smaller than it.
   **Round 4 for the record** was worth 1.94x to 2.86x on the nine single-sequence rows (the prepared
   two-launch mode) and 1.02-1.05x on decode (the `@p` predication); **round 3** -3,938 cycles on a steady
   chunk, of which -3,167 was the paired bf16 narrowing. **TMEM as storage for the fp32 state is still
   untouched**, and its estimate has not improved (-500 to -1,000 cycles; its real value is the 64 registers
   of room it would give the row blocking of item 4 below and the (2, 4) blocking of 0c).
1. **~~The decode phase-2 chains need explicit `@p` predication~~ -- DONE, and the finding is that the
   thing it was meant to fix had already gone.** `slab.cuh::chain_step` writes the guard as an `@p`
   operand on the `ldmatrix` and both `mma.sync` (`tile.cuh::ldsm4_p`, `recipe.cuh::mma_p`), so ptxas has
   no control flow to if-convert either way. But the flip the third review measured -- 205 instructions
   with 1 `BRA` at plan 0 against 328 with 25 at plan 1 -- is **not present on the current code**: it is
   208/1 against 209/1, because the deal was given runtime tile coordinates in the same pass that found
   it. The predication is still worth 3.8-6.0% on a decode step, from ordinary branches (157 -> 137
   `BRA`, 83 -> 67 `BSSY`) and from turning the delta store's lane-divergent three-way select into three
   computed candidates (391 instructions / 20 `BRA` -> 346 / 4). It is scoped to the decode kernel by a
   `PRED` template parameter, because in the prefill kernel it takes the local frame from 160 to 1,416
   bytes. **And the deployment rule did NOT disappear**: see 0e.
2. **~~The two-launch prepared structure was NOT BUILT~~ -- BUILT (`csrc/prepared.cu`), and the estimate
   that said it would lose was right about the kernel it was made for.** The third review's arithmetic
   was launch A at ~252 us and launch B at 128 chunks x ~4.9 us = 627 us for `T = 8192`, one sequence,
   which is a loss against a ~790 us baseline; it said ~400-450 us total was reachable "after the
   conversion fix and the overlap". Measured, with the conversion fix (round 3) and the double-buffered
   hand-off (round 4) but WITHOUT the overlap: **launch A 315 us, launch B 547 us, the chunk table 2.4,
   total 866 us against a 788 us baseline** -- 1.09x, from 2.16x. So the review's launch-A estimate was
   20% optimistic, its launch-B floor needed the overlap it did not build, and its conclusion --
   "0.5-0.6x of baseline" -- is not reached and is not obviously out of reach either (0a plus 0b plus 0c
   is the path). What it was RIGHT about, and what three passes of this README were wrong about, is that
   **nothing inside a chunk reaches the single-sequence rows** and this structure is the only thing that
   does: 0.35x to 0.55x of the one-launch kernel on every one of them.
3. **TMEM as storage was not built, and its estimate went DOWN.** The spill it was meant to remove turned
   out to be the l2 norm thrashing its own `x[8][4]` and `rn()` sites, not the fp32 state being parked
   (the third review's static attribution, and confirmed by construction: the paired narrowing alone took
   the spill from 280 stores / 604 loads to **108 / 212**). So TMEM is worth **-500 to -1,000 cycles**
   rather than 3%, and its real value is the 64 registers of room it gives the row-blocking in item 4.
   128 lanes x 128 columns x 32 bit holds the whole state, `tcgen05.st` / `tcgen05.ld` with no UMMA, bits
   untouched, no recipe change.
4. **`X: earlier blocks` is still the largest phase (4,434 of 23,758, 19%) and the two readings of it
   disagree.** Mine: 984 static instructions a thread, fully unrolled, 576 FFMA + 180 `LDS.128` + 148
   FADD, a ~640-cycle fp32 floor and a ~1,200-cycle critical-sub-partition issue floor, so 3.7x its issue
   floor on dependent shared-load latency. The third review's: ptxas ALREADY software-pipelines those
   loads (steady-state `L1 F3 L1 F3` with ~10 loads of lead), so it is not exposed latency -- which is why
   the predecessor's rewrite got 5,489 -> 4,434 and not 2,500 -- and the real floor is the shared-memory
   pipe IF an `LDS.128` costs four quarter-warp phases whatever the address duplication (320 / 960 / 1,920
   cycles for the three rounds, ~3,450 with barriers, within 25% of measured, and it fits
   `X: diagonal blocks` too). **The microbenchmark that settles it is ten minutes and nobody has run it**:
   one warp, 10k `LDS.128`, all lanes the same address against 12 distinct against 32. If the four-phase
   model holds, the remedy is register blocking over ROWS -- a thread owning two j-rows by four columns
   reuses each X quad across its rows, round 3 from ~1,900 to ~900, bit-identical. Either way the round
   cannot simply be given more threads: `16 j x 4 bl` float4 tasks is 64, 128 and 192 of 256, one column
   per thread triples the LSU instruction count, and splitting the chunk dimension across two threads
   (legal -- `T16` is exactly `fadd(T8_lo, T8_hi)`) needs twelve warps at `bl = 3` and there are eight.
5. **The pruning's premise is gated bitwise on real data; the `GDN_NO_PRUNE` build is still absent, and so
   is a `GDN_T16_REF` one.** `test_the_rows_the_prune_calls_zero_are_exactly_zero` reads the trainer's `A`
   save -- `rn(X)` row `j` over all 64 columns, exactly the operand the pruned chain reads -- and asserts
   every entry above the diagonal is the bit pattern 0x0000. With the A-slice skip fact measured end to end
   in `tests/test_mma_facts_gpu.py`, premise plus fact is the whole argument. Beside it,
   `test_every_row_count_in_a_chunk_matches_the_reference_per_row` compares **every row count from 1 to 64
   against float64 ROW BY ROW**, which is the relation the battery was structurally blind without. What is
   still missing is an instantiation that keeps every k-step and is bit-compared against the pruned one,
   and the same for the T16 regrouping against `p_entry` verbatim -- both are the third review's residual.
   Also still open from the second review: the transpose fact is exercised on SEEDED chains while the
   facts kernel seeds `+0`. **The other half of that pair is now closed**: the "`q^` garbage reaches only
   discarded accumulator elements" argument IS tested against NaN and Inf, by
   `::test_a_nonfinite_a_row_reaches_only_its_own_output_row`, which round 4 added because the prepared
   mode's stale rows are NaN rather than merely junk.
6. **The rest of the third review's ranked list, none of it built**: the `G serial chain` (386 cycles, one
   thread, seven warps idle) hoisted above `cp_wait<1>` onto the load wait, -386 for a named barrier; one
   `__frsqrt_rn` per warp instead of 32 redundant ones plus the k and q folds interleaved in a single
   `l2norm_rows<16>`, -700 to -1,100; warps 6 and 7 (no `KK/KQ` tiles) precomputing the scatter's `expf`
   into free shared memory, -400 to -700; ~~`deltas: u, d, d~ store` still carries 100 `BRA`~~ **DONE in
   round 4** -- it computes all three candidates and selects, and the region is 346 instructions with 4
   `BRA` in the predicated decode kernel (the 100 was already 20 by the round-3 build). Then 512
   threads, after everything above.
7. **One caution round 3 added to every item on that list**: an execution change that adds CODE OR
   CHANGES A CONTROL-FLOW GRAPH is not neutral on a decode step, and no phase timeline names the cost --
   it lands in phases the change did not touch. Measure decode separately for each of them rather than
   assuming. **Round 4 adds a second caution of the same family and a third of a different one.** The
   second: an execution change that REMOVES control flow is not neutral on the REGISTER ALLOCATOR --
   writing the phase-2 guard as `@p` let ptxas hoist four tiles' fragments instead of one and took the
   decode kernel from 146 to 240 registers (free there, at one CTA per SM) and the prefill kernel's spill
   from 54/122 to 276/424 (not free at all, and the reason the predication is scoped to decode). Check
   `cuobjdump -res-usage` on every kernel of the build, not only the one the change was for. The third:
   **re-measure the SASS an item rests on before building the item.** The top of this list for a whole
   pass was a fix for an if-conversion flip that the same pass's other change had already removed.
8. **Unchanged from the previous pass**: the trainer backward cannot be exercised here (no
   flash-linear-attention source checkout, so no gradient battery is claimed); the engine state machine
   borrows the sm90 package's convolution adapter until `ops/gdn/conv_sm100` declares; and `spec.py`'s
   declaration of `sm100_cpr_v1` is about DETERMINISM, not speed -- the table says plainly that this kernel
   is not faster than the nondeterministic provider on decode or on a single long sequence, and the choice
   to run it there is the caller's.

## Caveats

* Seven B200s shared with other users and about ten concurrent agents, several of which hold a resident
  CUDA context (700-900 MB, 0% utilization) that keeps a device permanently out of the lease's
  "unoccupied" set. Every GPU run went through `tools/gpu_lease.py`; runs rejected as contaminated
  (exit 75) were retaken on a fresh lease, never reused, and every row carries its GPU UUID.
* **The lease's sampling does not catch everything, and this pass needed a second filter.** One
  twenty-seven-row run came back ACCEPTED by the lease with the baseline nearly doubled on its early rows
  (`fla` prefill at `T = 2048`, 437 us against 239 on the run before it) and with our own
  `prefill_tp1_T2048_n1` at 968 us against `prefill_tp4_T2048_n1` at 493 -- two rows that must be EQUAL,
  because per-chunk latency does not depend on the head count. Five further whole-table attempts and three
  per-geometry attempts were rejected the same way. Interference shorter than `--sample-seconds` is
  invisible to the lease, and on a box with ten agents inside an eight-minute run it is close to certain.
  The fix was to shorten the exposure and add a second, physical filter: **one row per lease, measured
  twice inside it, accepted only when the two runs agree** (`ours` within 4%, the baseline within 6%).
  Rejected pairs were discarded and the row retaken, never averaged in. A long lease is not merely more
  likely to be contaminated -- it is KILLED when the lease notices, so a twenty-seven-row run that trips
  the check at row twenty loses all twenty.
* **A third hazard, and it is the BASELINE's own nondeterminism rather than the machine's.** FLA is
  measured unpinned, so its autotune runs per process, and `prefill_tp4_T8192_n8` came back with a
  baseline of 407 us where every earlier and later measurement of that shape gives 223 to 249 -- an
  autotune landing on a different configuration, not interference, and it passed the agreement test
  because both runs in the lease picked the same one. It was caught by comparing the baseline column
  against the previous pass: **every one of the twenty-seven baselines reproduces `results_sm100_v2.json`
  within 10%, and that one was 1.8x**. It was re-measured twice more (223.5 and 223.0, `ours` 248.0 both
  times) and the re-measurement is what the table reports -- which makes our own ratio on that row WORSE,
  1.11 instead of 0.61, and is the direction an honest re-roll has to be allowed to go. A physical invariant of the measurement catches what occupancy sampling cannot, and
  the geometry-independence of per-chunk latency is the invariant this op happens to have.
* Two cross-cutting traps cost measurement attempts before they were understood, and both are worth
  knowing for any sm100 op: the `nsys` re-parenting above, and torch's `cpp_extension` `FileBaton` — a
  build killed mid-compile (which is what a contaminated-lease abort does) leaves a `lock` file in the
  package build directory, and every later build spins on its existence forever because it is not
  flock-based. Compile OUTSIDE the lease (nvcc needs no GPU); if a build hangs with no `nvcc` running,
  delete the stale `lock`. A third, met again this pass: the build directory is keyed on a hash of the
  csrc BYTES and `tests/test_mma_facts_gpu.py`'s side build lives UNDER it, so every edit to any header
  in `csrc/` makes the hardware-facts extension recompile from scratch before the battery can run --
  which on a box with ten other agents' `nvcc` processes is minutes, not seconds.
* The baseline is measured **unpinned**, i.e. with FLA's own autotune in effect and warmed, because that
  is how vLLM/SGLang ship it. `gdn/shared/gdn_batch_invariant.pin_fla_autotune_configs()` — what IsoExec
  production uses for determinism — is not applied, so this is the faster of the two baselines and the
  harder bar.
* **Decode rows measure the common step, and that is stated rather than hidden.** A decode row runs 25
  warmup plus 10 measured steps from a fresh pool, so `pos` never reaches 63 and every measured step takes
  the `sh_cached` path: the record's bf16 `S^` read, no fp32 `S` read, no state write-back. That is 63 steps
  out of 64 in service. The 64th step additionally reads `S` (64 KB per head), runs the boundary chain and
  writes `S` and `S^` back; `benchmark.py` does not isolate it, and a full-duty average would be about
  1/64 of that extra traffic above the numbers here. The baseline pays its full fp32 state read AND write
  on every step, which is the asymmetry the record's bf16 image exists to create.
  One consequence is worth naming: the measured steps run at `pos` 0 to 34, so they carry a SHORT open
  chunk, and the timeline above shows a decode step at `pos = 40` costs about 19% more than one at
  `pos = 9` (the record's k^, X and delta prefixes grow with `pos`). The benchmark's decode numbers are
  therefore a little better than a steady-state average over the 64 positions would be.
* The prefill baseline is a multi-kernel provider and is charged the sum of every kernel one call
  launches, including the eager gate/beta elementwise kernels the layer computes for it and the GQA
  expansion it requires (`H == HV`); the breakdown is recorded beside the totals so the comparison can be
  read either way.
* **A FOURTH hazard, and it is the one that shaped this pass's table: the absolute microseconds of a long
  prefill row do not reproduce inside one lease, and the ratios do.** Two runs of one lease, both ACCEPTED
  by the lease, disagreed by up to **30.9%** on absolute microseconds (`prefill_tp1_T32768_n32`: 2,000.9
  then 2,618.8 us) -- with `fla` moving alongside us on the same rows (3,163 -> 4,032), which is the
  signature of the machine and not the kernel. The tp8 group shows it cleanly: `prefill_tp8_T2048_n1`
  measured 442.7 then 527.4 us for `ours` and 127.8 then 141.0 for `fla`, +19% against +10%. **Our kernel
  is more exposed to it than the baseline's**, which is what one CTA per SM running for milliseconds looks
  like against nineteen short launches: it throttles harder. Over the same rows the two runs agreed on
  `ours/fla` to within **1.1%** and on `ours/round-2` to within **0.4% everywhere**. So the interleaved
  rotation does divide the machine out of a ratio, and three things follow, which are this table's policy:
  a row is ACCEPTED on `ours/round-2` (this pass's claim) agreeing within 3%; `ours/base` is reported as a
  RANGE over the two runs, because a genuine ±5-15% envelope survives on the long single-sequence rows;
  and the absolute column is the **less throttled of the two runs**, because the drift is one-sided -- it
  only ever slows a row down.
* **The per-chunk-latency invariant is the physical filter, and it is worth stating as a contamination
  test rather than only as a result.** A single-sequence prefill row must satisfy
  `time = (chunks) x (per-chunk latency)` with the per-chunk latency INDEPENDENT of the head count, so the
  nine single-sequence rows measure one number nine times. Where they do not agree, the row is
  contaminated and not the kernel: in this table's first run `prefill_tp4_T2048_n1` came out at 20.3 us a
  chunk against 12.9 to 13.3 for the rows around it, which is a throttled lease and is why that row's
  absolute number comes from its other run.
* **ROUND 5: TWENTY-FIVE OF TWENTY-SEVEN ROWS WERE ACCEPTED ON THE FIRST LEASE, and the reason is not that
  the machine got quieter.** Round 4 lost thirteen of twenty-seven to contamination; round 5 lost two
  (`prefill_tp1_T2048_n2` and `prefill_tp1_T32768_n1`, one retake each). The difference is the driver: each
  row's two runs and the acceptance check run INSIDE one `gpu_lease.py` invocation, so a row that trips the
  lease's occupancy sampling is discarded and retaken automatically and nothing is ever averaged across
  leases. The absolute numbers still moved a great deal -- **`fla` on `prefill_tp1_T8192_n1` measured 1,191.7
  us where the same shape gives 786.7 on a quiet lease, +51%, with our own 1,125 against 763** -- and both
  runs of that lease agreed on `ours/fla` to 1.0%. That is the hazard working exactly as round 4 described
  it, caught by the policy rather than by luck.
* **AND THE PHYSICAL FILTER IS SHARPER THAN IT WAS, because the cost model now PREDICTS the per-chunk
  number instead of only requiring the nine single-sequence rows to agree.** The prepared mode costs
  `hv/(2 SMs) x tA2 + tB` a chunk at one sequence: **5.72 us at 16/32, 4.47 at 4/8, 4.26 at 2/4.** Measured
  `ours / chunks`: 6.08 / 8.79 / 7.14, 4.73 / 5.18 / 6.44, and 4.56 / 4.38 / 4.28. Four of the nine are
  15-54% above prediction and every one of those four is a lease whose baseline moved with it. A row can
  now be flagged as contaminated from its OWN number, without a neighbour to compare against.
* **ROUND 4: thirteen of twenty-seven leases were rejected on the first attempt, and the fourth hazard
  got worse rather than better.** The machine carried ten agents' worth of work throughout this pass,
  including a sibling benchmark holding a lease of its own for the whole of it. Every rejected row was
  retaken on a fresh lease and never averaged in. Two rows show the absolute/ratio split at its most
  extreme: `prefill_tp4_T32768_n32` measured **646.0 and 445.2 us** for `ours` on its two runs inside one
  lease (45% apart) with `fla` moving **1,029.5 -> 715.1** alongside it, and the two runs agreed on
  `ours/fla` to **0.8%**; `prefill_tp8_T2048_n1` measured 159.8 and 265.2 with `fla` at 132.3 and 216.0,
  and agreed on the ratio to 1.7%. **An absolute microsecond in this table is a property of its lease and
  nothing else. The ratios are the measurement.** Two rows (`prefill_tp4_T2048_n2`,
  `prefill_tp4_T8192_n8`) needed four leases each.
* **The prepared mode's `ours` and `ours_round3` are different KERNEL COUNTS, which CUPTI charges
  correctly and which is worth checking.** `ours` on a prepared row is three device kernels -- the chunk
  table, launch A, launch B -- and the rotation charges their SUM, which is what the `kernels` column
  reports and what the policy already required for the nineteen-kernel baseline. The chunk-table kernel
  is 2.4 to 2.9 us of every prepared row and it is in the number.
* **ROUND 5'S `vs round 4` COLUMN CARRIES A RULE CHANGE AS WELL AS A KERNEL CHANGE, which no previous
  before-column did.** Every earlier before was a forced PLAN, so the selection rule was held fixed and only
  the kernel varied. Round 5 refitted the prepared mode's rule, so on four of the eighteen prefill rows
  `ours` and `ours_round4` run DIFFERENT LAUNCH STRUCTURES and the column is the rule; on the other fourteen
  they run the same structure and it is the kernel. `benchmark._round4_rule` reproduces round 4's rule
  verbatim so the before column is what round 4 SHIPPED; calling the current rule there would have measured
  round 4's launch A under round 5's rule, which is neither pass. The table's `vs round 4` is therefore
  **deployment, kernel and rule together**, which is what a pass's claim should be, and the four rows where
  the rule is the whole of it are named in the verdict.
* **A FIVE-LINE IMPROVEMENT IS KNOWINGLY NOT IN THIS BUILD, and that is a measurement decision.** The fifth
  review found that launch A's two `ChunkRec` loads are dependent rather than independent, worth ~0.6% of a
  prefill row. Landing it after the table was taken would make the table describe a binary nobody measured,
  which is the inference round 3 established this package may not make. It is item 2 of the next pass's
  list. The same reasoning kept the review's `cu_seqlens_cpu` rule fix out (gap 0g).
* **The v3 column of the table is NOT a measurement of the same thing.** `results_sm100_v3.json` was taken
  in a rotation cycle with two members and this table's has three, and a provider's CUPTI number depends on
  that membership. The visible consequence is on decode, where `fla` measures 1.57-1.70 us here against
  1.82-1.84 in v3 -- so our decode RATIO looks worse (7.3-7.4 against 6.62 at tp1 B=1) while our own kernel
  measures FASTER (11.7 against 12.08 us). `ours_round2` is the bridge: it is the v3 kernel in this table's
  cycle, and where it differs from v3's `ours` the difference IS the bias.

## Cleanup-preserved development conclusion

README records bitwise recurrent decode and chunk-parallel prefill, prepared two-launch path for narrow grids, round-six second decoder evaluator/split launch and thermal-gated measurements. This records the historical experiment conclusion while standalone runs, logs and tuning scripts are removed. Existing numerical contract and measured tables above remain the source of detailed conditions; production selection is governed by the current resolver/model route.
