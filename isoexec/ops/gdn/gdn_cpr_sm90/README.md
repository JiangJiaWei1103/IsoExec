# Gated DeltaNet core on SM90, chunk-parallel with recurrent decode (`gdn_cpr_sm90`)

A hand-written CUDA family for the gated delta rule (Qwen3.5 / 3.6 linear attention) with **one
arithmetic identity for decode, prefill, chunked prefill and trainer forward**, evaluated in
tensor-core chunk form. Prefill and the trainer forward are chunk-parallel; decode evaluates one row
of the same chunk arithmetic per token and replaces the boundary state in the same launch when a chunk
completes. Head geometry `head_k_dim = head_v_dim = 128`, bf16 activations, an fp32 boundary state, any
head counts with `hv % hk == 0`.

This is the default SM90 GDN op-table provider, registered as `cuda_cpr_v1` for both trainer and
engine bindings. [Registration qualification](QUALIFICATION.md) records the tests, integration
changes, measured tradeoffs and the limits of the single-GPU component evidence.

The two-pass path now runs its sweep and output work in separate, ordered launches. This removes the
shared-memory role transitions that produced asynchronous write/write racecheck warnings. The
[diagnostic audit and reproducers](diagnostics/README.md) record the historical reports, replacement
architecture, measured cost, and exact validation coverage.

```python
from isoexec.ops.gdn.gdn_cpr_sm90 import CprState, decode, prefill
from isoexec.ops.gdn.gdn_cpr_sm90.integration import gdn_cpr_sm90_core   # trainer: forward + backward

pool = CprState.allocate(rows, hv, "cuda")                   # one record per (slot, value head)
o = prefill(q, k, v, a, b, A_log, dt_bias, cu_seqlens,       # [T, hv, 128] bf16
            state=pool, slot_in=slots, slot_out=slots)       # int32 slots; negative = NULL
o = decode(q, k, v, a, b, A_log, dt_bias, pool, slots)       # one token per sequence
o = gdn_cpr_sm90_core(q, k, v, a, b, A_log, dt_bias, cu_seqlens)   # autograd
```

`q, k` are the **raw** post-conv projections `[T, hk, 128]` (l2 normalization is in-kernel), `v` is
`[T, hv, 128]`, `a, b` the gate and beta logits `[T, hv]`, `A_log, dt_bias` `[hv]` fp32 or bf16 (read
natively). Rows may be strided views (e.g. of one fused `mixed_qkv` row) with 16-byte aligned rows.
`slot_in` / `slot_out` are int32 per sequence; a NULL input slot is the fresh (zero) state, a NULL output
slot discards the state; both NULL touches no state record, while prefill still computes its output rows. `slot_out` defaults to
`slot_in`; different slots move a sequence. Empty sequences and `N = 0` batches are accepted; a stateful
`T = 0` pack still moves its sequences' slots (`slot_out` holds the state afterwards, as for any other
pack). `cu_seqlens_cpu`, a host copy of
`cu_seqlens` when the caller has one, sizes the stateless workspace exactly; stateful calls allow up to
63 existing open-chunk rows per sequence. Without host lengths it allows `T/64 + 2N` chunks.
The host copy must describe the same pack: its shape, endpoints and monotonicity are checked, but its
entries are not compared with device data. The device plan traps if actual chunks exceed the bound.
`CprState.reset(slots)` / `load_initial(slots, S0)`
start sequences; `state.S`, `sh`, `kb`, `vb`, `db` (logical copies), `xb`, `pb`, `gb`, `bb`, `pos`
expose the record for tests and tools.

Caller contract: a slot written by one sequence of a call must not be read by another sequence of the
same call (two sequences may read one slot: a fork); slots must lie in the pool (not bounds-checked, as
vLLM's are not); inputs must be complete on the stream the call is made on (a harness that runs a call
on a side stream without `side.wait_stream(current)` reads its slot tensors before they are written).

**Engine and registry.** `build_state_pool(...)` (`engine_state.py`) is the vLLM-facing state machine:
it uses the lifecycle helpers in `isoexec.ops.gdn.shared` (vLLM's mamba pages as the slot-id source
behind a private slot map, row 0 the NULL row, `-1` graph padding lanes and the discard-at-sleep arena),
with installed adapters from `conv_sm90` over a pool of this family's records; decode is fully graph-capturable (the chunk-boundary resync is
in-launch). `refuse_incompatible_flags()` rejects engine flags this state machine has no subject for.
`spec.py` declares the fused core as `cuda_cpr_v1` on `gdn.core`, `gdn.l2norm` and `gdn.gating`, and
the two reference `conv.short` forms in twin class `gdn.cpr`. `ops/_dispatch` selects this core on SM90;
the separate convolution seam selects `sm90_cuda_v1`, used by both production bindings.
The neutral GDN facade resolves live shared state and metadata from `gdn/shared`; the retired
`gdn_sm90` token-recurrence provider and its `Plan`/`choose_plan` API are no longer shipped.

## Numerical contract (identity `cuda_cpr_v1`)

The recipe is `csrc/recipe.cuh`; every kernel follows its operations and rounding order,
compiled with one profile (`sm_90a`, `--fmad=false`, `--ftz=false`). Chunks are 64 tokens
**aligned to absolute sequence position**: token `p` is row `j = p mod 64` of chunk `p div 64`, and `S_c`
is the fp32 state at the start of chunk `c`. `MMA` is `mma.sync.m16n8k16` bf16 -> fp32; `CHAIN64 /
CHAIN128` are 4 / 8 ascending k16 steps into one accumulator. Per token and head:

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

(the X solve's block orders -- diagonal-block T4 trees, the earlier blocks' T16 tree and `-X_bb P` --
are spelled out in `recipe.cuh`). Every quantity is **row-separable**: row `j` depends only on the
chunk's rows `<= j` and `S_c`. Absent rows (past the rows present, before the open rows) enter every
chain with `+0` coefficients, following the recipe's specified chains and reduction trees. Hardware
tests check this zero extension; diagonal-solve pruning retains the zero add needed to preserve
signed-zero behavior. Thus a kernel that sees 1 row, 17 rows or 64 rows of a chunk computes the same
bits for the rows it evaluates. From the zero state the delta chain is `+0`, so
`d = u` exactly (also checked on the hardware): a sequence's first chunk without an input slot needs
nothing from the state recurrence.

Claims, all **bitwise** (`tests/README.md` maps each to its test):
* (a) trainer forward == one-shot prefill (the trainer forward *is* the stateless prefill);
* (b) prefill split anywhere -- mid-chunk, on boundaries, one-token pieces -- == one prefill, outputs
  and every meaningful record byte;
* (c) prefill + N decode steps == one prefill, across chunk boundaries (the in-kernel resync);
* (d) any batch composition, packing, lane order, execution plan (sweep width, role placement and
  grouping, grid size, decode split 1/2/4/8 CTAs per head), CUDA graph or eager, NULL lanes with NaN
  inputs next to real ones, slot moves, forks, reused and NaN-poisoned pools.

Deliberately not claimed: bit equality with FLA, FlashInfer, vLLM or the retired `gdn_sm90`
strict fp32 token recurrence. Comparisons with `gdn_sm90` below are historical measurements,
not a supported benchmark lane in the current checkout. **Precision class.** Against a float64 reference of the same
mathematical function the tests require outputs and the boundary state within max-rel 1.5e-2 and
rel-L2 1e-2; measured, outputs land at max-rel ~6e-3 / rms ~4e-3 (FLA 5.4-5.9e-3 / 3.8e-3, `gdn_sm90`
2-3e-3 / 1.7e-3) -- the bf16 tensor-core class of FLA and FlashInfer, because `S^`, `u`, `w`, `d` and the
gates' products are bf16 operands. The state itself is fp32 and only rounded when used as an operand.

The trainer backward (`integration.py`) is FLA's chunked backward kernels fed **this forward's own
intermediates**: the trainer forward (`ops.trainer_forward`, the same output bits as the stateless
prefill) also writes, in FLA's layouts, the normalized q/k and their inverse norms, contiguous v, the WY
inverse `A = X`, `w`, the chunk states `h = S^` (value-major, FLA's `state_v_first`) and `v_new` = the
deltas. The backward then runs only FLA's backward kernels (`dv_local`, `dhu`, `dqkwg`,
`prepare_wy_repr_bwd`, the gate/beta backward) -- no l2norm, kkt/solve, w/u or state recurrence -- with
the dq/dk group sums over each key head's value heads and the l2norm backward fused into one pass of
this family (`csrc/backward.cu`). FLA's kernels are loaded through `fla_backward.py`, which checks the
names, argument lists and stage keywords it relies on and names what moved when an FLA checkout differs.
The gradients are those of the same function, not FLA's bits; the tests require, against a float64
reference, rel-L2 <= 1e-2 (<= 5e-2 for `dA_log`, `ddt_bias`) and rel-max <= 5e-2; against FLA's own
gradients max |diff| <= 5e-2 max |FLA| (the band used by the retired `gdn_sm90`); and the saved tensors within rel-L2
1e-2 of FLA's forward intermediates (measured ~3e-3). The backward has no determinism requirement.

**Memory tradeoff** (activations kept from forward to backward; bf16 unless noted). Per GDN layer and
token at hk/hv per rank: full saves = `qn, kn` 2x256 hk + rstd 8 hk + `v, w, v_new` 3x256 hv + `A` 128 hv
+ `h` 32 KB hv per chunk; `save_states=False` and FLA keep q/k/v/A (+ FLA's gates). Qwen3.5-35B-A3B,
30 GDN layers of 40, trainer TP4 (hk 4, hv 8):

| T per microbatch | full saves / layer | lean / layer | FLA / layer | full, 30 layers | lean (= FLA), 30 layers | extra over FLA |
|---|---|---|---|---|---|---|
| 8192 | 110 MB | 42 MB | 43 MB | 3.3 GB | 1.3 GB | +2.0 GB |
| 20480 | 274 MB | 106 MB | 107 MB | 8.2 GB | 3.2 GB | +5.0 GB |

Full saves are the default (fwd+bwd 1.31-1.41x faster than FLA's vs 1.17-1.19x lean; PERFORMANCE.md);
`gdn_cpr_sm90_core(..., save_states=False)` is the choice when the extra GBs per microbatch are not
available. With per-layer activation recompute the difference is live for one layer only.

## Design

### The state record (`csrc/state.cuh`)
One record per (slot, value head), 168,704 bytes: the fp32 boundary state `S_c` [128 v][128 d]
(64 KB), its bf16 image `S^` stored as the mma A-fragment image (a decode step reads it with one
16-byte load per k16 step), and the open chunk's rows `[0, pos mod 64)`: `k^` (the byte image of a
`Wide<64>` tile), `v` and `d` value-major (the image of a `Cols<128>` tile: 16-row slabs, column chunks
contiguous, so a column prefix moves with one bulk copy per slab), the X rows (fp32), the open 16-row
block's P rows, `G` and `beta`, and `pos` (8 equal copies -- one per decode CTA of a head, so the CTAs
never order against each other). Rows past `pos mod 64` hold anything (stale rows, NaN) and are never
read as data. Memory cost: 2.6x the retired `gdn_sm90`'s 64 KB fp32 state per (slot, head).

### Prefill: a plan and two passes (`csrc/prefill.cuh`)
* **Plan** (one CTA): reads each sequence's input position from its record, numbers the pack's chunks
  densely (sequence `n` owns chunks `[chunk0[n], chunk0[n+1])`, so a stateless pack's chunk order is
  FLA's), maps each chunk to its sequence and zeroes pass 2's counters. It precomputes the two-pass output
  traversal once, replacing repeated searches by output workers; sequence-owned modes instead sort
  sequences by decreasing chunk count. It traps on a `cu_seqlens` that
  does not start at 0, end at `T` or increase, or that needs more chunks than the host sized.
* **Pass 1 (`wy.cu`)**, one CTA per (chunk, value head), all chunks in parallel: loads the rows (old
  rows of a continuing sequence from the input slot's record), normalizes `k^, q^`, the gates and `G`,
  `KK/KQ` by mma.sync, `L`, `M`, the blocked X solve (diagonal blocks, then the earlier blocks level by
  level, a row x 4 columns per thread), `xu, xw`, and `w, u` as two swapped-operand WGMMA chains (one
  warpgroup each: A = the xw / xu tile, B = the k^ / v tile read MN-major), and writes `W, U, M, K, Q`
  and the gates as tile images (bulk copies).
* **Pass 2 (`sweep.cu`)**, two ordered launches (four launches total including plan and WY):
  - *sweep roles*, one per (sequence group, head, 16 or 32 value rows), walk the chunks sequentially
    carrying the state in registers. They evaluate the transposed products so the value rows are the
    WGMMA `N`: the state is `S^T` in two m64n16/m64n32 accumulators, the deltas are `D^T = W S^T` (A =
    the W tile, B = `S^` written by `stmatrix.trans`), the boundary is `S^T += k^T d~^T` (A = the `k^`
    tile read MN-major, B = `d~`). A chain step is an m64n16/n32 (the chains are latency-bound per step).
    The width is an execution choice: 16 rows while the sweeps fit side by side (`nseq * hv * 8 <= 128`),
    else 32. `S^` and the deltas of each chunk go to the workspace through a publisher warp (bulk
    stores); the role then writes the sequence's
    boundary state (`S`, `S^`) to its output slot.
  - *Groups:* a role holds one sequence, or -- for a pack of many short sequences (more roles than
    SMs, at most 8 chunks per sequence on average) -- a strided group of them (sequences `g, g + groups,
    ...`), one after another through one pipeline, so the role's fixed cost is paid per group and every
    role starts at once; chains stay within ~64 chunks.
  - *output units*, one per (chunk, head, 64 value rows), taken in production order (k-major within each
    round of sequences) from a counter by persistent workers: a producer lane fills two operand buffers
    (bulk copies, after the entire sweep launch has finished) ahead of the consumer warpgroup, which
    computes `o = CHAIN64(d, M; CHAIN128(S^, q^) e(G))`. A sequence's first chunk without an input slot
    reads `U` and zeros instead (`d = u`, `S^ = 0`) and waits on nothing, and a sequence the sweep has
    nothing to do for -- no input slot, one open chunk -- has no role at all. The last chunk's units write
    the output slot's open-chunk rows and position where the sweep's next sequence would otherwise wait
    for them (grouped roles) or there is no sweep; otherwise the role writes them beside its state.
  - *Placement:* one CTA owns each sweep role. After every sweep finishes, a persistent output grid
    (at most 2 CTAs per SM normally) consumes the completed workspace. Each launch uses its own shared
    layout for its entire lifetime; no CTA switches between sweep and output roles.

### Fully fused and prepared prefill (`fused.cu`), execution modes
Both modes assign one CTA to each (sequence, head), longest sequences first. Each of its two
warpgroups owns 64 value rows, keeps the fp32 boundary state in registers throughout the sequence,
and evaluates the same `slab_step`: deltas, state update and outputs through m64n64 WGMMA chains.
The swapped-operand chains are the transpose of the recipe's chains, bit for bit (including seeded
chains; `test_mma_facts_gpu.py`). Both variants compile without register spills. No CTA waits on another.

* **Fully fused:** `wy_chunk.cuh` prepares each chunk directly in shared memory before the state/output
  step. No intermediate operands or state go through global memory. Next-chunk raw-input prefetch was
  tested but slowed this implementation; it is not enabled.
* **Prepared:** the parallel WY kernel prepares the pack's chunks, then the sequence-owned CTAs consume
  those tiles through two shared-memory buffers. Bulk copies of the next chunk overlap the current
  state/output step. The boundary state and deltas never go through the global hand-off workspace.
  Trainer saves and engine records still go to their required destinations. This retains the expensive
  WY work's chunk parallelism while removing the sweep/output coordination and state hand-offs.

`ops.choose_prefill_mode` selects prepared mode for the measured crossover: at least 16 sequences and
64 sequence/head items, all lengths greater than 64, mean length at most 1280 and longest length at most
twice the mean. This requires host `cu_seqlens_cpu`; unknown or skewed lengths, single-chunk sequences,
and few long sequences keep the two-pass path. Fully fused remains available to private tests and
benchmarks; it has no broad crossover advantage over prepared on the measured grid. These thresholds are
performance choices, not numerical requirements.

Stateless packs whose exact chunk bound proves every nonempty sequence is a multiple of 64 use
separate full-chunk kernel instantiations. This removes partial-chunk and state-slot branches without
changing arithmetic. Unknown bounds, partial chunks and stateful calls retain the general kernels.

The full prefill test battery runs in all three modes. Direct comparisons check outputs, meaningful
record bytes and every trainer save; slowly decaying states over many chunks are also compared with
independent decode. The public `prefill`/trainer interfaces are unchanged.

### Forward progress of pass 2 (structural)
Plan, WY, sweep and output are separate kernels launched in order on the same stream. Every input
workspace tile is complete before a dependent kernel starts. Neither sweep nor output has a cross-CTA
wait: all barriers order only that CTA's own bulk copies and warps. Thus progress does not depend on
CTA dispatch order, how many CTAs are resident, or another kernel's occupancy. Empty sequences and
slot moves are handled by their sweep CTA even when there are no output units.

Within a pack, input slots cannot alias another sequence's output slot (the caller contract). In-place
continuation reads its record during WY/sweep before the output launch finishes that record. Slot reuse
across calls follows stream order. The test-only `on_demand` schedule bit is now a compatibility no-op;
`oversubscribe` still expands the output grid and `one_group` changes sweep grouping.
`tests/test_forward_progress_gpu.py` forces this path and replays graph-captured stateful packs with
in-place and cross-call slot reuse, a grid of 8 output CTAs per SM and another prefill competing for
SMs. A child-process watchdog makes a hang fail the test.

### Decode (`decode.cu`)
One launch, no workspace, no host involvement (graph-capturable). A step for position `p` evaluates row
`j = p mod 64` of the chunk arithmetic from the record's rows `[0, j)` and appends row `j`; when `j = 63`
the same launch evaluates the boundary (`S_{c+1}` and `S^`) -- the in-kernel resync. A head is split over
`R` CTAs (1/2/4/8; `choose_decode_split`: 4 for <= 64 heads, 2 for <= 128, 1 beyond), CTA `r` owning value
rows `[128r/R, 128(r+1)/R)`. Loads: the slot index, then its `pos`; `S^` fragments are issued before `pos`
arrives; the rows present come by bulk copies (key side: `k^`, X, P; value side: this CTA's `v`, `d`
column slabs). Nothing is cleared: the u/w/o chains skip their k16 steps past row `j`'s block (a step
whose B column is all +0 leaves the accumulator bit-identical -- checked), and the operand elements
past `j` inside that block are masked to +0 in registers, which is exactly the zero extension. Appending
row `j` in place happens inside the step, so an interior step ends at its output.

### Alternatives rejected (historical measurements)

The [archive instructions](benchmarks/README.md) locate the original performance narrative.
* Token recurrence for the outputs instead of chunk form: loses at every size.
* Overlapping pass 1 with the sweep -- a side stream spinning on pass-1 flags, or PDL with the sweep as
  primary -- can deadlock (a spinning CTA can starve the kernel it waits for); PDL the other way round and
  staged prefill are safe but only save a launch gap or lose to per-stage ramps.
* Cluster multicast of W/k^ to a head's slab CTAs, two consumer warpgroups per sweep CTA, consumers
  storing to the workspace themselves: all slower (lockstep, shared tensor pipe, copies on the chain).
* A persistent pass 1, and a 512-thread pass 1 sharing a key head's work across two value heads: slower
  (no free shared memory to prefetch; one 16-warp CTA per SM loses the overlap of two 8-warp CTAs).
* Chunk size 16: ~6 us faster decode at N=512 but ~2x slower prefill.
* Skipping the zero-state delta chain and the last boundary update of stateless sequences inside the
  sweep step: bitwise, but the extra branches cost the long chains ~3% (register allocation).
* Pass 1's KK/KQ as WGMMA chains instead of mma.sync: bitwise, 1-10% slower pass 1 (the epilogue, not
  the products, is the cost).

## Gaps
* **The requested FlashInfer/FLA speed target remains unmet.** Prepared mode improves many-sequence
  training forward, but the full 16–512-sequence grid still has rows slower than the faster vendor.
  `PERFORMANCE.md` reports actual trainer saves separately from output-only prefill at trainer head
  counts. The earlier “train fwd” many-sequence table timed only the latter. The benchmark's strict
  `--require-vendor-parity` check fails on slower, incorrect or missing measurements.
* Fully fused raw-input prefetch has no measured benefit yet. The prepared mode pipelines completed
  WY tiles instead, at the cost of a smaller global workspace. Neither this compromise nor faster
  dispatch establishes vendor parity.
* Pass 1 pays a first-execution cost: a CTA's phases run ~2x slower the first time their code executes on
  an SM, ~15K cycles per SM per launch -- instruction fetch of ~86 KB of straight-line code.
* Pass 1's blocked X solve (earlier blocks level by level, ~5 us of a ~17 us CTA) is its largest phase.
* Trainer backward: FLA's `dhu` and `dqkwg` are the largest remaining pieces; `dqkwg` recomputes per
  value head what the forward's output units already hold.
* Decode at N = 1 is a dependent chain of ~3.3K cycles after the rows land.

## Tests and tooling
`tests/` (pytest, SM90; the prefill tests run in all three modes): identity and splits, slots and NULL lanes, packs of many sequences
(grouped roles), poisoned records, composition and graphs, a graph/eager stress test with slot reuse,
forward progress under the worst schedule, the engine state, gradients, and the hardware facts the
identity rests on (`test_mma_facts_gpu.py`). Run with `ISOEXEC_GDN_CPR_SM90_BUILD_DIR` pointing outside
the synced tree. [PERFORMANCE.md](PERFORMANCE.md) summarizes the dated measurements and links
the retained comparison data. `python -m isoexec.ops.gdn.gdn_cpr_sm90.bench` writes fresh results
for the current comparison lanes; use the [archived revision](benchmarks/README.md) to reproduce
the historical lane set.
