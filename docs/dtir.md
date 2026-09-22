# DTIR - Deterministic Tile IR

## 0. Contract and vocabulary

One logical output gets the same bits regardless of batch composition, prefill vs decode, chunking, and how many workers ran the kernel. Floating-point addition is not associative, so every reduction's order and grouping must be pinned in advance and never derived from those things. Each op keeps one numerical program across every shape it serves; different ops may differ.

Numerical parameters may depend on **deployment-fixed** axes (hidden size, head dimension, K and N of a weight, vocabulary, experts, top-k, dtype, quant format, tensor-parallel degree, max context) and never on **request-varying** ones (batch, sequence and KV length, token count, chunk boundary, split count, grid, SM count). Anything on an arithmetic path is fixed; tiling in the output dimensions, threads, ownership, pipelining, staging, and launch count are free.

- **Chain**: reduce sequentially, one running accumulator. **Tree**: reduce pairwise, several independent partials merged afterwards.
- **Segment**: a fixed slice of the reduced axis, reduced on its own into a partial; segments are merged by a declared chain or tree. The segment size is numerical; who evaluates which segment is not.
- **Atomics**: threads adding into one memory location in arrival order. With three or more contributors the order, and so the bits, change run to run. Two contributors are order-free.
- **Live state**: an accumulator still being updated. A tree needs one per level; a chain needs one. At GEMM-tile or attention-accumulator size, a second live state already does not fit in registers.
- **Exact reducer**: max, min, integer sums and prefix sums, total-order selection. Order-free, so no pinned topology, but they need a NaN, tie, or overflow policy.
- **Empty**: a segment or slot with no real data. It must be skipped by an explicit rule, never by adding or multiplying by zero, which breaks on infinities and NaN.

## 1. GEMM and linear projections

**Fix.** One accumulation history per output element. K consumed in the tensor core's fixed step order. If K is split, the segment size is a function of K published per weight, never of M, the grid, or the CTA count. Every segment starts from zero. One declared merge per weight, a balanced tree or an ascending chain; atomics only for exactly two partials. Partials cross boundaries at full precision; accumulators never spill. Input formats declared (no silent tensor-float substitution). Zero padding at the end of K only when all operands are finite.

**Why it breaks.** Decode has too few output tiles to fill the GPU, so libraries split K and merge with atomics, or pick a split count from the shape; both change the grouping with the batch. Stream-K derives the K range from the grid. Spilled accumulators and silent precision substitution are different programs.

**Strategies.**

- *Unsplit chain.* One worker per output tile over all of K. Zero overhead when tiles outnumber SMs; latency-bound and mostly idle at decode with narrow weights. Use for prefill, training, short-K and wide weights.
- *Fixed segments merged by a tree.* Parallelism multiplied by the segment count, which is what decode needs. A worker owning several segments needs several live accumulators, so at full tile size each CTA owns one segment and the tree is evaluated elsewhere. Publishing partials costs traffic and a pass; when compute is already saturated that **is pure overhead.**
- *Chain of segments.* Two live states regardless of how many segments a worker owns, so it fits on-chip where a tree would not; nearly free under saturated compute. But the merge is serial, so cross-worker parallelism gains less.
- *Fixed split per weight.* The segment count is a table over (K, dtype, weight) chosen by regret across the phases the weight serves; both sides compare a digest. Prefer smaller splits on ties, since a two-way split can stay on-chip at training scale.
- *Persistent schedulers* hand out whole segments, never raw K ranges; dynamic hand-out fixes tail waves, splitting K to balance waves rarely pays.
- *Where the merge lives:* registers (two-way only), TMEM (the way to keep a small split on-chip at training scale), global memory folded elementwise by the last arriver (right at decode), a separate kernel. Who merges may be arrival-chosen; the order may not.
- *fp8:* hardware block scaling makes the group boundary irrelevant; software scaling makes the promotion cadence part of the program. Anything feeding a requantization amplifies upstream ordering differences, so exactness upstream matters most.

| Regime | Strategy |
| :---- | :---- |
| Prefill / training | unsplit chain, two-CTA, TMEM double buffer |
| Decode, narrow weight | one segment per CTA, tree merged from global memory |
| Decode, medium tile count | two segments, on-chip or fan-in-two atomics |
| Short K or very wide N | never split |
| Training on a weight decode must split | small split merged in TMEM or as an on-chip chain |

## 2. GQA attention

**Fix.** The KV tile width (every tile boundary is a merge, so it is numerical, unlike a GEMM's K staging). The per-tile arithmetic: max, exp2 implementation, rescaling, and accumulating P·V directly into the rescaled accumulator. The row-sum order. If keys are split, a fixed segment size anchored at key 0 of each sequence and one fixed tree over segments, cut only at nodes. The merge arithmetic with one normalization at the end. An empty state with a finite sentinel and an exact integer emptiness test. Full-precision partials. Each query's global position. The accumulator reset at every segment start. Masked scores replaced before the max; masked values finite; padded decode rows discarded.

**Why it breaks.** Split-KV kernels fold partials in a chain whose length is the split count, and pick that count from occupancy. Autotuners pick the tile width per shape. Partials published in half precision. The row-sum fold taken from the register layout. A split past the end of a short sequence yields 0/0. A chunk computed with a chunk-relative position is a different program.

**Strategies.**

- *Unsplit chain per query tile.* No partials, no merge; the prefill program, with the FlashAttention-4 schedule (deep TMA ring, loader/MMA/softmax/correction warps, scores in TMEM, two-CTA at large head dimension) applying unchanged. At small-batch decode there are only batch × KV-heads workers, each latency-bound over the whole context: the safe-but-slow incumbent.
- *Fixed segments + tree in a combine kernel.* Each worker computes an aligned group of segments and publishes one state; a small kernel evaluates the tree. At decode the state is a few rows wide, so the tree is nearly free and parallelism scales with segments. Costs a second launch; a worker holding many segments keeps a merge stack in shared memory, so at large head dimension and long context *too few* splits are illegal too. Not a prefill strategy: a prefill state is a whole query tile.
- *In-kernel merge.* Last-arriving worker (integer counter after a fence) or a cluster leader evaluates the tree in one launch. For tiny batches where the second launch dominates.
- *Chain of segments.* One live state, merged elementwise from global memory; the only cross-worker recipe when a state is a full query tile. A third program. The *resumed* chain (continue from the carried state) is bitwise the unsplit chain and buys resumability, not parallelism.
- *Chunked prefill:* recompute each chunk's queries over the whole prefix with segments anchored at key 0, or carry the state (resumed chain). Prefix caching reuses KV bits, never attention state.
- *The tension:* the best prefill program (one segment, wide tiles) and the best decode program (fixed segments, tree) differ. Resolve on deployment-fixed axes: a segment size large enough that prefill has few segments, a prefill merge stack backed by L2, or a regret-chosen compromise.
- *FA4 features:* pipeline depth, warp roles, two-CTA, TMEM placement, exact-one rescale skip are free. Splitting exp2 between the special-function unit and a polynomial, lazy rescaling by threshold, and reciprocal normalization are declared variants that every kernel of the op must share.

| Regime | Strategy |
| :---- | :---- |
| Prefill | unsplit chain, FA4 schedule, two-CTA at large head dimension |
| Decode, small batch, long context | segments + tree in a combine kernel |
| Decode, tiny batch | segments merged in-kernel by the last arriver |
| Decode, large batch | same program, one segment per worker where legal |

## 3. MLA attention

**Fix.** The GQA rules, plus: QK as two ordered chains (latent, then rotary) into one accumulator; absorbed and non-absorbed attention are different programs chosen by each row's *role* (prompt vs generated), never by phase or shape; per-row position and empty rule when a tile holds several tokens of one sequence; the fp8 cache format and conversion point.

**Why it breaks.** As GQA, plus reversed tile order between "equivalent" kernels and non-finite pad inside the last tile. The 512-wide accumulator makes every live state four times as expensive as an ordinary head.

**Strategies.**

- *Unsplit chain.* Fine when batch × head-blocks fills the machine; the incumbent's pinned configuration, and an order of magnitude slow at small batch and long context. If the op ever splits, the unsplit path must evaluate the same tree with one worker, not a flat chain.
- *Segments + tree in a narrow combine kernel.* The leaf is a chain (one live state is all that fits); the combine holds one 512-wide vector at a time, so the tree costs a few registers, and a two-pass grouped combine evaluates the identical tree faster. Determinism costs about a percent; the split recovers long-context speed. Segment size from a table over head geometry and max context.
- *In-kernel merges:* cluster or last-arriver folds must slice the 512-wide state by columns; grid-barrier persistence buys nothing.
- *Chain of segments:* one live state, natural chunk carry; a worker that continues its accumulator across segments has silently produced the flat chain and must be refused.
- *Workers = segments:* a general ownership loop costs real performance from dynamic trip counts; one segment per worker under a plain grid is bit-identical and free. The grid may follow KV length; the segment size may not.
- *Blackwell:* 64 heads per CTA with the accumulator in TMEM; two-CTA is not a decode lever (K and V are the same tile, and pairs need twice the query rows); multicasting the latent tile is. The serial spine is the per-tile accumulator correction; skipping it at exactly one is free, lazy rescaling is a declared variant.
- *Prefill:* absorbed prefill is decode's program with a multi-row tile; non-absorbed prefill follows the GQA recipe; the trainer replays each row with the program its role dictates. Chunked prefill carries no attention state, so the latent projection must be batch-invariant.

| Regime | Strategy |
| :---- | :---- |
| Decode | segments + tree in the combine kernel, one segment per worker, two-pass combine |
| Decode, single sequence, latency-critical | last-arriver or cluster fold, column-sliced |
| Prefill | one segment; two-CTA for large query tiles; program by row role |

## 4. DSA sparse attention

Three sub-ops. The **indexer** is arithmetic that must be invariant. **Top-k** is a decision. **Sparse attention** is online softmax over a *list* of selected keys.

**Fix.** Indexer: the sum over heads is a declared fold over the logical head index (an ownership rule, never the thread layout); the scale placement; fp8 matmul order and full-precision scores; the window by logical key position. Top-k: a total order on an integer key with ties by lowest key index, NaN policy as a constant, a *stated* ascending output order (the attention folds in it), nothing from an atomic's return, a declared candidate bound with an identical fallback, a pad value below every real key. Sparse attention: segments over list positions from the head geometry and k; the per-segment recipe; a declared merge (chain, or a group tree used identically by one and many workers); global query position; exact emptiness; full-precision partials.

**Why it breaks.** Head folds from the CTA size; output slots from atomic arrival, which also truncates tie classes by timing; pad values mistaken for keys; the segment being the physical gather tile; causal bounds from tensor position; a permuted list changing segment membership.

**Strategies.**

- Indexer: full scan per query with the head fold inside one thread (no barrier, no cross-tile state); a key-axis split is pure ownership because keys carry no reduction; fusing indexer and selection is legal if the selector sees the same multiset.
- Top-k: radix select with an exact threshold and ascending scan compaction is order-free by construction (histograms are integer counts, slots are prefix counts); sorting composite (score, index) keys is exact but costly; per-block local top-k merges correctly only with the global k per block; multi-CTA radix for few long rows. Integer atomics for counts are fine; atomic returns as slots are not.
- Sparse attention: unsplit chain over the list (one live state, the 512-wide accumulator); fixed groups over list positions for small-batch decode, where the group count is shared with prefill because a chain over groups is not the flat chain; on Blackwell, accumulator in TMEM, warp-specialized gather, two CTAs paired along heads. Queries may not be stacked into the MMA's M dimension, since each has its own list.

| Regime | Indexer | Top-k | Attention |
| :---- | :---- | :---- | :---- |
| Prefill, large-batch decode | full scan | radix + scan compaction | unsplit chain |
| Small-batch, long-window decode | key split | multi-CTA radix | fixed groups with a combine |

## 5. MoE

**Fix.** Router: one score program; selection by (score key, lower expert id); a stated slot order; a declared renormalization fold; exact exp and divide; no batch-dependent capacity or replica rule. Dispatch: each pair's slot is an exact integer rank, never an atomic return; within-expert order canonical by token id, inert until a per-block scale or a split over the sorted axis couples rows, then hard; padding explicit, empties bypassed. Experts: the GEMM rules per row; the activation's rounding schedule; per-token scales free, per-block scales couple rows; software fp8 scaling makes the promotion cadence numerical, hardware scaling does not. Combine: one tree over the k slots in slot order, weight applied at full precision to the fully merged expert output, one rounding; atomics only for k = 2. Expert parallelism: never sum per-rank partial combines; ship each expert's output to the token's home rank and fold once; tensor-parallel experts cut only at segment nodes with a declared wire format.

**Why it breaks.** Arrival-ordered slots, so adding unrelated tokens reorders an expert's rows, which a per-block scale then exposes; FC2 split at non-segment points; single-launch atomic combines; per-expert half-precision accumulation; library GEMMs choosing splits per expert; an intermediate fp8 quantizer amplifying tiny upstream differences into full code flips.

**Strategies.**

- Router: one warp per token with exact warp-argmax rounds; fuse into the logits GEMM epilogue at prefill; a single persistent launch at decode; consumers read only the compact (token, slot) table.
- Dispatch: count then emit with integer histograms and prefix ranks, no slot atomics, chunk-composable; persistent at decode; padding to the tile is free under per-token scales and numerical under per-block scales.
- Experts: thin experts make token blocks small, so a live FC2 state is cheap and the register rule flips: an in-register tree over segments runs without spills, and on few-expert models splitting the intermediate width is the only parallelism that does not duplicate work. Segments split across CTAs merge elementwise in a narrow kernel. A persistent grouped scheduler hands out (expert, row block, tile, segment) freely. Fuse FC1, activation, FC2 with the intermediate in shared memory. On Blackwell, TMEM accumulators and two-CTA pairs that split M or N, never K. fp8: software scaling at decode, hardware scaling at prefill; on Blackwell the promotion window equals the scale group.
- Combine: a separate elementwise gather-combine that evaluates the segment tree and the slot tree together with one scalar of live state and no atomics. Folding in the FC2 epilogue would need token-major ownership; atomics are admissible only at k = 2.
- Expert parallel: exchange expert outputs to the home rank; tensor-parallel experts inside an NVLink domain for weight-bound decode; replicas chosen by (token id, expert id), never batch position; the trainer emulates the engine's wire rounding and compares a digest.

| Regime | Experts | Combine |
| :---- | :---- | :---- |
| Decode, thin experts | fused; segments split across CTAs to fill SMs | gather-combine kernel |
| Medium batch, many thin experts | in-register tree, one CTA per subtree | same |
| Medium batch, few fat experts | segments across CTAs; the split is the speedup | same |
| Prefill | persistent grouped scheduler, TMEM, two-CTA, hardware fp8 | same |

## 6. RMSNorm and LayerNorm

**Fix.** One fold over the hidden channels as a function of width and dtype: leaf map, in-leaf order, tree, operand orientation; never from threads, vector width, packing, tile, or batch. Full-precision accumulation, no fused multiply-add inside the fold. One epilogue: divide, add epsilon, a named rsqrt, one final cast. One input conversion; a fused residual rounds once and the norm reads those bits. Leaf count and vector width as tables over (width, dtype). Full-precision transport. An empty-leaf rule per state type (a Welford tuple differs from a sum of squares). The batch axis is free because rows share no arithmetic.

**Why it breaks.** The lowering builds the tree from the thread layout. Reduce-per-tile-then-add makes the tile numerical. Packed two-lane accumulation of one chain reassociates it. The assembler re-fuses packed multiply-adds even when told not to. rsqrt and fast-math chosen per target.

**Strategies.** Interleaved leaves (leaf `l` owns every S-th vector) so every step is a coalesced burst and the tile size is free. One row per warp with an ascending-offset XOR butterfly, which is bitwise the adjacent-pairs tree (descending offsets or shuffle-down trees are not). Wide rows: a warp group per row with one shared stage and one barrier. Narrow rows: several rows per warp, and packed instructions over chains that never combine. Very wide rows: streaming with staging or re-read. Fuse the residual add always; fusing the norm into the next GEMM is a different declared program.

| Regime | Strategy |
| :---- | :---- |
| Narrow rows, huge batch | several rows per warp |
| Medium rows | one row per warp, butterfly |
| Wide rows | warp group per row, one shared stage |

## 7. Remaining ops

- **Elementwise (RoPE, activations, residual, casts, embedding).** Only the scalar graph is numerical: fused or separate multiply-add, packed or scalar, the implementation of each transcendental, division form, cast points and rounding, constants. RoPE's sin/cos table is a shipped artifact or a pinned provider plus angle precision, at the absolute position. Fuse into epilogues; pairs must meet in one thread.
- **KV-cache append.** Data movement: no re-cast, slots from the logical position, consumer segments anchored to logical positions so page size is free.
- **Activation quantization.** One declared quantizer object (group, formats, floor, rounding, clamp order, cast mode, divide form). The max needs a NaN policy, not an order. Per-token groups are free; groups spanning tokens are refused. The precision entering the quantizer is part of the program.
- **lm_head log-softmax.** The sampled token's log-probability must match bitwise. Whether logits are rounded before the sum dominates. Fold over the global vocabulary id with a fixed top over the max tensor-parallel degree; ranks all-gather (max, sum) pairs, never a sum-all-reduce; online vs two-pass declared. Two floats of state per row, so the tree fits in registers; fuse into the lm_head epilogue.
- **Sampling.** Every decision is a total order on (value, vocab id); any algorithm is free. The candidate softmax is a chain in output order, since a tree would depend on the per-request k. Random bits indexed by (request, step, element). Gumbel-max with top-k has no inexact reduction.
- **Tensor-parallel collectives.** Split-K with ranks as the partition: a rank-ordered fold identical on every rank, independent of message size, chunking, and protocol; declared precision; refuse in-network reductions; two ranks are exempt. Libraries choose algorithms by message size, which differs a thousandfold between phases. One-shot ordered at decode, two-shot at prefill, or fold in the consumer.
- **Scans, linear attention, Mamba.** The prefix recipe is a declared object anchored at absolute position 0 with a deployment-fixed chunk. Prefill = decode forces a chain everywhere, chunk-shaped decode (recompute the partial chunk with the prefill path), or a position-anchored prefix tree. Integer scans are exact under an overflow bound.

## 8. Commonalities

- **One mechanism**: more than one accumulator reaching one output with an execution-chosen order, as atomics, as a partition following a request-varying axis, or as a merge derived from layout or tile.
- **One fix**: a segment size on deployment-fixed axes, one canonical merge, execution owns segments and cuts only at nodes. Inside a segment nothing changes, so pipelining, warp specialization, two-CTA, and TMEM survive.
- **A tile is numerical exactly when its boundary is a merge point.**
- **Chain vs tree is a register decision.** Put the tree where states are narrow: the decode attention state, a combine kernel, an elementwise global merge, TMEM. Thin MoE experts flip the rule. Chain, tree, and unsplit are different identities, chosen by declaration, never per worker.
- **Merges may live** in registers, shared memory, TMEM, a cluster, global memory by the last arriver, a separate kernel, or the consumer. Who merges may be arrival-chosen; the order may not.
- **Exact reducers** need policy, not order. **Decisions** are total orders on logical ids with a stated output order.
- **Empty is exact**: finite sentinel, integer test, verbatim bypass, reset at segment start, prefix stability, checked on infinities and NaN.
- **Global logical coordinates** are what masks, bounds, anchors, and ties read; batch slot, packing, page, and chunk offset are invisible.
- **Transport is full precision and rounds once.** **The scalar and tensor-core profile is part of every identity**, verified on the final machine code.
- **Capacity bounds a partition from both sides.** **Numerical parameters are regret-chosen tables** compared by digest at bind time.
- **Prefill = decode is a tension** resolved by one identity, a coarse segment size, program by row role, or chunk-shaped decode.
- **Generality costs more than determinism**: specialize execution within the identity.
- **Row coupling promotes conditional rules to hard**; quantizers amplify upstream differences.

## 9. Expose to the compiler or kernel agent

Logical coordinates and membership; the axis class of every parameter; first-class fold objects (segment size and count, leaf map, merge shape, orientation, seed, absent rule, tail rule, legal cut nodes); recurrence programs; the tensor-core descriptor (step, order, accumulator participation, fp8 and block-scale realization); the scalar graph per site; the quantizer program and its group class; decision contracts (key map, tie order, output order, tie bound, fallback, random-bit index); state types with full-precision transport and one rounding site; empty and exceptional rules; exact-reducer classification; capacity inputs (registers per live state and caps, TMEM, shared memory net of stages, workspace, SMs, cluster size, minimum tiles) giving an explicit legal set; cost inputs (tiles vs SMs, bytes, trips per segment, launch floors, L2 residency, message sizes); fan-in and atomic policy; barrier and handoff contracts; fusion boundaries and which roundings they remove; a row-coupling flag; emission constraints, artifact identity, a conformance oracle and relation suite; a policy digest compared at bind time; the architecture and toolchain scope of each item.

## 10. Scope

Blackwell primary, Hopper secondary, forward pass, single device. fp8 tensor cores differ between the two, so fp8 programs are architecture-scoped unless realized through a shared decoded path. Untested levers: merge stacks in TMEM, two-CTA on the fixed programs, warp-specialized gathers, cluster multicast. Open determinism questions: cross-architecture scalar math, Hopper fp8, library collectives across message sizes.
