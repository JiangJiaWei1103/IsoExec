# gdn_cpr_sm100/tests

Claim -> test, one row per claim. Every equality claim compares integer views (`_fixtures.biteq`), never a
tolerance; the only tolerance gates are against a float64 reference of the same mathematical function.

Run under the lease, always:

```sh
python tools/gpu_lease.py -- python -m pytest isoexec/ops/gdn/gdn_cpr_sm100/tests -q
CUDA_VISIBLE_DEVICES= python -m pytest isoexec/ops/gdn/gdn_cpr_sm100/tests -k cpu -q
```

Point `ISOEXEC_GDN_CPR_SM100_BUILD_DIR` outside the source tree.

## Hardware facts the identity rests on

| Claim | Test |
|---|---|
| `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` exists and runs on `sm_100a` | `test_mma_facts_gpu.py::test_mma_sync_m16n8k16_bf16_exists_on_sm100` |
| the same chain gives the same bits across launches | `::test_the_same_chain_is_deterministic_across_launches` |
| lane, warp, CTA and SM do not enter the bits (rows and columns permuted, problem moved) | `::test_placement_invariance` |
| a chain with its operand roles exchanged is exactly its transpose (every product in `slab.cuh` is transposed) | `::test_swapped_operand_roles_is_exactly_the_transpose` |
| a k16 step whose B k-slice is all +0 may be SKIPPED, bit for bit (the zero extension) | `::test_a_k16_step_whose_b_slice_is_plus_zero_can_be_skipped` |
| a k16 step whose **A** k-slice is all +0 may be SKIPPED (the k-step pruning of the u / w and M d chains; the two rows above it, composed, evaluated end to end) | `::test_a_k16_step_whose_A_slice_is_plus_zero_can_be_skipped` |
| the A operand facing such a slice only has to be finite | `::test_the_a_operand_facing_a_zero_slice_is_irrelevant` |
| a chain seeded with +0 never holds -0 | `::test_a_chain_seeded_with_plus_zero_never_holds_minus_zero` |
| **a NON-FINITE A row reaches only its OWN output row** (NaN, +Inf, -Inf; the other fifteen rows bitwise) | `::test_a_nonfinite_a_row_reaches_only_its_own_output_row` |
| the mma.sync issue-rate ceiling and the cuBLAS/tcgen05 ceiling (reported, not asserted) | `::test_issue_rate_ceiling_is_recorded` |

## Accuracy against a float64 reference of the same function

| Claim | Test |
|---|---|
| prefill within max-rel 1.5e-2 and rel-L2 1e-2, for lengths from 1 to 1024 and both decay regimes | `test_identity_gpu.py::test_prefill_matches_the_float64_reference` |
| every per-rank Qwen3.5 geometry (2/4, 4/8, 16/32 and hv == hk) | `::test_every_geometry_matches_the_reference` |
| the boundary state a record stands for | `::test_boundary_state_matches_the_reference` |
| a continuation from a loaded initial state, outputs and final state | `::test_continuation_from_a_loaded_initial_state` |
| lengths past the reference's practical reach (1024, 4096, 2048+2048): finite, repeat-bit equal, and equal to the same pack split at a chunk boundary | `::test_long_sequences_are_finite_and_repeatable` |
| **every row count from 1 to 64 inside a chunk, compared PER ROW** (max-rel 4e-2, rel-L2 2e-2) | `::test_every_row_count_in_a_chunk_matches_the_reference_per_row` |
| **every open-chunk offset (0, 1, 15, 16, 31, 32, 47, 48, 63), compared PER ROW** | `::test_every_open_chunk_offset_matches_the_reference_per_row` |
| **the X entries the k-step prune calls `+0` ARE the bit pattern 0x0000**, on real data, read out of the trainer's `A` save | `::test_the_rows_the_prune_calls_zero_are_exactly_zero` |

**The two per-row relations are the answer to a structural blindness, and the reason their bound is looser
than the whole-tensor one.** The k-step prune is a function of the TILE and not of the call -- that is
exactly what makes every call shape agree with every other -- so the cross-shape bitwise relations below
cannot see a prune that dropped a step that was NOT free: every shape would be wrong by the same amount and
they would still agree. Only a comparison against the mathematics can see it, and it has to be PER ROW
(`nrow` crossing 16, 32 and 48 is where the pruned k-step count, `rmax`, and the set of written d / d~ tiles
all change; comparing the tensor as a whole lets one bad row hide under 63 good ones). The bound is 4e-2 /
2e-2 rather than 1.5e-2 / 1e-2 because a per-row scale removes the averaging: over all 2,080 (nrow, row)
comparisons the worst row is 1.64e-2 while the whole tensor of the same call is 5.2e-3, and the worst rows
are row 0 of a fresh sequence -- one 128-long bf16 dot (`o_0 = (k^_0 . q^_0) beta_0 v_0` off a zero state)
whose own scale is 5.3e-3 against the tensor's 1.07e-1. What the bound has to catch is not a last-bit
change: a k16 step wrongly dropped from a four- or eight-step chain removes an eighth to a quarter of the
sum. Beside it, `test_the_rows_the_prune_calls_zero_are_exactly_zero` gates the prune's PREMISE bitwise --
`A` is `rn(X)` row `j` over all 64 columns, exactly the operand the pruned chain reads -- and with the
A-slice skip fact measured end to end in `test_mma_facts_gpu.py`, premise plus fact is the whole argument.
What is still absent is a `GDN_NO_PRUNE` instantiation bit-compared against the pruned one.

**Round 4 added the fact the load pruning's strongest form needs.** "A discarded accumulator element does
not have to be finite" was measured only for FINITE junk (`::test_the_a_operand_facing_a_zero_slice_is_irrelevant`,
mode 4); `::test_a_nonfinite_a_row_reaches_only_its_own_output_row` measures the form the sources actually
assert -- a NaN or Inf in A row `i` changes D row `i` and no other row. It became load-bearing rather than
incidental with the prepared two-launch mode, whose launch-A CTAs inherit a predecessor's fp32 scratch as
their stale `q^` rows and therefore see NaN where the one-launch kernel sees the previous chunk's finite
`q^`.

The fixtures default to a WEAK decay (`make(..., slow=True)`). With the sm90 fixtures' `A_log` range
`e(G_63)` underflows inside one chunk, so a broken cross-chunk state carry still matches the reference;
the weak-decay data is what makes the boundary state observable. Both regimes are run for prefill.

## One identity, bitwise

| Claim | Test |
|---|---|
| (a) trainer forward == one-shot prefill, in both save modes | `test_identity_gpu.py::test_trainer_forward_is_the_stateless_prefill` |
| (b) a prefill split anywhere -- mid-chunk, on boundaries, into one-token pieces -- == one prefill, outputs and every meaningful record byte | `::test_prefill_split_anywhere_equals_one_prefill` |
| (c) prefill + N decode steps == one prefill, across chunk boundaries (the in-launch resync) | `::test_prefill_then_decode_equals_one_prefill` |
| (c) a sequence fed entirely one token at a time, over two boundaries | `::test_decode_only_stream_equals_one_prefill` |
| stateful prefill == stateless prefill | `::test_stateful_prefill_equals_the_stateless_one` |
| repeat launches are bit identical | `::test_repeat_launches_are_bit_identical` |
| **(e) every phase-1 EXECUTION PLAN == every other** (`ops.PLANS` 0 / 1 / 3 / 4 / 7), 9 shapes x 4 geometries | `::test_every_execution_plan_is_bit_identical` |
| **(e) the same on a 70-step decode stream, outputs AND record** | `::test_every_execution_plan_agrees_on_a_decode_stream_and_its_record` |
| **(f) the PREPARED TWO-LAUNCH prefill == the one-launch kernel**, 9 shapes x 4 geometries | `::test_the_prepared_two_launch_mode_is_bit_identical` |
| **(f) the same on a STATEFUL pack at every open-chunk offset** (7 offsets x 5 packs), outputs AND record | `::test_the_prepared_mode_agrees_on_a_stateful_pack_and_its_record` |
| **(f) the same across a slot move with a NULL lane** | `::test_the_prepared_mode_agrees_on_a_slot_move_and_a_null_lane` |
| **(f) the same on a 70-step decode stream off a PREPARED prefill's record**, 4 geometries | `::test_the_prepared_mode_agrees_on_a_decode_stream_and_its_record` |
| **(f) the composition shapes the rule DECLINES -- a fork, empty sequences, a stateful T = 0 pack, a 0xFF-poisoned pool -- forced through it** | `::test_the_prepared_mode_on_the_composition_shapes_the_rule_would_decline` |
| the prepared mode's selection rule reads only the call's SHAPE | `::test_the_prepared_selection_rule_reads_only_the_call_shape` |

**Why (e) is here and what it licenses.** The kernel selects a phase-1 execution plan by call kind -- a
prefill runs plan 3 and a decode step plan 0 -- because both of this pass's choices make a prefill faster
and a decode step slower (the parent README has the numbers and the cause). That selection is only
legitimate if the plans are indistinguishable in the bits, and this is the gate that says so. It is a
stronger relation than the cross-shape ones: it holds the inputs and the call shape fixed and varies ONLY
who evaluates what, in which order, with which loop widths. It is also what lets the benchmark measure a
before and an after in ONE process and ONE provider rotation, which is the only way those two numbers are
comparable.

**(f) is the same argument for a LAUNCH STRUCTURE rather than a loop shape, and it carries more weight.**
The prepared mode (`csrc/prepared.cu`) evaluates phase 1 in a launch of its own, one CTA per (chunk, value
head) across the whole machine, and phase 2 in a second launch that walks each sequence's chunks with the
fp32 state in registers. Nothing in the recipe moves -- `wy_chunk` and `slab_step` are the same functions
with the same `ChunkGeo`, and what passes between them is the shared-memory TILE IMAGE copied verbatim
through global memory, which is a copy and not a rounding. What DID have to move is the state record's
open-chunk sections: chunk 0 reads them and the sequence's last chunk writes them, which is one CTA in
order in the one-launch kernel and two CTAs racing across launch A's grid whenever `slot_out == slot_in`.
So launch A writes no record byte and launch B carries them over, and the stateful relation above -- every
open-chunk offset from 0 to 63, with `state_equal` on the record and not only on the outputs -- is the test
that would see that carry go wrong. Which mode runs is chosen by `ops._use_prepared` from the call's token
count, sequence count and head count alone, so a call's arithmetic cannot depend on what else is in the
batch; these relations are why that choice is an execution choice.

**ROUND 5 RUNS EVERY ONE OF THE FIVE (f) RELATIONS ON FOUR FORMS OF PHASE 1, NOT ONE**
(`_PREP_FORMS` in `test_identity_gpu.py`), and that is what licenses the pass's four execution changes:

| form | `ops.PLANS` | what differs |
|---|---|---|
| shipped | `prepared` | launch A on a phase-1-only 112,896-byte layout at **two CTAs per SM**, with `u` and `w` OVERLAID on `L`/`X`/`P` and the open-chunk carry written inside `wy_chunk`; launch B's delta and output-seed chains FUSED into one k-loop; the prologue one 32-byte `ChunkRec` |
| round 4 | `prepared_round4` | launch A on the one-launch kernel's 194,816-byte layout at one CTA per SM, the three-deep dependent global prologue, launch B unfused |
| pre-kernel | `prepared_prekernel` | `k^`, `q^`, `KK` and `KQ` evaluated once per (chunk, KEY head) by a third launch and read as accumulator FRAGMENTS, so launch A evaluates neither the l2 norm nor the two 64 x 64 products; **built, gated, and not shipped -- it measured a loss** |
| unfused | `prepared_nofuse` | launch B's delta and output-seed chains as two k-loops |

Between them these say that **which shared address a tile lives at, how many CTAs of a launch are resident,
where a scalar was read from, which launch evaluated a contraction, and whether two chains share a k-loop**
do not enter the arithmetic. Two are load-bearing in a way worth naming: the overlay means `u` and `w` are
written over bytes that held `L`, `X` and `P` in the SAME chunk, so a lifetime error would be a
wrong-operand error rather than a crash; and the pre-kernel means the `k^` rows of a continuing sequence's
first chunk are read from the KEY LEADER's record rather than the value head's own, which is exact only
because every value head of a key head writes the same `k^` bytes.

**One coverage note, and it is a LOSS this pass has to own.** Round 4's rule fired on ordinary battery
shapes (`T >= 128 nseq`), so the DEFAULT-plan relations of the whole battery straddled the two launch
structures for free. Round 5's rule is `T >= 256 nseq`, so fewer of them do, and the licence now rests
entirely on the relations that FORCE a prepared plan. That is the same set it always formally rested on;
what is gone is the accident that made it redundant.

## (d) Composition: nothing about the request or the plan enters the bits

| Claim | Test |
|---|---|
| slot placement is independent (three placements, outputs and records) | `test_splits_and_slots_gpu.py::test_slot_placement_is_independent` |
| a sequence alone == its rows inside a pack (batch composition) | `::test_a_sequence_alone_equals_its_rows_inside_the_pack` |
| lane order within a decode step is independent | `::test_lane_order_within_a_decode_step_is_independent` |
| empty sequences, and a stateful T = 0 pack that still moves its slots | `::test_empty_sequences_and_a_zero_token_pack` |
| a sequence moved between slots mid-stream | `::test_a_sequence_moves_between_slots` |
| a fork: two sequences read one input slot | `::test_a_fork_two_sequences_read_one_slot` |
| a NULL lane with NaN inputs beside real lanes leaks nothing | `::test_null_lanes_and_nan_neighbours_do_not_leak` |
| a pool poisoned with 0xFF everywhere is not read past the open chunk | `::test_a_poisoned_pool_is_not_read_past_the_open_chunk` |
| CUDA graph replay == eager, outputs and record | `test_composition_gpu.py::test_decode_graph_replay_equals_eager` |
| a captured step replayed across a chunk boundary == eager steps | `::test_graph_replayed_repeatedly_advances_like_eager_steps` |
| another launch competing for SMs cannot change the bits | `::test_prefill_launched_beside_another_prefill_is_unchanged` |

## Declarations (no CUDA)

| Claim | Test |
|---|---|
| `ARCH == "sm100"`, impls are sm100-only, one impl id on all three owed ops, version 1 | `test_contract_cpu.py` |
| the impl id is not the sm90 spelling (the id is the recipe) | `::test_impl_id_is_not_the_sm90_spelling` |
| the public surface and the required arguments match the sm90 package | `::test_public_surface_matches_the_sm90_package` |
| importing declarations never compiles a kernel | `::test_no_import_builds_a_kernel` |

## The diagnostic phase timeline

`ops.decode(..., timeline=<int64 CUDA tensor [ops.TIMELINE_SLOTS]>)` -- and now `ops.prefill` with
the same argument, which is how the FULL-chunk timeline is taken -- makes CTA 0's thread 0 store
`clock64()` at each of twenty-two phase boundaries of ONE chunk -- `ops.prefill(..., timeline_chunk=k)`
picks which, and that argument is new because **chunk 0 is not a steady chunk**: it alone reads the fp32
boundary state from global memory (64 KB a head, 64 `LDG.E` a thread), so a per-chunk cost read off chunk 0
overstates `state in, S^, open d` by about two thousand cycles and the previous pass's table is chunk 0. `ops.PHASE_LABELS` names the
twenty-one intervals between them. It is a predicated null test per phase, `nullptr` in every production call,
and it touches no arithmetic -- the batteries above run with it compiled in and are bitwise unchanged. It
is what produced the per-phase table in the parent README, and it is the measurement to repeat before any
scheduling change.

**ROUND 5 ADDED THE TWO STAMPS THAT ARE NOT INTERVALS OF A CHUNK** (`ops.PHASE_STAMPS`, slots 22 and 23):
`clock64()` at the kernel's FIRST and LAST instruction, so `timeline[0] - timeline[22]` is the CTA prologue
and `timeline[23] - timeline[21]` the epilogue. They exist because the fourth Fable review found that 1.5 to
3.7 us of a decode step sat outside the twenty-one ticks and every decode model in the parent README was
built on the ticked cycles alone. Measured, the prologue is 0.65-0.75 us (the two-deep
`slot_in[n]` -> `pos(si, h)` chain) and the epilogue 0.08-0.11 us, so the REST of that gap -- about 2.3 to
3.6 us -- is launch and drain outside the CTA entirely. `GDN_STAMP` is the same predicated null test the
other ticks are.

## Not covered here

* **The trainer backward.** `integration.py` is written against FLA's backward stages, which are not part
  of the vendored forward subset in `gdn/shared/vendored_fla`. This machine has no flash-linear-attention
  source checkout (`ISOEXEC_FLA_SOURCE` unset, no `third_party/flash-linear-attention`), so the gradient
  battery cannot be driven here and is absent rather than passing. The forward half of the trainer path
  (`trainer_forward`, its saves and their bit equality with `prefill`) IS covered above.
* **The engine state machine.** `gdn/shared`'s lifecycle driver needs the convolution seam, which is a
  different package on sm100; see the parent README's "Remaining gaps".
