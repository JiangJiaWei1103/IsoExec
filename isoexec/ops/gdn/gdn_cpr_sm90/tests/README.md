# SM90 GDN core, chunk-parallel with recurrent decode (`cuda_cpr_v1`) — claim map

```bash
PYTHONPATH=. $VENV/bin/python -m pytest -q isoexec/ops/gdn/gdn_cpr_sm90/tests     # GPU tests skip off SM90
```

Every prefill claim is checked in all three prefill modes: `conftest.py` runs the tests of the prefill
modules with two-pass, fully fused and prepared prefill forced (a test about the two-pass
schedule alone is marked `two_pass_only`).

`test_full_chunk_specialization_matches_general_and_decode` compares exact host bounds (the full-chunk
specialization) with general bounds in all three modes, including every trainer save, empty sequences,
slowly decaying state, and an independent decode stream.

Every equality claim is compared with `ops._testing.bitwise_equal` (integer views; `torch.equal` reports
`+0.0 == -0.0` and would lie). State equality (`_fixtures.state_equal`) means what a record *stands for*:
`S`, `S^`, every `pos` copy (and that the copies agree), and the open chunk's meaningful rows of
`kb`/`xb`/`gb`/`bb`/`vb`/`db`/`pb` — never the bytes past them. Numerical claims against the float64
oracle (`reference.gdn_reference`, `reference.materialize`) use tolerances, never bits.

| Claim | Test |
|---|---|
| Trainer forward (grad and no-grad) == one-shot stateless prefill == stateful prefill from fresh slots | `test_identity_gpu.py::test_trainer_forward_is_one_shot_prefill` |
| Every token by decode (in-launch boundary resync) == one prefill, output and state, every split 1/2/4/8; `S^ == rn(S)` | `test_identity_gpu.py::test_decode_stream_is_prefill` |
| Prefill of a head (1, 37, 63, 64, 65 tokens) + decode steps, the split changing every step, == one prefill | `test_identity_gpu.py::test_prefill_then_decode_is_prefill` |
| Non-zero initial state (`load_initial`): prefill == decode, and both match the oracle | `test_identity_gpu.py::test_load_initial_prefill_decode_and_oracle` |
| The identity is the gated delta rule: output and materialized state vs float64 (max-rel ≤ 1.5e-2, rel-L2 ≤ 1e-2; FLA lands at ~6e-3) | `test_identity_gpu.py::test_matches_float64_oracle` |
| Prefill split anywhere (mid-chunk, 1-token pieces, on boundaries; 15 patterns, one-token pieces alternately by decode) == unsplit | `test_splits_and_slots_gpu.py::test_prefill_split_anywhere_is_unsplit` |
| Slot moves (`slot_in != slot_out`) in prefill and decode; zero-length sequences are inert, and a zero-length sequence with distinct slots moves its record | `test_splits_and_slots_gpu.py::test_slot_moves_and_empty_sequences` |
| A stateful prefill of an all-empty pack (T = 0) still moves its records | `test_splits_and_slots_gpu.py::test_empty_pack_moves_slots` |
| 30 random prefill/decode calls on a NaN-poisoned pool (continuing, moved, restarted and stale slots, empty sequences), each call shape captured in a CUDA graph and replayed with new inputs, equal the same calls made eagerly (outputs and records, bitwise) | `test_stress_gpu.py::test_graphs_with_slot_reuse_match_eager` |
| The prefill sweep's width (16 or 32 value rows per sequential CTA) changes execution only: outputs and records remain bitwise equal for fresh/continuing packs, slot moves and empty sequences. The former on-demand role flag is a compatibility no-op after separating sweep/output launches. | `test_identity_gpu.py::test_sweep_width_is_execution_only` |
| Prefill is deterministic at trainer scale (hundreds of pass-1 CTAs, both sweep widths, 4 runs), each sequence equals its own single-sequence prefill, and the first sequence equals the decode stream -- catches proxy-fence races small packs hide | `test_identity_gpu.py::test_prefill_is_deterministic_at_scale` |
| 40 and 70 sequences (within and past the output units' k-major limit; empty ones), stateless, continuing from records at varied positions, or fresh into NaN-poisoned output slots, with the sweep roles grouped as chosen or all sequences of a head in one role, with and without the host copy of `cu_seqlens`: every output row and record == the sequence prefilled alone | `test_packs_gpu.py::test_many_sequences_equal_each_alone` |
| A continuation reads only its record's meaningful rows: every other byte of the input record NaN-poisoned, a prefill continuing it == the clean continuation | `test_packs_gpu.py::test_prefill_continues_from_a_poisoned_record` |
| Strided `a`/`b` views (columns of a fused projection) == contiguous | `test_packs_gpu.py::test_strided_gates_equal_contiguous` |
| hv / hk = 3 (Qwen3.6-27B): a prefill split mid-chunk and continued == one prefill | `test_packs_gpu.py::test_three_value_heads_per_key_head` |
| A fork (two sequences continuing one input slot into two output slots) == each continuation alone; the shared slot is not written | `test_packs_gpu.py::test_fork_two_sequences_continue_one_slot` |
| Invalid host `cu_seqlens_cpu` shape, endpoints or monotonicity is refused; elementwise agreement with device lengths remains the caller's contract | `test_packs_gpu.py::test_host_cu_seqlens_must_describe_the_pack` |
| The engine state machine: a prompt prefilled in two pieces through the pool, then decoded token by token, == one stateless prefill (outputs and the record left in the pool); engine flags it has no subject for are refused | `test_engine_state_gpu.py` |
| Fully fused, prepared and two-pass prefill give the same bits: outputs, every output record and the trainer's saves (h, v_new, w, A, norms), stateless, fresh into slots, continuing, trainer, on a pack of mixed lengths with hv / hk = 3 | `test_packs_gpu.py::test_prefill_modes_agree` |
| Three modes agree on all trainer saves across many sequence/head CTAs, ragged tails and slowly decaying states; independent decode checks five complete chunks | `test_packs_gpu.py::test_fused_many_sequences_with_slowly_decaying_state` |
| The host crossover keeps single-chunk, unknown, skewed and few-long packs on two-pass and selects prepared for measured medium packs | `test_contract_cpu.py::test_prefill_crossover`, `::test_prefill_dispatch_needs_host_lengths_and_rejects_skew` |
| Strict vendor acceptance rejects missing, invalid, incorrect or slower timings and bitwise differences between CPR modes; the benchmark covers every required shape | `test_bench_cpu.py` |
| NULL lanes (slot −1) read and write nothing (dead slot 0 and untouched records keep their bytes), NaN inputs on NULL lanes do not leak, real lanes equal their alone-runs | `test_splits_and_slots_gpu.py::test_null_slots_are_inert_in_prefill`, `::test_null_slots_are_inert_in_decode` |
| A slot that held a NaN-input sequence, or a never-initialized 0xFF pool, restarted by `reset()` or by a NULL input slot (prefill, prefill of exactly 64, decode) carries nothing into the new sequence | `test_splits_and_slots_gpu.py::test_slot_reuse_after_poison` |
| Decode reads only the open chunk's meaningful rows: with every other record region NaN-poisoned before each step, decode == prefill, every split | `test_poisoned_records_gpu.py::test_decode_reads_only_meaningful_rows` |
| A sequence's prefill bits and state do not depend on its batchmates or its position in the pack | `test_composition_gpu.py::test_prefill_row_is_independent_of_batchmates_and_position` |
| A sequence's decode bits do not depend on N, its neighbours or lane order (default heuristic and every split) | `test_composition_gpu.py::test_decode_batch_composition_and_lane_order` |
| Non-power-of-two head counts (hk, hv) = (3, 6), (1, 5), (5, 5), (2, 12) | `test_composition_gpu.py::test_non_power_of_two_heads` |
| q/k/v as strided views of one fused buffer, and a strided `out`, == contiguous inputs | `test_composition_gpu.py::test_strided_views_of_a_fused_buffer` |
| bf16 `A_log`/`dt_bias` are read natively: == their exact fp32 widening | `test_composition_gpu.py::test_bf16_parameters_are_read_natively` |
| Degenerate shapes: T = 0, N = 0, a one-token sequence | `test_composition_gpu.py::test_degenerate_shapes` |
| CUDA-graph replay (NULL lanes with NaN inputs, a chunk boundary inside the graph) == eager, output and pool bytes | `test_composition_gpu.py::test_decode_cuda_graph_replay_is_bitwise_eager` |
| Pass 2 finishes under the worst schedule: on-demand sweep roles, 8 CTAs per SM, a co-running prefill kernel, graph replay, in-place and cross-call slot reuse; a watchdog turns a hang into a failure, results bitwise equal to eager | `test_forward_progress_gpu.py::test_pass2_finishes_on_demand_oversubscribed_with_a_corunner` |
| Every differentiable input gets a gradient; gradients vs float64 autograd of the oracle (rel-L2 ≤ 1e-2 token-wise, ≤ 5e-2 for `dA_log`/`ddt_bias`; rel-max ≤ 5e-2) | `test_backward_gpu.py::test_backward_matches_float64_reference` |
| Gradients agree with FLA's own chunked forward+backward (max abs diff ≤ 5e-2 · max abs FLA), with and without saved states | `test_backward_gpu.py::test_backward_agrees_with_fla_chunk` |
| The trainer forward's saves (qn, kn, rstd, v, A, w, h, v_new) are FLA's forward intermediates within bf16 rounding (rel-L2 ≤ 1e-2), in FLA's layouts and chunk order | `test_backward_gpu.py::test_trainer_saves_are_flas_intermediates` |
| Forward bits do not depend on grad mode | `test_backward_gpu.py::test_forward_bits_do_not_depend_on_grad_mode` |
| HW fact: mma.sync m16n8k16 bf16 is placement invariant (row/column permutation, isolation among zeros) | `test_mma_facts_gpu.py::test_mma_placement_invariance` |
| HW fact: +0-coefficient k-terms contribute nothing for any finite other operand (mma.sync; ffma for partial sums ≠ −0) | `test_mma_facts_gpu.py::test_masked_operand_invariance` |
| HW fact: skipping a k16 step whose B column is all +0 leaves the accumulator bit-identical (A normal/1e30/1e-38/denormal/−0; seeds random/+0/−0) | `test_mma_facts_gpu.py::test_zero_column_k16_step_can_be_skipped` |
| HW fact: the production WGMMA forms == the mma.sync chains -- `wgmma_n64_ss` both K-major (the output units, 128- and 64-wide k), `wgmma_n128_ss<1>` with B read MN-major (pass 1's u and w) | `test_mma_facts_gpu.py::test_wgmma_ss_kmajor_equals_mma_chain`, `::test_wgmma_ss_mnmajor_equals_mma_chain` |
| The prefill sweep's transposed products: wgmma m64n16k16 / m64n32k16 / m64n64k16 (sweep and fused/prepared widths) with the operand roles swapped (A = W, B = S^; A = the k^ tile read MN-major, B = d~, seeded) is, element by element, the transpose of the recipe's mma.sync chain | `test_mma_facts_gpu.py::test_swapped_wgmma_delta_chain_is_the_transpose`, `::test_swapped_wgmma_state_chain_is_the_transpose` |
| HW fact: from the zero state the delta chain is +0 in every element (all-negative w included), so `d = u` for zero-start chunks | `test_mma_facts_gpu.py::test_delta_chain_from_the_zero_state_is_plus_zero` |
| HW fact: the fused mode's output chain -- wgmma m64n{16,32,64}k16, A = M [j][i], B = the deltas [v][i], both K-major, seeded -- is the transpose of the recipe's seeded mma.sync CHAIN64(d, M) | `test_mma_facts_gpu.py::test_swapped_wgmma_output_chain_is_the_transpose` |
| CPU inputs are refused before the extension builds; the extension compiles exactly the csrc translation units; the stored tile-image index maps are permutations; the decode split heuristic's thresholds; the FLA loader names the internals a checkout lacks; wrong pools, empty packs with tokens, bad `cu_seqlens` and sweep widths are refused | `test_contract_cpu.py` |

What the battery does **not** license: any arch other than sm_90a, head dimensions other than 128,
bitwise agreement with FLA / FlashInfer / vLLM / the retired `gdn_sm90` (never claimed), determinism of the backward
(FLA's, explicitly not required), and slot aliasing within one call (a slot written by one sequence and
read by another in the same launch is outside the contract).
