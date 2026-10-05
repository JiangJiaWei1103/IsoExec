# rope_sm90 tests: claim map

Run (one SM90 GPU; CPU tests need no GPU):

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m pytest -q isoexec/ops/attention/rope_sm90/tests
```

Every equality claim compares integer bit views (`ops._testing.bitwise_equal`), never `torch.equal`.

| Claim | Test | Witness |
|---|---|---|
| Kernels evaluate recipe v1 exactly | `test_forward_gpu.py::test_rope_matches_recipe`, `::test_qk_norm_rope_matches_recipe` | bf16/fp16/fp32 x 4 pair layouts x full/partial rotary; qk: d in {64,128,256}, rot in {0, partial, d}, zero-centred and plain gamma, bf16/fp32 weights; torch fp32 transcription in `reference.py` |
| Table rows = fp32 RN of libm double cos/sin | `::test_table_rows_match_host_libm`, `::test_table_build_is_repeatable_and_prefix_stable` | device table vs host glibc `math.cos/sin` for 400+ positions incl. `max_pos-1`; capacity-independent rows |
| Version bump is real | `::test_recipe_is_not_the_old_recipe` | v1 bits differ from `rope.apply:eager` |
| Batch composition / padding (`null_lane`) | `::test_batch_composition_and_padding_invariance` | 5 tokens alone vs packed at random slots among 0..4091 mates, with NaN / inf poisoned batchmates (`assert_hazard_exercised("null_lane")`) |
| Head count / TP slicing (`tp_head_slicing`) | `::test_head_count_invariance_across_tp` | TP 1/2/4/8 head slices of the same logical heads; q-only vs q+k launch |
| decode = prefill = trainer forward (`phase_parity`) | `::test_decode_prefill_trainer_parity` | one-token calls, pack, split-anywhere chunked prefill, autograd-recording forward (which also writes `inv`) |
| CUDA graph replay with NULL lanes | `::test_cuda_graph_replay_with_null_lanes` | one capture replayed at live sizes 1/7/64 with NaN padding rows |
| Non-contiguous operands (`non_contiguous_views`, `misaligned_storage`) | `::test_noncontiguous_mla_views_and_misaligned_operands`, `::test_inplace_equals_out_of_place` | MLA `q[..., nope:]` and `kv[:, lora:]` views, odd byte offset storage (copied, same bits), transposed axes, packed-projection column views, in-place == out-of-place |
| Large positions, MRoPE (`position_table_bounds`) | `::test_large_positions_and_mrope_text_rows` | positions up to 262143; `[3,T]` text rows == `[T]`; genuine 3-axis rows follow `common/rope.py`'s interleaved column map |
| IEEE hazards (`signed_zero`, `subnormal`, `overflow`) | `::test_signed_zero_subnormal_overflow_hazards` | -0 inputs and outputs, fp32 subnormal inputs/results, 3e38/inf rows, zero rows (inv = 1/sqrt(eps)), `1+w == +0` gains; each hazard asserted exercised |
| Degenerate shapes | `::test_empty_and_declined_shapes` | T=0; declined shapes (rot % 4 == 2, qk d=100) run the recipe transcription |
| Backward: rope grads | `test_backward_gpu.py::test_rope_grads_match_float64` | float64 autograd, 4 layouts, MRoPE on/off, bf16 / fp16 / fp32 |
| Backward: qk grads for q, k, wq, wk | `::test_qk_norm_rope_grads_match_float64` | float64 autograd, zc/plain, bf16/fp32 weights, rot 0/partial/full |
| Fused backward v2 repeatability | `test_dweight_determinism_gpu.py` | fixed operands/upstream, exact repeated output/gradient bits, strided views, empty/singleton/tail groups, dtype preservation, CUDA graph replay |
| Backward connectivity | `::test_partial_requires_grad_and_unused_outputs`, `::test_grad_connectivity_through_views` | partial `requires_grad`, unused outputs, grads land only on the rotated view lanes |
| fwd+bwd CUDA-graph capturable | `::test_fwd_bwd_capturable_in_cuda_graph` | captured autograd step replays with new inputs |
| Loose agreement with TE fused rope | `::test_loose_agreement_with_transformer_engine_rope` | outputs and grads within 1e-2 relative, neox and interleaved |
| Registry / flags / host tables | `test_contract_cpu.py` | impls on `rope.apply` / `norms.qk` (the fused kernel declared on both), flags classified, trainer and engine execution views equal with the flag on |
| Model modules call the kernels | `test_integration_gpu.py` | `Attention` fused path == `qk_norm_rope` on its projections and is pack invariant; `LatentAttention` hands raw interleaved views; flag off keeps `eager` bindings |

Backward v2 fixes repeated local dWeight reduction; it makes no cross-batch-partition or TP-degree
invariance claim. The separate float64 accuracy and connectivity gates remain in force.
# rope/tests

Claim -> test:
- `rope.rope:fused` `bitwise_equal_to: eager` -> `rope_fused_gpu.py` (1 GPU; torch.equal at every
  installed shape, plus the declared `signed_zero` / `subnormals` / `non_contiguous` hazards and a
  CUDA-graph decode replay). `_ftz_check.py` is a vendored helper that fails a vacuous FTZ check.
