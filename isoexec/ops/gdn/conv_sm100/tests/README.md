# conv_sm100/tests

Claim -> test, one row per claim, the way gdn/conv_sm90/tests/README.md does it. Every equality claim
compares integer views (`ops/_testing.bitwise_equal`), never a tolerance. Adapted directly from
conv_sm90's battery: the claims, and the oracles they check against (float64 autograd, ATen's own
fp32 mul/add chain), are architecture independent, so the same battery proves the same recipe here.

Run on an SM100 GPU (skips otherwise), always through the lease:

```bash
python tools/gpu_lease.py -- .venv-sm100/bin/python isoexec/ops/gdn/conv_sm100/tests/test_conv_sm100_gpu.py
.venv-sm100/bin/python isoexec/ops/gdn/conv_sm100/tests/test_contract_cpu.py
```

| Claim | Test |
|---|---|
| Recipe accuracy; linear chain has no FMA (bitwise vs the ATen mul/add chain) -- the transitive proof this package's numbers equal conv_sm90's (see README.md "sm100 bits vs sm90 bits") | `test_accuracy_vs_float64_and_eager_recipe` |
| Batch/pack/position invariance, empty sequences, all execution plans agree | `test_batch_and_plan_invariance` |
| Split anywhere + state round-trip: chunked prefill (any split, chunks shorter than the window) + decode == trainer forward; three state layouts; padding (-1) and null-block lines never read or written | `test_split_points_state_roundtrip_and_decode` |
| Many sequences resumed in shuffled packs, including zero-length chunks (sequence-moves-between-slots) | `test_many_sequences_resume_in_shuffled_packs` |
| Decode batch invariance (N=1 vs 2..512, padding lane present) | `test_decode_batch_invariance` |
| Hazards: inf/NaN inputs, signed zeros, subnormal inputs and pre-activations (no FTZ), exp overflow in SiLU; decode reproduces every pattern | `test_hazards_nonfinite_signed_zero_subnormal` |
| CUDA graph replay == eager with fresh inputs; forward, update and fwd+bwd run with `sync_debug_mode="error"` (T=0 packs are exercised inside the plan/state matrices above) | `test_cuda_graph_replay_and_no_host_sync` |
| Backward dx/dw/db vs float64 autograd (both VJP layouts, bias, no activation, bf16/fp32); per-row gradient independence of batch is the dx claim in `test_many_sequences_resume_in_shuffled_packs` (backward is not separately re-derived there since the forward/backward recipes are checked independently) | `test_backward_vs_float64` |
| `dx` is invariant to the backward execution plan: the interior fast path (eight-deep prefetched reverse walk) is bitwise equal to a single-tile plan that puts every token on the general path, over packs x dtypes x bias x activation x 7 plans | `test_backward_dx_is_plan_invariant_interior_and_general` |
| The fold kernel (`fold_dwdb`) is exactly the documented tree: bitwise equal to a torch transcription over tile counts around the group boundaries x D x G x weight/bias dtypes, absent outputs, and 14 execution variants | `test_fold_kernel_is_the_declared_tree` |
| End to end, `ops.conv`'s `dw`/`db` are the declared tree of the VJP kernel's partial rows, cast once | `test_autograd_dw_db_are_the_tree_of_the_partials` |
| Fixed cross-row weight-gradient tree: repeated launches of one pack fold `dw`/`db` to identical bits (documented ascending-tile, newest-to-oldest-token reduction order, README.md) | `test_backward_weight_gradient_tree_is_fixed` |
| Degenerate shapes: T=0, empty sequences, non-contiguous/misaligned inputs, D % 8 refusal | `test_degenerate_shapes_and_layouts` |
| Standalone registration, CPU refusal, flag default off, WIDTH agrees with conv_sm90; recipe v2 is declared separately (own impl id, own version, no twin class) and is not the default | `test_contract_cpu.py` |

Recipe v2 (`sm100_conv_fma_v1`, the declared forward-only `fma.rn` option -- README.md "Arithmetic
version 2") has its **own** battery, because a different rounding schedule is a different op and none
of v1's bitwise claims carry over to it. It is never compared against v1's bits.

| Claim (recipe v2) | Test in `test_recipe_v2_gpu.py` |
|---|---|
| The rounding schedule IS the declared one, bitwise: one `mul.rn` then three `fma.rn` in v1's tap order, checked against a float64 oracle that is exact for operands drawn from `[0.5, 2)` (three plans); v1's schedule unmoved in the same run | `test_v2_rounding_schedule_is_bitwise_the_declared_program` |
| The contraction is live and is an improvement: 44.8% of fp32 outputs differ from v1, and v2 is at least as accurate against float64 (it rounds three fewer times) | `test_v2_is_a_different_schedule_than_v1` |
| Accuracy vs float64 over ragged packs x dtypes x bias x activation | `test_v2_accuracy_vs_float64` |
| Batch composition, pack position and execution-plan invariance (72 combinations over the configs v2 instantiates) | `test_v2_batch_and_plan_invariance` |
| Chunked prefill + carried state + decode == the unsplit v2 forward, three state layouts, padding and null-block lines untouched (42 cases) | `test_v2_split_points_state_roundtrip_and_decode` |
| Hazards: inf/NaN/-0/subnormal patterns reproduced identically by v2's decode and v2's prefill (FTZ is off in v2 too) | `test_v2_hazards_and_decode_agreement` |
| Repeat launch and CUDA-graph replay bit-equality; no host sync in eager | `test_v2_repeat_and_cuda_graph_bit_equality` |
| An uninstantiated launch config and an unknown recipe are refused, never silently served by another schedule | `test_v2_refuses_a_config_it_does_not_carry` |

One more gate is a script rather than a test, because it needs a second compiled build:
`_bwd_bit_identity.py` loads the previous build's `.so` beside the current one (built under another
extension name by `_build_variant.py`) and compares `dx`/`dw`/`db` over 480 (pack x D x dtype x bias x
activation x plan) combinations. `dx` may not move under any execution plan and did not (480/480);
`dw`/`db` may move only with the fold tree's height and did not either, since `bwd_plan`'s constants
are unchanged. Run it after any change to `csrc/conv_bwd.cu`.

Scripts (second build / baseline needed): `_bwd_bit_identity.py` (480 comparisons: `dx` and partial rows bit-identical to the previous build; `dw`/`db` == the declared fold tree), `_fwd_bit_identity.py` (2240 forward/state comparisons bit-identical to the previous build, inf/NaN/-0/subnormal inputs), `_bwd_gate.py` (round-4 backward scope: 0 ATOM/RED in the SASS, accuracy vs float64 and `cc1d_strict`).

Not covered: a live engine/trainer gate with the flag on (integration is default-off), prefix-cache
(APC) block addressing and speculative multi-token decode (both refused by the adapters, matching
conv_sm90).
