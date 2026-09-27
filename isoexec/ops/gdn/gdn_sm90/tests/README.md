# SM90 GDN core, arithmetic version 1 — claim map

```bash
PYTHONPATH=. $VENV/bin/python -m pytest -q isoexec/ops/gdn/gdn_sm90/tests     # GPU tests skip off SM90
```

Every equality claim is compared with `ops._testing.bitwise_equal` (integer views; `torch.equal` reports
`+0.0 == -0.0` and would lie). Numerical claims against the float64 oracle (`reference.gdn_reference`)
use tolerances, never bits — the oracle is the mathematical function, not the rounding schedule.

| Claim | Test |
|---|---|
| Decode, prefill and trainer forward are one identity (outputs and the fp32 state round-trip) | `test_decode_prefill_trainer_are_one_identity` |
| The identity is the gated delta rule (float64 oracle, output and state) | same test, plus `test_non_power_of_two_heads` |
| Decode execution plans (4/8/16/32 rows per lane, 1024…128 threads) agree bitwise | `test_decode_execution_plans_agree` |
| Prefill execution plans (rows per lane × window, 8 shipped plans) agree bitwise | `test_prefill_execution_plans_agree` |
| Chunked prefill: split anywhere == unsplit, output and carried state | `test_chunked_prefill_matches_unsplit` (splits 1, 64, 63+1, 17+46+3, 32+32+2) |
| A row never depends on its batchmates or its position in the pack | `test_row_is_independent_of_batchmates_and_position` |
| Decode batch composition: a sequence alone == the same sequence in a batch | `test_decode_batch_composition_and_null_lanes` |
| NULL lanes (slot −1) are inert: no state write, no effect on real lanes | same test (hazard `null_lane`) |
| A NaN/padded neighbour lane cannot change a real lane | same test (hazard `nonfinite_neighbor`) |
| Empty sequences inside a pack and NULL prefill lanes are inert | `test_prefill_ignores_empty_and_null_sequences` (hazard `empty_sequence`) |
| Non-power-of-two head counts (hv = 6, 12, 5, 3; hk = 1…5) | `test_non_power_of_two_heads` |
| CUDA-graph replay is bitwise equal to eager, NULL lanes included | `test_decode_cuda_graph_replay_is_bitwise_eager` |
| Degenerate shapes: T = 0, one token, strided (fused-split) q/k/v views | `test_degenerate_shapes` |
| FTZ is off: subnormal and −0 state rows reproduce across sites | `test_subnormal_and_signed_zero_state_survives` (hazards `fp32_subnormal`, `negative_zero`) |
| Every differentiable input gets a gradient, and the gradients are correct | `test_backward_matches_float64_reference` (vs float64: relative L2 ≤ 1e-2 for the token-wise gradients, ≤ 5e-2 for the per-head scalars `dA_log`/`ddt_bias`, relative max ≤ 5e-2 — the chunked backward's reduction order is atomic and varies run to run, and those two scalars sum over every token with heavy cancellation) |
| Gradients agree with upstream FLA's chunked backward | `test_backward_agrees_with_fla_chunk` (≤ 5e-2 relative) |
| Forward bits do not depend on grad mode | `test_forward_bits_do_not_depend_on_grad_mode` |
| Declarations load; CPU inputs are refused before the extension builds | `test_contract_cpu.py` |
| Owned backward loader result is cached; loader failures propagate without alternate imports | `test_backward_loader_cpu.py` |

What the battery does **not** license: any arch other than sm_90a, any compiler profile other than the
one in `_extension.PROFILE`, head dimensions other than 128, bitwise agreement with FLA / vLLM /
FlashInfer / `ops/gdn` (never claimed), and determinism of the backward (explicitly not required).
# gdn/tests

Claim -> test:
- `gdn.conv:causal_conv1d_update` `equivalence_proof` (split-exactness, fn/update composition) -> `gdn_native_kernel_parity_test_gpu.py` (1 GPU; also gates `causal_conv1d_fn`, `gdn.core:native_fused_sigmoid`, `gdn.l2norm:l2norm_fwd`)
- `conv.short` fused VJP == the eager reference VJP, bit for bit -> `gdn_conv_vjp_biteq_gpu.py` (1 GPU; production geometries, sequence packs incl. length-0/length-1, hazard populations at the toy shape AND at every production width, the sigmoid's fp32-subnormal window swept directly and through the whole VJP, batch invariance)
- CPR slot lookup matches the integer ATen mapping, including strided block-table columns and maps -> `test_cpr_rows_cpu.py` (CPU envelopes plus CUDA comparisons and graph replay with a strided column).
- `gdn.core` portable state inference -> `test_state_inference_cpu.py` (CPU;
  fp32 `ssm` geometry, per-request granularity, sharding, and head grouping).
  Convolution state inference is tested in `ops/conv/tests/`. Neither inference
  test executes kernels or establishes runtime state round-trip equality.

CPU envelopes (pytest): state pools `test_state_pool_cpu.py`/`test_assign_many_cpu.py`;
CPR core `test_cpr_*_cpu.py`, `test_meta_abstract_contracts_cpu.py`; native conv backward
`test_native_conv_backward_cpu.py`; bv64 core `test_native_core_bv64_cpu.py`; fused split/prep gates
`test_fused_split_cpu.py`, `test_matched_prep_gate_cpu.py`; meta caches `test_packed_meta_cache_cpu.py`,
`test_seq_meta_cache_cpu.py`; scoring fastpaths `test_megatron_scoring_fastpaths_cpu.py`.

`_op_census.py` is a vendored test helper. Multi-GPU / engine-level GDN batteries stay private.
