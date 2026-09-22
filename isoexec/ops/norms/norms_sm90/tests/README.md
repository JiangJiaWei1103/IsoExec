# norms_sm90/tests

Claim -> test. Every equality claim compares integer views (`ops/_testing.bitwise_equal`).

| Claim | Test |
|---|---|
| the kernels ARE recipe v1 (`reference.py`), bit for bit, at every production width | `test_sm90.py::test_matches_the_declared_recipe[_gated,_add]` |
| a row's bits do not depend on batch size, composition or position | `test_sm90.py::test_batch_invariance` |
| padding / NULL lanes are inert (NaN, inf, ±0 padding) | `test_sm90.py::test_null_lanes_and_padding_are_inert` |
| an all-zero row is defined (`rsqrt(eps)`) and invariant | `test_sm90.py::test_zero_row_is_defined_and_invariant` |
| decode == prefill == trainer forward (grad mode == no_grad) | `test_sm90.py::test_decode_prefill_trainer_parity` |
| per-rank GDN head counts (TP 4/8) do not move a token's bits | `test_sm90.py::test_gated_tp_head_shapes` |
| `[T, H]` == `[B, S, H]` | `test_sm90.py::test_shape_of_the_input_view_does_not_matter` |
| GLM's kv_a split view == its contiguous copy | `test_sm90.py::test_split_view_rows_match_contiguous` |
| a misaligned base pointer is handled (host copy) | `test_sm90.py::test_misaligned_storage_matches` |
| the GDN gate's free token/head strides | `test_sm90.py::test_strided_gate_view_matches` |
| an fp32 weight holding bf16 values gives the bf16 weight's bits | `test_sm90.py::test_fp32_weight_matches_bf16_value` |
| T=0 and unsupported widths | `test_sm90.py::test_empty_batch`, `::test_unsupported_width_refuses` |
| CUDA-graph capture/replay == eager, forward and backward | `test_sm90.py::test_graph_replay_is_bitwise`, `::test_graph_replay_gated_and_backward` |
| backward: dx, dw vs float64 autograd | `test_sm90.py::test_backward_rms_matches_float64` |
| backward: dx, dresidual, dw of the fused add form (both branches share the gradient) | `test_sm90.py::test_backward_add_rms_returns_x_residual_and_weight_grads` |
| backward: dx, dz, dw of the gated norm vs float64 autograd | `test_sm90.py::test_backward_gated_matches_float64` |
| repeated weight gradients are bitwise identical | `test_sm90.py::test_weight_gradient_is_bitwise_repeatable`, `replica_backward_probe.py` |
| gated backward without affine weights needs no dW buffer | `test_sm90.py::test_backward_gated_without_weight` |
| the backward's band count is an execution choice | `test_sm90.py::test_backward_plan_does_not_change_correctness` |
| no autograd graph under `no_grad` | `test_sm90.py::test_no_grad_forward_does_not_build_a_graph` |
| declarations, recipe widths, flag registration/forwarding, `bind()` per model | `test_contract_cpu.py` |
| the bound callables have the OpTable signature; both hosts call `bind()` | `test_integration_gpu.py` |

Hazards exercised (with their witnesses): `signed_zero`, `subnormal` (`test_matches_the_declared_recipe`),
`null_lane` (`test_null_lanes_and_padding_are_inert`), `phase_parity`, `tp_head_slicing`,
`non_contiguous_views`, `misaligned_storage`, `graph_replay`.

Run (one GPU):

```bash
source /mnt/local_storage/isoexec-build-clean/env.sh
CUDA_VISIBLE_DEVICES=3 $PY -m pytest -q isoexec/ops/norms/norms_sm90/tests
```
# norms/tests

Claim -> test:
- `norms.rms:fused` `bitwise_equal_to: eager_zero_centered` -> `fused_outnorm_gpu.py` (1 GPU; torch.equal incl. subnormal/signed-zero probes)
- `norms.gated_out:fused` `bitwise_equal_to: eager` -> `fused_outnorm_gpu.py`
- native RMSNorm memoization envelope -> `test_native_rmsnorm_memo_cpu.py` (CPU, pytest)
