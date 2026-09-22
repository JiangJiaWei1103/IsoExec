# conv_sm90 v1 gates

Run on an SM90 GPU (skips otherwise):

```bash
source /mnt/local_storage/isoexec-build-clean/env.sh
CUDA_VISIBLE_DEVICES=<gpu> PYTHONPATH=. $PY isoexec/ops/conv/conv_sm90/tests/test_conv_sm90_gpu.py
PYTHONPATH=. $PY isoexec/ops/conv/conv_sm90/tests/test_contract_cpu.py
```

Every equality claim compares integer bit patterns (`ops._testing.bitwise_equal`); every hazard is
witnessed with `assert_hazard_exercised`.

| Claim | Test |
|---|---|
| Recipe accuracy; linear chain has no FMA (bitwise vs the ATen mul/add chain) | `test_accuracy_vs_float64_and_eager_recipe` |
| Batch/pack/position invariance, empty sequences, all execution plans agree | `test_batch_and_plan_invariance` |
| Split anywhere + state round-trip: chunked prefill (any split, chunks shorter than the window) + decode == trainer forward; three state layouts; padding (-1) and null-block lines never read or written | `test_split_points_state_roundtrip_and_decode` |
| Many sequences resumed in shuffled packs, including zero-length chunks | `test_many_sequences_resume_in_shuffled_packs` |
| Decode batch invariance (N=1 vs 2..512, padding lane present) | `test_decode_batch_invariance` |
| Hazards: inf/NaN inputs, signed zeros, subnormal inputs and pre-activations (no FTZ), exp overflow in SiLU; decode reproduces every pattern | `test_hazards_nonfinite_signed_zero_subnormal` |
| CUDA graph replay == eager with fresh inputs; forward, update and fwd+bwd run with `sync_debug_mode="error"` | `test_cuda_graph_replay_and_no_host_sync` |
| Backward dx/dw/db vs float64 autograd (both VJP layouts, bias, no activation, bf16/fp32) | `test_backward_vs_float64` |
| Degenerate shapes: T=0, empty sequences, non-contiguous/misaligned inputs, D % 8 refusal | `test_degenerate_shapes_and_layouts` |
| Standalone registration, CPU refusal, flag default off | `test_contract_cpu.py` |

Not covered: a live engine/trainer gate with the flag on (integration is default-off), prefix-cache
(APC) block addressing and speculative multi-token decode (both refused by the adapters).
