# GDN state inference tests

- `test_state_inference_cpu.py` checks the logical fp32 recurrence state,
  head geometry, sharding, and invalid metadata.
- `test_conv_state_inference_cpu.py` checks the separate Q/K/V convolution
  histories, carried input count, logical bf16, and invalid metadata.

These CPU contracts describe logical state, not the physical CPR record layout.
Kernel correctness is covered by `../gdn_cpr_sm90/tests/`, `../conv_sm90/tests/`,
and `../shared/tests/`.
