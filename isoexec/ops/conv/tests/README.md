# conv/tests

- `conv.short` portable state inference -> `test_state_inference_cpu.py`.
  CPU checks cover separate Q/K/V histories, `conv_kernel - 1` carried inputs,
  logical bf16, per-request granularity, sharding, and invalid metadata.
- Kernel parity remains covered by the existing `ops/gdn/gdn_sm90/tests/` GPU gates.
  State inference tests do not execute kernels or establish round-trip equality.
