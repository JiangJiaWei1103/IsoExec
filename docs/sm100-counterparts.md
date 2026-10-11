# SM100 counterparts of existing operations

This change adds SM100 providers for operation IDs already served on SM90: dense matrix multiplication, SiLU-multiply, RMS normalization, standalone RoPE and fused QK normalization/RoPE, absorbed MLA, GDN convolution and core, BF16 MoE, and logprobs. Existing embedding, residual and attention-gate implementations also declare SM100 support. Model-specific integrations are outside this change.

## Device selection

`isoexec.nn.place()` creates production bindings using the current CUDA device's architecture. Select the intended device before placement. SM90 and SM100 resolve to their own registered providers; unsupported configurations raise instead of silently selecting reference arithmetic. An `OpTable` captures its architecture and refuses a change while bindings are being built.

Placement does not allocate or transfer model weights. Components may initially contain meta tensors; callers must materialize/load weights on the intended device. Bound operations keep their providers during forward calls, so changing the current device after placement does not rebind them. Explicit reference execution uses `OpTable(mode="reference")`.

## Support limits

- SM100 packed MLA uses the included absorbed segment-tree forward with an explicit positive segment span divisible by 128. Its supported geometry is restricted by the provider. Gradient-enabled calls requiring gradients are rejected.
- SM100 BF16 MoE is forward-only. It does not provide SM90's grouped-GEMM backward or full router auxiliary scores.
- Fused QK normalization/RoPE is forward-only through the SM100 production adapter. Its development backward uses atomic accumulation and does not supply the deterministic backward now present on SM90. Standalone RoPE has a separate contract.
- Other providers retain their declared shape, dtype, layout and recipe restrictions. Automatic architecture selection does not imply full-model or unrestricted training support.
- Numerical identities are architecture-specific. SM90 and SM100 outputs are not claimed bitwise equal merely because they implement the same operation ID.

## Development records and validation

Each provider's README records its numerical program, key experiments and historical measurements. References to deleted benchmark drivers, raw reports and override switches describe past experiments; those development tools are not shipped here. Fixed runtime schedules and correctness tests/oracles remain.

This PR is prepared against current `main`, preserving its SM90 behavior. Validation uses CPU tests with GPUs hidden, including both-architecture binding checks, device-selection checks and unsupported-gradient refusals. GPU correctness, performance and end-to-end validation of this rebased wiring remain pending; historical provider measurements do not validate the new integration.
