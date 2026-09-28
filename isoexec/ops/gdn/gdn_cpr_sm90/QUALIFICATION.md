# SM90 op-table qualification — 2026-09-28

The SM90 `gdn` seam selects `gdn_cpr_sm90`, recorded as `cuda_cpr_v1` for
`gdn.core`, `gdn.l2norm`, and `gdn.gating`. Shared lifecycle, metadata and
reference helpers live in `isoexec.ops.gdn.shared`. Both engines use the selected core's state factory; an old recurrence
pool is not interchangeable with CPR's record pool. The implementation remains
restricted to SM90, bf16 activations and 128-dimensional key/value heads.

The results below describe the September 28 registration snapshot. The later
extraction into `gdn/shared` and removal of the old token-recurrence provider do
not change that historical evidence or its hashes; these counts do not qualify
the refactored checkout.

## Registration and current ownership

- The neutral facade resolves shared lifecycle objects from `gdn/shared` and
  installed convolution adapters from `conv_sm90`, preserving their live mutable
  state. The old `gdn_sm90` token-recurrence provider, including its `Plan` and
  `choose_plan` API, has been removed; it is not an arithmetic fallback.
- Trainer and engine bindings record the same implementation and fused-operation
  ownership. CPR has its own engagement counters for actual launch submissions;
  these count graph capture, not subsequent device graph replays.
- Engine convolution calls resolve installed adapters at call time. Importing
  the state implementation before kernel installation no longer retains stale
  upstream convolution functions. The state factory rejects chunk sizes other
  than 64 before allocating state.
- Trainer packing retains host sequence boundaries once per batch. Those
  boundaries reach the forward and backward through `SequenceContext`, enabling
  prepared dispatch and exact stateless scratch sizing without a per-layer
  device-to-host synchronization.
- The former combined sweep/output kernel was removed. Separate same-stream
  launches give their shared-memory buffers distinct lifetimes; output CTAs
  consume completed sweep operands. No cross-CTA progress waits remain. This
  avoids the historical racecheck warning pattern without suppressing it or
  claiming that it was a false positive.

## Recorded evidence

- **432 kernel-package tests pass**, including bitwise prefill/decode/forward
  identity, all execution modes, saved intermediates, float64 numerical checks,
  backward comparisons, slot reuse, poisoned unused state and graph replay.
- **16 runtime-composition tests pass** through the actual vLLM and SGLang core
  stage adapters. Random weights exercise width-4 convolution with SiLU, packed
  projections, the real GDN core, gated normalization, PIK output projection,
  vocabulary projection and bound sampled logprobs. Whole-pack trainer outputs
  and scores match chunked engine prefill plus graph decode bit for bit. Tests
  include changing slot order, null padding and release/reuse after capture.
- Eight mixed-pack cases (stateless, fresh state, continuing state and trainer
  saves, comparing two-pass with each sequence-owned mode) pass **racecheck,
  memcheck and synccheck with zero reports**. A separate 64-sequence zero-start
  racecheck also reports zero hazards. See the [sanitizer audit](diagnostics/README.md).
- The benchmark records **360 passing bitwise output comparisons** across both
  model geometries. See [current performance](PERFORMANCE.md) and
  [benchmark evidence](benchmarks/20260928/README.md).

- **1,099 CPU integration tests pass**, with 6 skipped. These cover facade
  exports, production bindings and ownership, fleet execution identities, shared
  state objects, engagement, schema, component placement and architecture lint.
- **485 engine-adapter tests pass**, with 25 skipped, across the vLLM, SGLang and
  Megatron test directories with CUDA hidden.
- The GPU resolver comparison reports **36 PASS, 0 FAIL, 0 NOT CHECKED**. The
  selected `gdn.core` is bit-identical to its incumbent-adapter callable, and
  trainer/engine execution views agree. This checks binding consistency, not
  numerical identity with the previous `gdn_sm90` arithmetic.

Compact final results and reproduction commands are retained in
[qualification/20260928](qualification/20260928/README.md).

## Scope and tradeoffs

This evidence qualified the recorded operator and its component/runtime adapters
on one H100.
It is **not** a full Qwen checkpoint run, a real scheduler deployment, or a
multi-GPU end-to-end zero-KL certification. Mixer and vocabulary-head decode run
inside CUDA graphs; the nonunit-temperature sampled scoring stage runs after
replay. Gradient checks use tolerances; backward determinism is not claimed.

The clean split costs 0.7–10.0% on the measured regular shapes relative to the
September 27 CPR snapshot. The prepared path retains its medium-batch gains.
The original all-row vendor-speed requirement remains unmet; saved-training
comparisons against FlashInfer also include work its output-only arm does not do.

## Reproduction

Use the pinned environment with the FLA checkout configured. These commands test
the current checkout. To reproduce the recorded counts, use revision
`339231671de6279b59496129f50e0eacb6ce72d0` and the
[recorded source snapshot](qualification/20260928/README.md). Run from the repository root:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m pytest -q isoexec/ops/gdn/gdn_cpr_sm90/tests
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python -m pytest -q isoexec/runtimes/tests/test_gdn_cpr_runtime_gpu.py
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python -m pytest -q isoexec/ops/tests/test_gdn_cpr_dispatch_cpu.py
```

The runtime test installs and restores the convolution adapters around its cases.
Build and cache directories belong under `/mnt/local_store`. Exact commands and
logs for this qualification live under
`/mnt/local_store/isoexec-gdn-cpr-sm90/qualification-20260928`,
`runtime-qualification`, and `sweep-clean-20260928`.
