# Refusal bundle and replay validation

The refusal diagnostics passed CPU, tiny-model GPU and actual SkyRL integration checks. They subsequently caught a real trainer source-replica inconsistency before generation. These results validate capture and triage; they do not establish the numerical cause or satisfy the requested 50-step production run. See the [current bug report](BUG-REPORT-router-replica-divergence.md).

## Completed checks

| Check | Result |
|---|---|
| Authorized live port CPU suite | 163 passed in 28.63 seconds after the bundle and reviewed fixes were migrated. |
| Consolidated CPU suite | 123 passed, 2 GPU-only skipped in both the cleanup copy and isolated production snapshot. Later focused suites covered inference-tensor restoration, retention, native request identity and HTTP response envelopes. These counts are separate runs, not an additive total. |
| Persistent test-only layer perturbation | Standalone replay reproduced recorded engine scores 3/3; bisect named `layer1.mlp.sublayer`. |
| One-shot recorded-output perturbation | Replay reproduced trainer values 3/3; native attention schedule replay also passed 3/3. |
| Engine weight single-bit corruption | Boundary hashing caught the corruption; `--engine-weights` reproduced engine scores 3/3; bisect localized logits. |
| Persistent RoPE-table single-bit corruption | Separate constant hashing and dump restoration worked; replay reproduced engine scores 3/3 and bisect named `layer0.attn.sublayer`. |
| Hybrid MoE recorded schedule | 3/3 transient-compatible results using `FULL_DECODE_ONLY`; 33 actual CUDA graph replays; recorded request order, computed-token counts and GDN slot/row mappings matched. |
| Independent reshard proof | Eight ranks, 257,512 destination tensors and all 176 multisource KV targets. A rank-3 output-fragment bit flip was detected and dumped; all ranks refused together. |
| Actual managed-Ray SkyRL tiny PPO | Both cleanup-copy and isolated-production-snapshot runs passed: exact-zero rollout/trainer gap, 66 changed exported HF tensors, source provenance and trainer/engine boundary hashes clean. Four authoritative native request IDs matched the trace. This smoke used CPU optimizer offload false; the separate [native optimizer probe](step13-investigation/optimizer-probe-report.md) covers the offload update path with controlled gradients. |
| Source-replica failure dump remedy | 16 CPU tests plus a two-GPU FP32 router-shaped negative control. Both participating replicas saved byte-exact tensors and preserved the coordinated refusal; CPU tests include partial-write failure. |

No extension-receipt override was used for the replay cases. The compatible hybrid fixture was `/mnt/local_storage/isoexec-moe-sm90/tiny-moe`; the older tiny-qwen35-hybrid fixture had unsupported GDN widths and was not used to claim a pass.

The production CPU and SM90 execution digests remained unchanged by the diagnostics and checkpoint-binding fix, with engine and trainer equal:

- CPU: `e030a75307a7c70ad4f8e511ad1c310a47213b8e9eb3e11f4b500f3bd8a18215`
- SM90: `ff0e1f845a5520a56aba796f12f6307500135f3465eada39319c0b852efc6e66`

These are the pre-cleanup production digests. Cleanup A–F has not been applied to this live branch by this migration.

## Capture cost and interpretation

The first full production step recorded 39,383 scheduler frames. Trace capture consumed 6.29–6.57 host seconds per engine rank, approximately 0.16 ms per frame. The two engine hash boundaries together took 2.60–2.76 seconds per rank. These measurements are component timings, not a controlled measurement of total training slowdown. Hashing, rendezvous and snapshot hooks can change race probability.

A clean replay with clean boundary hashes is compatible with a transient cause; it does not identify race versus hardware or prove the original engine was faulty. If the recorded trainer values cannot be reproduced, the tool reports `trainer-not-reproduced`, including the case where both fresh trainer and engine replays agree with the recorded engine values. The trainer reference is evaluated once, while engine trials repeat. Weight hashes bracket selected boundaries, not every operation; trainer scoring is checked once per sync version, before its first microbatch. KV, recurrent state and activation contents are outside weight-hash coverage.

Exact schedule replay refuses if the recorded resource geometry or per-rank metadata cannot be reproduced. It does not silently substitute a smaller cache or different state-row mapping. A first-response divergence is an observed scoring onset with possible earlier prompt origin; prompt logprobs were not recorded.

## External evidence

All paths below remain node-local; no checkpoints, logs or generated JSON were copied into this documentation directory.

- [Validation results and exact paths](/mnt/local_store/refusal-work-20260919/validation-status.json) (some mutable run-status fields predate the later live-branch migration).
- [Initial tiny replay cases](/mnt/local_store/refusal-work-20260919/tiny-copy-v2/).
- [RoPE and hybrid graph replay cases](/mnt/local_store/refusal-work-20260919/extra-replay-gpu/).
- [Production-snapshot SkyRL smoke gate](/mnt/local_store/refusal-work-20260919/tiny-production-v2/refusal-integration-gate.json).
- [Eight-rank reshard proof gate](/mnt/local_store/refusal-bundle-20260919/provenance-gpu/gate.json).
- [Two-GPU source dump control](/mnt/local_store/refusal-work-20260919/source-dump-gpu/results/summary.json).
- [Measured production capture costs](/mnt/local_store/refusal-work-20260919/step1-production-overhead.json).
- [Failed production receipts, traces and request outputs](/mnt/local_store/isoexec-refusals/isoexec-refusal-dapo35-20260919T102838Z/).
