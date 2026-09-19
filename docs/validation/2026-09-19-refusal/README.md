# Refusal replay and router-replica investigation — 2026-09-19

Start with the [current bug report](BUG-REPORT-router-replica-divergence.md). Production `avoueh70` passed 12 logprob gates, then refused at sync version 13 because one trainer router tensor disagreed across replicas. Eleven completed steps reached W&B. The numerical cause remains unresolved, and a successful 50-step production run is still outstanding. The checkpoint-binding correction is a confirmed wiring fix, not a demonstrated causal fix.

These reports were migrated at the user’s request to live branch `fix/refusal-replay-router`, after the original live work was preserved in `c117efe`. This directory contains durable reports and one small per-cycle table. Cleanup A–F was not imported. Diagnostic relaunch [sckdzlus](https://wandb.ai/zander-jiang/qwen3.5-35b-dapo/runs/sckdzlus) exited before its first logprob gate because the provenance recorder could not read a deleted mapped Triton library. The recorder and a confirmed cuBLAS startup-order bug are corrected and passed combined CPU and tiny GPU validation; 50 successful steps and the numerical cause remain unverified. Full-model short and near-10,240-token backward tests now pass through real optimizer updates. The exhaustive 1–10,240-token native router dW sweep also passes. These bounded tests do not reproduce the historical divergence. The live port passed 163 CPU tests.

## Validation and the observed failure

| Report | Scope |
|---|---|
| [Current bug report](BUG-REPORT-router-replica-divergence.md) | Confirmed failure, replica groups, optimizer ownership, completed tests and remaining evidence. |
| [Replay validation](REPLAY-VALIDATION.md) | CPU tests, GPU injection/replay/bisect, actual SkyRL integration, measured overhead and limits. |
| [Weight-sync report](WEIGHT-SYNC-REPORT.md) | 52 cycles: two controls and 50 clean uninjected cycles; sampled wake-check limitation. |
| [All weight-sync cycles](sync52_level2-per-cycle.tsv) | Per-cycle comparison, mismatch, ULP, packed-buffer and epoch results. |
| [Source-provenance audit](step13-provenance-causal-audit.md) | Exact saved fingerprints, affected router range and evidence-loss limitation. |
| [Fingerprint difference audit](step13-investigation/fingerprint-sparsity-audit.md) | Rigorous lower bounds; saved fingerprints cannot establish sparse corruption. |
| [Native backward error correction](step13-investigation/native-backward-error-fix.md) | Preserve native failures instead of silently changing a rank’s numerical provider. |
| [Workspace startup correction](step13-investigation/workspace-startup-fix.md) | Measured stale settings, changed native gradients and validated early initialization. |
| [Loaded-binary recorder correction](step13-investigation/loaded-binary-provenance-report.md) | Deleted/replaced ELF identity, strict replay provenance and serial Triton helper prewarming. |
| [Native dW execution context](step13-investigation/native-dw-context-audit.md) | Workspace startup order, backend recovery paths and historical evidence. |
| [Post-update lifetime audit](step13-investigation/post-update-lifetime-audit.md) | Native optimizer completion, offload ownership and next-sync interval. |
| [Replica coverage](step13-investigation/replica-coverage.md) | Distinguishes one detected inconsistency from correctness of unique-owner or DP-gathered updates. |
| [Router trainer/update audit](step13-router-trainer-audit.md) | Rank-6 update ownership, DP propagation and native optimizer ordering. |
| [Router numerical audit](step13-router-numerics-audit.md) | Full FP32 replica semantics, backward provider and 4,800-call native dW probe. |
| [Native optimizer test](step13-investigation/optimizer-probe-report.md) | 128 controlled updates and a detected gradient bit-flip control; [method](step13-investigation/optimizer-probe-README.md). |
| [CPU fused Adam audit](step13-investigation/cpu-adam-report.md) | Exact scalar-tail exclusion and 240 cases × 8 updates across thread counts/alignment; denormal-mode limits. |
| [Trainer update diagnostics](step13-investigation/trainer-update-report.md) | Three update boundaries, native CPU-offload state, collective refusals and tensor dumps; CPU/native GPU controls pass. |
| [Full-model backward test](step13-investigation/full-model-backward-report.md) | Recorded production tokens, all 40 layers and real native optimizer updates; short and long tests pass. |
| [Every-token-count router dW test](step13-investigation/router-dw-all-k-report.md) | 163,840 native outputs clean, plus a detected and saved one-bit control. |
| [Actual MoE backward test](step13-investigation/moe-backward-report.md) | Production-shape distributed backward and checkpointed cases, controls and limitations. |

## Source and lifecycle audits

These reports are evidence scoped to the inspected sources and configurations. Passing arithmetic tests and static invariants do not prove historical runtime state was correct.

| Report | Scope |
|---|---|
| [Checkpoint binding correction](../2026-09-19-checkpoint-binding.md) | Existing committed report, linked here without duplication. |
| [Full-model checkpoint/provider audit](checkpoint-full-model-route-audit.md) | No confirmed active non-MoE forward provider diversion from the stale alias. |
| [CPU-offload audit](cpu-offload-causal-audit.md) | Copy-back/extraction/scoring ordering and diagnostic coverage limits. |
| [Unified model adapter map](unified-model-adapter-map.md) | Engine/trainer operand, token, state and output-row contracts. |
| [GDN lifecycle audit](gdn-lifecycle-causal-audit.md) | Conditional cleanup/classification edges and actual-function CPU reproductions. |
| [Native scheduler reachability](gdn-native-scheduler-reachability.md) | Later native CPU fixtures and FCFS/single-tail invariant narrow the proposed combined stale-row history. This qualifies the earlier lifecycle report. |
| [Collective sleep lifecycle](collective-sleep-lifecycle-audit.md) | Symmetric-memory ownership across level-2 sleep; source-level scope. |
| [Packed storage](packed-storage-causal-audit.md) | Aliasing, pointer checks and persistent packed operand ownership. |
| [Historical extension audit](extension-history-causal-audit.md) | Rebuild timeline does not establish the old step-25 trigger. |
| [Step-25 metadata recovery](step25-metadata-recovery.md) | Surviving historical metadata and what cannot be reconstructed. |

## Reproducible investigation tools

Source-only harnesses and the production launcher are retained under [tools/validation/refusal_investigation](../../../tools/validation/refusal_investigation/):

- [Full-model backward probe](../../../tools/validation/refusal_investigation/full_model_backward_probe.py) and [launcher](../../../tools/validation/refusal_investigation/run-full-model-backward.sh).
- [Actual MoE backward probe](../../../tools/validation/refusal_investigation/moe_backward_probe.py) and [launcher](../../../tools/validation/refusal_investigation/run-moe-backward-probe.sh).
- [Native optimizer probe](../../../tools/validation/refusal_investigation/optimizer_pipeline_probe.py) and [launcher](../../../tools/validation/refusal_investigation/run_optimizer_probe.sh).
- [Trainer update diagnostic probe](../../../tools/validation/refusal_investigation/trainer_update_probe.py).
- [CPU fused Adam probe](../../../tools/validation/refusal_investigation/cpu_adam_probe.py).
- [Native router dW probe](../../../tools/validation/refusal_investigation/router_dw_probe.py).
- [Source-fragment dump GPU control](../../../tools/validation/refusal_investigation/source_dump_gpu.py).
- [Reference 4jb7eaem configuration](../../../tools/validation/refusal_investigation/baseline-4jb7eaem.json).
- [Production launcher](../../../tools/validation/refusal_investigation/run-production.sh), which defaults to repository source, private external build directories and a short external temporary path. It supports `--prepare-only`; copying this launcher is not a production launch or validation result.

## External artifact locations

The workspace must remain below 10 GB; it measured 6.2 GB before this documentation migration. Logs, scheduler traces, binary manifests, generated JSON, model weights, checkpoints, environments, extension builds and GPU dumps remain outside the repository under `/mnt/local_store` (which resolves to `/mnt/local_storage` on this node):

- `/mnt/local_store/refusal-work-20260919/`: original reports, test harnesses, small result summaries, sync records, replay cases and preserved source snapshots.
- `/mnt/local_store/refusal-work-20260919/step13-investigation/`: native optimizer, MoE and full-model backward probe artifacts.
- `/mnt/local_store/refusal-bundle-20260919/`: independent reshard tests, SkyRL smoke, source patches and the original CPU-offload audit.
- `/mnt/local_store/isoexec-refusals/isoexec-refusal-dapo35-20260919T102838Z/`: failed-run receipts, hashes, request outputs and traces.
- `/mnt/local_store/isoexec-sm90-prod/isoexec-refusal-dapo35-20260919T102838Z/`: production configuration and logs.
- `/mnt/local_storage/logs/divergence-analysis-20260919/`: earlier operation/collective investigations and original step-25 metadata report.

Most reports were copied from the first location, preserving source citations and their historical scope. The CPU-offload report came from the third location, and the step-25 metadata report from the last. The new replay summary consolidates completed results from `validation-status.json` and the referenced test artifacts. The migrated bug report updates the live-branch and pending-test status; the lifecycle report points to its later reachability follow-up. Relative links to external artifacts were made absolute, while links to migrated reports are repository-relative. Bare artifact filenames in copied reports refer to their original external directory. Absolute source line citations deliberately target the inspected snapshot or installed dependency, not a potentially changed live file.
