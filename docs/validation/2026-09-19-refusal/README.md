# Refusal replay and router-replica investigation — 2026-09-19

Start with the [current bug report](BUG-REPORT-router-replica-divergence.md). Historical production `avoueh70` passed 12 logprob gates, then refused at sync version 13 because one trainer router tensor disagreed across replicas; eleven completed steps reached W&B. **The cause of that router divergence remains unproven, and 50 successful production steps remain outstanding.**

The latest production attempt, `xzs2m2p4`, passed its first rollout/trainer gate, then stopped before its first optimizer update with unequal gradients for all 81 complete replicated normalization weights. This exposed a separate confirmed defect: unordered atomic accumulation in SM90 normalization weight-gradient reductions. Commit `dc9f753` replaces it with disjoint block partials and a fixed-order reduction. The old kernel reproduces the discrepancy; the correction passes direct replica/repeat controls and 69 GPU plus 8 CPU tests. See the [norm defect and correction](step13-investigation/norm-backward-replica-fix.md) and [actual saved-gradient analysis](step13-investigation/norm-gradient-failure-analysis.md). This does not establish the historical router cause. Full-model validation at 20,480 and 21,504 packed tokens passed on all eight ranks through a real CPU Adam update, with all complete replicated gradients covered. The process exited 0 and released all GPUs.

Native router dW testing now covers the previously omitted K=10241–21504 range in both historical and fixed workspace contexts: 360,448 outputs across eight ranks, with zero direct cross-rank/repeat differences or nonfinite values. The earlier exhaustive K=1–10240 tests were also clean. Workspace settings were verified on every rank, and the [packed-shape report](step13-investigation/packed-router-shape-coverage-audit.md) records the coverage and limits. Earlier full-model short and near-10240-token tests passed through real optimizer updates; the expanded full-model validation also passed, as detailed below.

These reports were migrated at the user's request to live branch `fix/refusal-replay-router`, preserving the original work in `c117efe`; cleanup A–F was not imported. The initial live port passed 163 CPU tests. Earlier relaunch [sckdzlus](https://wandb.ai/zander-jiang/qwen3.5-35b-dapo/runs/sckdzlus) failed in loaded-binary provenance before its first gate; the recorder and serial Triton helper prewarm are corrected. The checkpoint-binding and cuBLAS startup-order corrections are confirmed fixes, without a demonstrated causal link to the historical router divergence.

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
| [Normalization gradient correction](step13-investigation/norm-backward-replica-fix.md) | Confirmed atomic-reduction defect, fixed-order weight-gradient reduction in `dc9f753`, direct controls and 77 passing tests. |
| [Saved norm-gradient evidence](step13-investigation/norm-gradient-failure-analysis.md) | 648 actual dumps; small but real FP32 differences across all 81 complete replicated norms. |
| [Packed router shape coverage](step13-investigation/packed-router-shape-coverage-audit.md) | Production token-packing bound and completed historical/fixed sweeps through K21504. |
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
| [Full-model backward test](step13-investigation/full-model-backward-report.md) | Earlier short/near10240-token tests pass; expanded 20,480/21,504-token validation includes all complete gradients and passes through native Adam. |
| [Original every-token-count router dW test](step13-investigation/router-dw-all-k-report.md) | K1–10240: 163,840 native outputs clean plus a detected one-bit control; expanded coverage is recorded in the packed-shape report. |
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

Source-only harnesses and the production launcher are retained under [isoexec/debug/tools/refusal_investigation](../../../isoexec/debug/tools/refusal_investigation/):

- [Full-model backward probe](../../../isoexec/debug/tools/refusal_investigation/full_model_backward_probe.py) and [launcher](../../../isoexec/debug/tools/refusal_investigation/run-full-model-backward.sh).
- [Actual MoE backward probe](../../../isoexec/debug/tools/refusal_investigation/moe_backward_probe.py) and [launcher](../../../isoexec/debug/tools/refusal_investigation/run-moe-backward-probe.sh).
- [Native optimizer probe](../../../isoexec/debug/tools/refusal_investigation/optimizer_pipeline_probe.py) and [launcher](../../../isoexec/debug/tools/refusal_investigation/run_optimizer_probe.sh).
- [Trainer update diagnostic probe](../../../isoexec/debug/tools/refusal_investigation/trainer_update_probe.py).
- [CPU fused Adam probe](../../../isoexec/debug/tools/refusal_investigation/cpu_adam_probe.py).
- [Native router dW probe](../../../isoexec/debug/tools/refusal_investigation/router_dw_probe.py).
- [Source-fragment dump GPU control](../../../isoexec/debug/tools/refusal_investigation/source_dump_gpu.py).
- [Reference 4jb7eaem configuration](../../../isoexec/debug/tools/refusal_investigation/baseline-4jb7eaem.json).
- [Production launcher](../../../isoexec/debug/tools/refusal_investigation/run-production.sh), which defaults to repository source, private external build directories and a short external temporary path. It supports `--prepare-only`; copying this launcher is not a production launch or validation result.

## External artifact locations

The workspace must remain below 10 GB; it measured 6.2 GB before this documentation migration. Logs, scheduler traces, binary manifests, generated JSON, model weights, checkpoints, environments, extension builds and GPU dumps remain outside the repository under `/mnt/local_store` (which resolves to `/mnt/local_storage` on this node):

- `/mnt/local_store/refusal-work-20260919/`: original reports, test harnesses, small result summaries, sync records, replay cases and preserved source snapshots.
- `/mnt/local_store/refusal-work-20260919/step13-investigation/`: native optimizer, MoE and full-model backward probe artifacts.
- `/mnt/local_store/refusal-bundle-20260919/`: independent reshard tests, SkyRL smoke, source patches and the original CPU-offload audit.
- `/mnt/local_store/isoexec-refusals/isoexec-refusal-dapo35-20260919T102838Z/`: failed-run receipts, hashes, request outputs and traces.
- `/mnt/local_store/isoexec-sm90-prod/isoexec-refusal-dapo35-20260919T102838Z/`: production configuration and logs.
- `/mnt/local_storage/logs/divergence-analysis-20260919/`: earlier operation/collective investigations and original step-25 metadata report.

Most reports were copied from the first location, preserving source citations and their historical scope. The CPU-offload report came from the third location, and the step-25 metadata report from the last. The new replay summary consolidates completed results from `validation-status.json` and the referenced test artifacts. The migrated bug report updates the live-branch and pending-test status; the lifecycle report points to its later reachability follow-up. Relative links to external artifacts were made absolute, while links to migrated reports are repository-relative. Bare artifact filenames in copied reports refer to their original external directory. Absolute source line citations deliberately target the inspected snapshot or installed dependency, not a potentially changed live file.
