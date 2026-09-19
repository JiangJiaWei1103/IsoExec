# Trainer router replicas diverge after an optimizer batch

Status: confirmed replica inconsistency; numerical cause and causal fix still under investigation. The diagnostic relaunch [sckdzlus](https://wandb.ai/zander-jiang/qwen3.5-35b-dapo/runs/sckdzlus), from runtime commit `89931e9`, exited 1 at 19:02 UTC after its first rollout: mapped-binary provenance tried to open a deleted Triton library path literally. It reached neither the first logprob gate nor an optimizer update. All GPUs were released; the recorder and a confirmed cuBLAS startup-order bug are corrected and passed combined validation: 197 CPU tests, 12 final startup/error regressions, and two tiny managed-Ray PPO end-to-end runs. The next authorized 50-step production attempt is ready for launch. Fifty successful production steps remain outstanding.

## Observed failure

The diagnostic production run [avoueh70](https://wandb.ai/zander-jiang/qwen3.5-35b-dapo/runs/avoueh70), configured from reference run 4jb7eaem, refused while preparing sync version 13 on 2026-09-19 at 16:53 UTC. This sync follows training batch 12. Batch 12 passed the exact engine/trainer logprob gate and finished optimizer work; the subsequent sync refused before final batch 12 metrics were logged. W&B retains 11 completed steps. Driver exited 1 and released all 8 GPUs. W&B's `finished` state is not a successful-run verdict.

The newly added source-provenance check identified one conflicting logical fragment: `lm.layers.1.mlp.router.weight`, FP32 [256,2048], 2 MiB. Ranks 2/6 agree with each other; ranks 0/1/3/4/5/7 agree on another value. Two separately executed resident hash captures confirm the same split. Step 12 sync and scoring had equal router replicas. Thirty of 32 64KiB chunk fingerprints differ. The [fingerprint audit](step13-investigation/fingerprint-sparsity-audit.md) establishes at least 44 changed bytes across at least 30 FP32 elements, but cannot recover numerical magnitude, exact changed-element count, or sparsity. Majority agreement does not establish which value is correct.

The [replica-coverage audit](step13-investigation/replica-coverage.md) qualifies this localization: 251,904 fragments have one source owner, 4,240 have two DP copies, and only 220 have eight copies. One detected router disagreement does not establish that every other update was correct.

The mismatch exists in trainer memory before numerical reshard extraction, transport or engine generation. It cannot be directly attributed to engine KV/GDN state in this run. A router-weight difference could alter near-tied expert choices and contaminate a few sequence histories, fitting the historical logprob symptom; historical causal identity remains unproven.

## Update ownership

All 8 storage receipts put the router at offset 19,922,944 FP32 elements in an 80 MiB buffer containing 40 routers. It lies wholly in the second half of the DP2 distributed-optimizer buffer. Rank 6 owns the update for the DP pair [2,6], and parameter all-gather copies that result to rank 2. A single differing update on owner 6 explains the pair without two independent faults. Gradient inputs may originate on either member. Equal previous weights do not establish equal hidden Adam moments.

Router gradients are already complete after the TP token-shard backward gathers disjoint token contributions. Adding a further TP SUM would incorrectly scale them by 4. No missing CPU-offload completion edge was found in source review. No numerical workaround or equality-check bypass has been applied.

## Validation completed

| Test | Evidence and limit |
|---|---|
| Saved provenance audit | Exactly one conflicting fragment, correct layout/coverage, agreement with earlier independent resident reads. |
| Native FP32 router weight-gradient probe | 4,800 calls across 8 GPUs, production orientation and varied alignment/strides; zero repeat/cross-rank differences. Actual preferred cuBLASLt path. Does not exclude full backward or rare execution-context faults. |
| Actual distributed optimizer with controlled gradients | 128 updates, exact TP4/DP2/EP8/ETP1 and 40-router FP32 buffer, all router weights and 16 focal gradient/state/update boundaries equal; 32 offload/reloads. Synthetic gradients and added synchronization limit race exclusion. |
| Optimizer positive control | Rank 6 CPU-gradient bit flip caught first at `cpu_before.grad`, even though rounded moments/weights remained equal. |
| Actual production MoE backward | 28 production-shape microbatches, six checkpointed cases, and detailed recompute telemetry clean at all 10 boundaries. One-bit rank-2 dlogits control localized to dlogits → dW → dx and saved exact tensors on all eight ranks. |

A separate [CPU Adam probe](step13-investigation/cpu-adam-report.md) covered 240 cases × 8 updates, varying alignment and thread count, including 24 threads. It found zero differences within a fixed FTZ mode. This refutes the tested scalar-tail/alignment hypothesis for the full-router geometry; it does not reproduce historical gradients or optimizer states.

The authorized live port passed 163 CPU tests in 28.63 seconds.

## Diagnostic fix already completed

The early source-conflict refusal saved hashes but omitted actual tensor bytes. Commit `d1cbd8c09b5882a142d1747b91bcebed1d46bb65` on cleanup-sm90 now saves every participating local conflicting source fragment, its rank/hash/chunks, and whether the dump still matches the original capture. Partial-write failures remain recorded and preserve the collective refusal. Sixteen CPU tests and a two-GPU planted-bit-flip end-to-end test passed. This fixes evidence loss; it is not the numerical fix. The failed production snapshot remains unchanged.

## Checkpoint wiring fix

Commit `7326675` fixes a separately confirmed checkpoint wrapper bypass. The host cached Megatron's checkpoint function before the matmul recompute installer replaced it; the host now resolves the module attribute at call time. A fresh-process regression failed on the old code and passed after the fix; 52 host CPU tests passed. The [checkpoint binding report](../2026-09-19-checkpoint-binding.md) documents the regression and scope.

This fixes recompute scope selection but is **not yet established as the cause of the router discrepancy**. In the actual MoE GPU probe, original and recomputed outputs were equal and no forward MM/BMM call reached the wrong provider. Source review of the other custom forward implementations so far finds explicit owned kernels rather than the affected generic dispatch. The completed [full-model short and long tests](step13-investigation/full-model-backward-report.md) now pass from the live branch: two recorded-token microbatches per test, up to 10,240 tokens, all 1,160 captured boundaries per rank finite and TP-equal, original/recompute pairs equal, and a real native optimizer update clean. All 40 post-update router weights agree within each TP group. These tests use base weights and teacher-forced NLL, not the missing evolved production weights, Adam history, or PPO loss; extra snapshot copies also affect timing.

The [native router dW sweep](step13-investigation/router-dw-all-k-report.md) also passes every token count 1–10,240, twice on eight GPUs: 163,840 outputs and zero differences/nonfinite values. A one-bit negative control was detected and saved exactly. This narrows reproducible shape-dependent GEMM defects; it does not establish that rare runtime corruption is absent.

A new isolated snapshot, `IsoExec-checkpoint-fix`, contains exactly the five files changed by the checkpoint and source-dump commits. Its other 787 files match the failed snapshot byte for byte. The failed snapshot remains unchanged. At the user’s request, the replay bundle and reviewed fixes have now been ported to live branch `fix/refusal-replay-router`, after preserving the original live work in commit `c117efe`. Cleanup commits A–F were not applied. The diagnostic relaunch started on 2026-09-19 at 18:34 UTC after the new boundary checks passed CPU and native GPU validation.

## Additional confirmed fixes

The [workspace startup correction](step13-investigation/workspace-startup-fix.md) ensures the intended workspace sizes take effect before native GEMMs. Old startup cached 32 MiB/1 MiB despite environment values for 128 KiB/1 KiB. The two configurations select different native kernels and produce different router gradients at 8,949 of 10,240 tested token counts. Both configurations remained equal across ranks in 327,680 tested outputs; this does not reproduce the historical rank split. Corrected actual-host startup uses the intended sizes on all eight GPUs and rejects stale cached settings.

The [recorder correction](step13-investigation/loaded-binary-provenance-report.md) handles replaced/deleted mapped libraries without hashing a replacement as the original. Incomplete provenance is explicit and strict replay refuses it. Serial Triton helper prewarming prevents the observed concurrent cache-build replacement.

The [native backward error correction](step13-investigation/native-backward-error-fix.md) removes silent MM/addmm/BMM retries through a different numerical provider. Successful routes are unchanged; original errors now propagate. The old code fails three injected-error regressions and the corrected code passes all nine routing/error tests. No evidence establishes that this fallback happened in the historical failed run.

## Next required evidence

Validated [checks around gradient finalization and the optimizer update](step13-investigation/trainer-update-report.md) retain complete TP gradients, native DP-owned gradients, current CPU optimizer inputs, moments, counters, master parameters and model replicas. They compare existing replicas without altering numerical values. The consolidated CPU suite passed 152 tests (one empty parameterization skipped), and CPU/SM90 execution digests are unchanged. Native TP4/DP2 optimizer tests passed with identical diagnostics-on/off parameters and selected optimizer state; all six planted faults refused collectively at the intended boundary and saved exact injected bytes.

Find the first unequal boundary through the actual backward/accumulation and update path; reproduce it, correct the underlying implementation, and validate both the reproducer and a new 50-step production run. The user explicitly authorized relaunch after the fix and requested this report. The goal remains incomplete.

## Artifacts

- `step13-provenance-causal-audit.md` and `step13-provenance-decoded.json`
- `step13-router-trainer-audit.md`
- `step13-router-numerics-audit.md` and `router-dw-probe/`
- `step13-investigation/optimizer-probe-report.md`
- `source-dump-gpu/results/summary.json`
- Immutable failed-run artifacts: `/mnt/local_store/isoexec-refusals/isoexec-refusal-dapo35-20260919T102838Z/`
