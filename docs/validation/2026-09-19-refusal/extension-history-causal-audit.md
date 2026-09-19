# Historical extension replacement and the old step-25 refusal

Read-only audit, 2026-09-19. Run: `isoexec-arch-diag-20260918T162615Z`, W&B `4jb7eaem`. No source/cache mutation, GPU work, or production changes.

**Finding:** surviving Ninja records substantiate shared norms-library rebuilds during the old run, but do not connect a build/replacement event to step 25. The latest recorded preceding relink was **2026-09-18 22:47:54 UTC**, about **4 h 32 min before step-25 generation**. No inspected extension link record lies in the 03:19–03:31 failure window. This weakens immediate replacement as the trigger; it does not prove the historical loaded binaries were identical or exclude an unrecorded replacement.

## Evidence and timeline

The existing [handoff](/mnt/local_storage/handoff/HANDOFF-2026-09-19.md:26) already documents cross-tree rebuilds into shared torch-version-keyed directories. Earlier reports did not provide a dated link to step 25. The old [launch script](/mnt/local_storage/isoexec-sm90-prod/launch.sh:27) names a private MoE directory only; the recorded actor environment-key list in [infra log](/mnt/local_storage/isoexec-sm90-prod/isoexec-arch-diag-20260918T162615Z/logs/infra-260918_163033.log:15) likewise includes `ISOEXEC_MOE_SM90_BUILD_DIR` but no corresponding other five family variables. Environment values and historical loaded-library receipts are unavailable here.

The table uses output-mtime nanoseconds preserved in `.ninja_log` link records, **not merely current filesystem mtimes**. Ninja records are build evidence, not process-load receipts; logs may have been compacted or replaced.

| Family | Latest recorded link before failure, UTC | Relevant surviving log |
|---|---|---|
| MoE | Sep18 16:35:11.493878 | `/mnt/local_storage/isoexec-moe-sm90/build-production-clean/.ninja_log:66` |
| GDN | Sep18 16:33:33.801954 | `/mnt/local_storage/isoexec-gdn-sm90/build/torch-2.14.0.dev20260620+cu130-py312/.ninja_log:85` |
| Conv | Sep18 16:36:44.795716 | `/mnt/local_storage/isoexec-conv-logprobs-sm90/build/conv-torch-2.14.0.dev20260620+cu130-py312/.ninja_log:87` |
| Logprobs | Sep18 16:40:27.460115 | `/mnt/local_storage/isoexec-conv-logprobs-sm90/build/logprobs-torch-2.14.0.dev20260620+cu130-py312/.ninja_log:50` |
| RoPE | Sep18 16:35:45.014539 | `/mnt/local_storage/isoexec-rope-sm90/build/torch-2.14.0.dev20260620+cu130-py312/.ninja_log:99` |
| Norms | Sep18 22:47:54.296007 | `/mnt/local_storage/isoexec-norms-sm90/build/torch-2.14.0.dev20260620+cu130-py312/.ninja_log:21` |

Norms link records additionally preserve **22:21:49, 22:35:18, 22:36:35, and 22:39:13** (same log lines 2, 9, 13, 17). Object command hashes alternate, consistent with differing build commands. The surviving `build.ninja` points to `/mnt/local_storage/legacy-purge/IsoExec/.../norms_sm90/csrc` (lines 5, 33–35) and has current mtime 22:47:10. This supports the documented cross-tree hazard but does not identify every historical compiler invocation or prove differing numerical binaries.

The run was generating at 22:23:36–22:37:16 and scoring at 22:37:26–22:39:49, then entered policy training: [run.log](/mnt/local_storage/isoexec-sm90-prod/isoexec-arch-diag-20260918T162615Z/run.log:2814), [scoring gate passage](/mnt/local_storage/isoexec-sm90-prod/isoexec-arch-diag-20260918T162615Z/run.log:2968). Thus these rebuilds overlap actual run activity without an immediate refusal. After the last norms relink, the run passed the pre-update scoring gate **12 more times**, from 23:04:32 through 03:11:51 (same `run.log`, lines 3103–4389; counted subsequent `Started: compute_advantages_and_returns` events), before the step-25 failure.

Step 25 generated **Sep19 03:19:34.839–03:29:17.131**, scored **03:29:27.385–03:31:08.907**, and refused at **03:31:08.913**: [run.log](/mnt/local_storage/isoexec-sm90-prod/isoexec-arch-diag-20260918T162615Z/run.log:4403), [failure](/mnt/local_storage/isoexec-sm90-prod/isoexec-arch-diag-20260918T162615Z/run.log:4450).

Candidate shared PIK and pinned-cuBLASLt histories also have no link in that window: `/mnt/local_storage/isoexec-build-clean/cache/pik/ext/.ninja_log` jumps from Sep18 05:59 to Sep19 06:51; `/home/ray/.cache/isoexec_mm_cublaslt/ext/56df2c3401f977463a570768/.ninja_log` from Sep18 05:57 to Sep19 06:55. Their historical per-process paths were not recorded, so these are candidate-cache checks, not proof of actual loaded modules.

## Limits and interpretation

GDN/logprobs current files and Ninja histories show Sep19 **06:47** rebuilds, after the refusal; PIK/cuBLASLt 06:51/06:55 rebuilds are also later. These current files cannot establish the failed run's bytes. No historical `.so` SHA or `/proc/PID/maps` receipt was found in the bounded existing reports/run artifacts. Compile verbosity was normally off, so absent compiler text in the training logs is weak negative evidence.

The six loaders cache their extension object per process (`@lru_cache`; e.g. `/home/ray/default/IsoExec/isoexec/ops/norms_sm90/_extension.py:14`), with no per-step reload path in that wrapper. A changed pathname alone therefore does not demonstrate replacement of an already loaded module; load timing, inode replacement behavior, and the historical mapping would be needed. The surviving linker rule writes `-o $out`; it alone does not establish whether historical loaded mappings changed. No speculative linker/mapping mechanism is claimed.

**Conclusion:** shared-library rebuilds occurred during the old run, with surviving build instructions pointing at the other tree, but available timing evidence does not make it a demonstrated explanation for the isolated step-25 refusal. Historical binary identity remains unprovable from retained artifacts. Current private-build production is a useful isolation control, not retrospective proof of cause.
