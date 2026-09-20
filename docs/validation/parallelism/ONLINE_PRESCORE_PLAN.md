# Online prescore option A: IsoExec-only implementation and qualification

Status: IMPLEMENTED / LOCAL CPU VERIFIED / PSC GPU PENDING, 2026-09-20.
This is not a GPU PASS.

## Immutable scope

- IsoExec baseline0a842f7930bf4592a8b3233e07704f86625896bf, isolated branch
  `codex/online-prescore-gate` at `worktrees/framework-boundary-refactor/IsoExec`.
- SkyRL94a47bc96054c21d77c4e72bd67d6a478274b0c8, NO repo edits (including tests/docs).
  Check HEAD, tree and porcelain before/after. It already exposes the necessary
  IsoExec configuration, batch hooks, worker factory and generic engine RPC.
- V1 only; inference CP/V2 deferred. Existing queued source bundles immutable.
- No scheduler recreation, no new8-GPU jobs, no shared runtime mutation/deletion.

## Existing call path and missing proof

Native `RayPPOTrainer.generate` -> conversion -> policy prescore ->
`WorkerDispatch.forward` / `forward_from_staged` -> worker `_forward_logprobs`
-> native MCore schedule -> IsoExec scorer -> native RPC return -> training.

The scorer already compares exact fp32 logprob slices. The driver waits for all
RPCs but then derives verified-row count from the loss mask; `WorkerOutput.cat`
drops non-collection-rank outputs. Global row/slice coverage is currently an
offline qualification check, not a live completion proof. Option A closes that
gap without changing the numerical kernels, adding full-row gathers, or copying
the framework's training loop.

## Implemented boundary

1. Pure IsoExec checker: immutable expected row identities, expected rank roles,
   exact vocabulary tiling, no duplicate/missing/foreign rows, source version and
   error/completion checks. Raw probability equality still happens on each shard;
   hashes do not substitute for that comparison.
2. IsoExec SkyRL driver adapter: wrap only opt-in full-mode generate/conversion/
   prescore boundaries through the existing engine-argument install hook. Read
   engine worker identities before/after generation through the existing generic
   collective RPC. Bind the observed version to the converted batch.
3. Metadata-only online collector, scoped to the driver/batch (not detached and
   not an independent model execution service). Workers publish actual comparison
   reports; the driver blocks on complete coverage BEFORE native training. Do not
   carry reports in scalar metrics that WorkerOutput.cat would discard. Collector
   state is bounded and cleared after each batch; failures poison the batch.
4. IsoExec worker adapter: install around `_forward_logprobs` during package-owned
   `init_model`. This internal method is dynamically called by the unchanged Ray
   worker method, avoiding changes to Ray's cached actor method dispatch. It sees
   batch metadata before native microbatch construction drops custom metadata.
   Scope actual scorer observations; report completion only after the native
   schedule returns. Non-last PP/empty CP ranks still report completion.
5. Compare failures are recorded for a coordinated rejection at the safe outer
   boundary, not used to abandon a TP/PP collective halfway through the schedule.
   Pre-forward structural/version failures must be coordinated before kernel work.
   Unexpected CUDA/Ray failures cannot turn into PASS; timeouts fail closed.
6. Records remain optional debug artifacts. The live gate—not an offline process—
   authorizes progression. Preserve historical arrays and keep offline replay as
   optional independent test evidence, not the sole source of a runtime verdict.

The framework-free checker, Ray collector, worker wrapper and live receipt gate
now implement this boundary entirely in IsoExec. SkyRL remained byte-for-byte at
94a47bc96054c21d77c4e72bd67d6a478274b0c8. GPU/runtime qualification remains
pending; no topology is graduated by the local results below.

Local evidence on 2026-09-20: 145 focused checks passed (one optional native-
dependency skip), including exact counterexamples, the real package hooks,
single-update lifecycle and campaign receipt parser. A real local Ray two-rank
collector/participant transport probe passed. The broader current-tree selection
reported 410 PASS / 13 SKIP plus eight baseline failures reproduced unchanged at
the clean 0a842f7 baseline (SM90 inventory/lints and absent local Triton); PSC's
frozen runtime owns the native dependency checks.

## Minimal changed-path tests and budget envelope

CPU: exact-cover positive/negative tests; omitted/duplicate row or shard (including
same aggregate counts), wrong rank/prefix/version, padding and empty-owner handling,
multi-microbatch completeness, collector reset/replay/concurrency/failure, native
driver and worker call-path tests, default/action-mode non-impact. Use real local
CPU/Gloo/Ray tests off the PSC login node where appropriate; PSC login checks
remain CPU/no-Ray under the frozen container and guard.

GPU candidates, in order, subject to final review/preflight and live reservations:

| Case family | New evidence | H100 | Maximum walltime | Maximum SU |
| --- | --- | ---: | --- | ---: |
| TrainerTP2/SPoff -> serial engine | TP slice coverage, asymmetric placement, negative owner | 2 | 75min | 5 |
| TrainerTP1/DP2 -> serial engine | Disjoint sample coverage and missing-replica refusal | 2 | 75min | 5 |
| TrainerTP2/SPon -> serial engine | SP packing with complete online coverage | 2 | 75min | 5 |
| TrainerTP2/EP2/SPon -> serial engine | EP transport without replacing the original SPfalse receipt | 2 | 75min | 5 |
| TrainerCP2 -> existing compatible engines | CP disjoint token ownership and empty scorer rank | 2 | 75min | 5 |
| TrainerTP2/SPoff -> engineTP2/SPon | New inference SP and W0/W1 online gate | 2 | 75min | 5 |
| TrainerTP2/SPon/PP2 -> engineTP4 | PP completion plus existing destination re-cut seam | 4 | 75min | 10 |
| TrainerTP2/SPon/DP2/EP4 -> engineTP2/DP2/EP4 | Four-rank membership and multi-engine ownership | 4 | 75min | 10 |
| TrainerTP2/SPon -> non-colocated engineDP2/EP2 | Non-colocated source/version/RPC boundary | 4 | 75min | 10 |

Total candidate ceiling60SU, not a reservation until each job is staged/submitted.
Only source-affected new attempts; do not replace or rerun unaffected old PASS.
Use preserved checkpoints/revisions/prompts; mark A-tiny as a fixture, not released
MiMo qualification. Consolidate overlapping cases only with an explicit impact
argument. Recheck balance - all outstanding maxima - new maximum >=100SU before
every launch. Last snapshot342/505 with84SU original reservations is dated.

Acceptance: exact clean source/runtime identities, unchanged SkyRL, real enabled
axes, full-vocabulary bit equality plus runtime exact coverage and version gate,
negative control refuses before mutation, exactly one native optimizer update,
W0 and W1 both sync/ack/compare, finite nonzero gradients/changed weights, no W2,
clean terminal status and reproducible small runtime proof plus artifact hashes.
Complete the existing single-update harness and its independent tests first.

Per the latest user order, run the frozen PSC checks and sequential qualifications
first; perform one combined Fable review of the tested final version afterward and
independently adjudicate every finding. Commit/sign off and push each coherent
change and each qualified case to the personal IsoExec remote; no SkyRL commits or
pushes.
