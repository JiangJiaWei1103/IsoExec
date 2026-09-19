# F2-F4 isolated refactor: progress and bounded qualification

## Scope and authorization

Latest user decision: finish the existing V1 PR before undertaking V2 migration.
Inference CP/TP+CP is explicitly out of this PR and must be refused in admission;
trainer CP stays unchanged. Deferred unwired prototypes are preserved only in the
main excluded `refactor-2026-09-19/deferred-v2-cp/`, not shipped in source bundles.
V1 inference TP2+SP is implemented in0d0533d/test-only06c6361, with local and frozen
PSC CPU checks (325 package,128 SkyRL,4 dataflow PASS). New tests must use exactly
one optimizer update, two sync acknowledgements and full comparisons at W0/W1.
The final-comparison runner, Fable adjudication and H100 qualification remain open.
Fresh admission regression suite:101PASS/2missing-native skips; verifies PCP-only,
DCP-only and TP+CP refusal even in qualifying mode, while trainer CP remains admitted.
No GPU rerun is needed solely for this refusal-only policy change; the final
SP/refactor qualifications exercise the unchanged PCP=DCP=1 positive path.

The user approved F2-F4 on 2026-09-19, explicitly selecting isolated worktrees while the original
four jobs stay queued. New GPU qualifications are sequential. One Fable bug review follows the
complete refactor/basic checks; Codex independently adjudicates it before new H100 spending.
Upstream weight-sync rebase and verl/slime implementation remain outside authorization.
The user subsequently requested inference SP if present in vLLM. Source confirms norm-based
TP+SP in the actual installed vLLM 0.28.0. This is now an additional authorized feature, NOT
implemented by F2-F4. See `INFERENCE_SP_PLAN.md`; hold the final Fable review until that expanded
patch is ready and refresh the existing F2-F4-only review prompt.

Worktrees: `worktrees/framework-boundary-refactor/{IsoExec,SkyRL}`;
both branches `codex/framework-boundary-refactor`. Main campaign checkouts and existing staged
jobs are unchanged. The original full parallelism matrix remains incomplete; this refactor does
not implement inference CP, standalone SP/EP, or the missing exact trainer cases.

## Committed source pairs

| Change | IsoExec | SkyRL | State |
| --- | --- | --- | --- |
| F2: package-owned full-mode admission | `3a88b5521f2e742005325d34c91c57c6ab38fab1` | `2f93c97bc9df97bba52346cd2ff5b292488e2138` | Signed, pushed, remote SHA checked |
| F3: codec and full-row batch helpers | `48262021fdaf767800662971668c1c499d773d11` | `aed39292b5c680daed6202b01de41a4f97a90cdd` | Signed, pushed, remote SHA checked |
| F4: worker RPC, wake checks, broadcast preparation | `799ce79b351460557aa5079ab085be1c0b33e321` | `94a47bc96054c21d77c4e72bd67d6a478274b0c8` | Signed, pushed, remote SHA checked |

For F2-F4 ALONE, no IsoExec `ops/`, `runtimes/`, `sync/`, topology table or GPU harness source changed relative to
`43252ab`; SkyRL `uv.lock` / `pyproject.toml` are byte-identical to `7bf1dfa6`. SkyRL production
diff is +57/-281 lines across eight files, a net reduction of 224 lines, not a correctness metric.
Two PR-only helpers without production callers were removed; the production comparator remains
in IsoExec. Native lifecycle timing, resource placement, wire fields and weight-sync algorithms
remain in place. Full-mode codec entry points now lazily delegate to the required IsoExec package;
the default/action codec paths do not import it.

## Validation so far

CPU suites overlap; do not sum them into a unique-test total.

| Evidence | Result / scope |
| --- | --- |
| F2 local suites | IsoExec 49 PASS / 1 missing-MCore SKIP; SkyRL 192 PASS |
| F2 differential | 2001 configurations, zero old/new acceptance or resolution differences |
| F3 local suites | IsoExec 34 PASS; SkyRL wire 42 PASS; data flow 4 PASS |
| F3 codec differential | 32 shapes, pybase64 and stdlib, identical payloads/decoded bits; writable rows retained |
| Reference-order mutation | Moving actual policy evidence attachment before reference forward is rejected by the regression test |
| F4 focused local suites | IsoExec 57 PASS; SkyRL 54 PASS / 2 FAIL because local vLLM is absent |
| Combined local package suite | 185 PASS / 3 missing-native-dependency SKIP |
| Combined local SkyRL seams | 100 PASS |
| PSC refactor container | IsoExec 190 PASS / no SKIP; SkyRL 112 PASS plus corrected async subset 16 PASS; dataflow corrected subset 4 PASS / 91 deselected. CPU-only on the F4 source pair, no Ray/CUDA work, frozen shared environment |
| Fable | Official dry-run preflight PASS: first-party Claude Fable 5.1, max effort, tool-free/read-only/no fallback. Real review NOT_RUN; now waits for the user-added inference SP implementation |
| New H100 qualification | NOT_SUBMITTED |

The local command with the mistaken nonexistent `test_trainer_base.py` selected no tests; its
exit-4 log is retained and is not counted. The corrected invocation selected actual source paths.
Previous baseline inventory failure (MCore 0.19 literal vs actual pinned 0.20) remains visible;
see `MCORE_AUDIT_2026-09-19.md`. No version assertion was suppressed or widened.
The first container SkyRL/dataflow runs had 16 and 1 FAIL respectively because pytest-asyncio
was absent: those async tests never ran. Preserve both logs and the initial outer exit 1.
Rechecks loaded the existing pure-Python pytest-asyncio 1.4.0 under node-local `/tmp` only;
the 16-test and 4-test commands both exited 0. No production source, assertions or shared
environment were changed to obtain those passes. Tested dependency requirements were checked
against actual pytest 9.1.1 and typing-extensions 4.16.0.

Durable raw evidence: main checkout `test_examples/parallelism/refactor-2026-09-19/` (git-excluded).
Local frozen executable is `/Users/future-outlier/miniconda3/envs/skyrl/bin/python`, invoked through
`uv run --isolated --no-project --offline -- <executable>`, with both worktrees on `PYTHONPATH`.
PSC uses `tools/ops/cpu_refactor_inside.sh`: committed bundles, exact SHA checks, unique node-local
scratch, CPU/no-Ray guard, no package install or Ocean deletion.

## Selected H100 impact map (after Fable adjudication)

These are new source-affected regression attempts, not replacements for immutable historical PASS.
Run in this order, one new job at a time; failed attempts are diagnosed before retry/advancement.
Use the preserved named manifests, including model revision, prompts, seed and resolved topology.

| Order / preserved envelope | Changed real path / invariant | H100s | TimeLimit | Maximum SU |
| --- | --- | ---: | --- | ---: |
| B-D | full payload -> codec -> native batch -> policy prescore; bit preservation, padding, one-bit refusal; GDN sleep/wake adapter | 1 | 01:15:00 | 2.5 |
| T10-a01 (SP=false, not original SP=true T10) | asymmetric colocated destination query and UUID pairing; every owner gets its own stream | 2 | 01:15:00 | 5 |
| C15-a02 | PP source -> wider TP destination through native IPC; relocated destination query cannot change PP re-cut/ownership | 4 | 01:15:00 | 10 |
| C16-a02 | TP/EP local streams with distinct per-GPU metadata and multi-worker wake checks | 4 | 01:15:00 | 10 |
| C11-a01 | non-colocated NCCL sender invokes package preparation on the assigned device before communicator creation | 4 | 01:15:00 | 10 |

Total maximum for the selected set: **37.5 SU**, not prepaid or reserved until individually
submitted. At 20:18:17Z balance was 342/505 and original queued maximum was 84 SU; recheck
`balance - outstanding maximum reservations - new maximum >= 100` immediately before submission.
This is not authorization to consume the remaining balance or retry without diagnosis.

Source-derived non-impact / boundaries:

- T01/T06/C6/C7: no TP/SP/CP operations, packing/ownership mapping or numerical backward code
  changed. Shared codec/batch path is covered by B-D and SP-bearing C15/C16. Do not rerun these
  solely because files moved; no new exact-topology GPU PASS is claimed for them.
- C9: expert-replica gradient reduction and logical export are unchanged. EP4 proof is not
  expert-DP2 proof; preserve C9's historical scope instead of silently replacing it.
- C12/C14: no NCCL transport, PP gather or stream representation replacement; C11 checks the
  moved preparation seam. Original C14 remains a separate pending baseline qualification.
- I04: `_call_all_servers` fan-out and response semantics did not change; the new public façade
  delegates directly to it. CPU tests call two real fan-out branches, including partial failure;
  multi-worker GPU destinations are exercised in C16. Native dense DP remains unproved.
- Reference/KL: attachment still occurs after native reference forward; CPU mutation proves that
  ordering. No reference lifecycle change; no new GPU KL qualification claim.
- Action/default: no full-row payload added and disabled paths do not import IsoExec. Existing
  user-removed action equality enforcement stays removed. Action GPU certification is not added.
- S1: repeated model/cache lifecycle implementation is unchanged; moving the awaited verification
  call does not justify rerunning the completed soak. If Fable finds an actual lifetime change,
  amend this impact map before any extra test.

## Acceptance and publication

Apply `REFACTOR_PLAN.md` section 7 without weakening it: clean exact source/import identities,
frozen runtime and NCCL ABI, real parallel work, ONE optimizer update/two acknowledged AND compared
weight versions W0/W1, finite nonzero gradients and changed weights, zero full-row bit mismatches and complete
key/slice coverage. A one-bit negative control must refuse before any optimizer step without
hanging. Require terminal success, `gate.json=PASS_LOCAL`, independent saved-array verifier PASS,
local/Ocean SHA256 agreement, complete reproduce manifest and posted/reserved cost distinction.
Each successful new attempt is signed/committed/pushed independently with its exact source pair;
do not overwrite the old case's historical proof or graduate an unmeasured topology.

New excluded case IDs are `R-BD`, `R-T10`, `R-C15`, `R-C16`, `R-C11`; each preserves the parent
manifest/prompts while recording refactor provenance and its 75-minute maximum. `R-BD` uses the
current B-D case (the original attempt predates the copied case manifest); its prompts are
byte-identical to B-D-a01. Preflight must verify the actual staged configuration before submission.
Staging accepts explicit worktree source paths and requires clean trees. Set
`STAGE_REQUIRE_FROZEN_ENV=1`; a pin mismatch must fail before any shared-venv installation or
install-lock mutation. The actual refusal guard passes two CPU regression cases.

Any reviewer finding is `accept / reject / defer` with a source path and falsifiable reason.
Confirmed bugs receive scoped fixes and repeat only affected CPU/container/GPU checks. No Fable
style suggestion alone expands the refactor or authorizes the separate upstream migration.
