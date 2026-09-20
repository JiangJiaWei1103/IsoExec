# cuBLAS workspace settings applied after native initialization

Confirmed and corrected: the trainer host ran its native GEMM self-check before setting the cuBLAS workspace environment. PyTorch caches the parsed sizes, so later environment assignments reported the intended values while native GEMMs used different workspace budgets. This changes actual gradient results. It has **not** been established as the cause of the historical rank-2/6 router split.

## Reproduction

The actual host installer was executed in fresh processes on all eight GPUs, with both workspace variables initially absent, matching the recorded initial environment of the failed `sckdzlus` workers. After installation every rank reported:

| Setting | Environment after installation | Effective cached size |
|---|---|---:|
| Classic cuBLAS | `CUBLAS_WORKSPACE_CONFIG=:16:8` | 33,554,432 bytes |
| cuBLASLt | `CUBLASLT_WORKSPACE_SIZE=1` | 1,048,576 bytes |

Supplying the same settings before initialization instead produced the intended 131,072 and 1,024 bytes on every rank. The [execution-context audit](native-dw-context-audit.md) records the exact installed Torch source and startup call chain.

Both configurations then ran the same native FP32 router weight-gradient calculation for every token count 1–10,240, twice on eight GPUs: **327,680 outputs total**, with no repeat/cross-rank differences or nonfinite outputs within either configuration. Between configurations, output hashes differed at every token count 1,292–10,240 (8,949 sizes). The profiled 8,192-token GEMM selected different native kernels.

Exact saved operands at 1,292 and 8,192 tokens were byte-identical between configurations. Their outputs differed in 401,129 and 471,576 of 524,288 FP32 elements, respectively, with maximum absolute differences approximately 7.63e-6 and 6.10e-5. These are cross-configuration differences, **not a reproduction of rank divergence within one configuration**. Both full-model tests used the old actual host order; the earlier all-token-count standalone probe supplied the pins early. This discrepancy explains why that earlier probe did not cover production's effective workspace context.

## Correction

[The common host environment](../../../../isoexec/runtimes/eager/host.py) now includes the two existing workspace defaults. The fresh-actor environment resolver therefore passes them before runtime import, and direct host installation applies them before the native self-check.

[The reduction installer](../../../../isoexec/ops/mm/batch_invariant_install.py) checks the effective cached sizes before installing its overrides. A process already initialized with incompatible sizes receives an explicit restart error instead of silently claiming that a late environment assignment repaired it. The installer already unconditionally required these environment settings; the guard makes that existing policy observable. It does not reset native handles or change values to make replicas agree.

Corrected actual-host startup, again with both variables initially absent, passed on all eight GPUs: effective sizes **131,072/1,024 bytes on every rank**. The native all-shape early-pin comparison above exercises these same effective settings.

## CPU validation and scope

All three new [startup regressions](../../../../isoexec/ops/mm/tests/test_workspace_startup_cpu.py) fail on the old code and pass after correction: missing fresh-actor defaults, stale classic workspace, and stale Lt workspace. The stale-cache controls establish that rejection happens before numerical override installation.

A broader initial CPU selection passed 24 tests and exposed one pre-existing failure: the repository-wide environment-read inventory finds unclassified switches in `ops/mla_sm90/fwd.py`. The classifier, flag registry, and MLA source are byte-identical to production commit `89931e9`; the failing names were not introduced by this correction. This unrelated MLA inventory issue was not changed. Evidence is saved in `workspace-preexisting-classification-failure.json`.

The consolidated live-checkout suite passed **197 tests in 24.66 seconds**, covering replay/provenance, update diagnostics, SkyRL wiring, host bindings, workspace regressions and cross-host digests. An initial invocation imported the environment’s older editable `SkyRL-IsoExec-Standalone` checkout and failed the new optimizer-wiring assertion; rerunning with production’s explicit `PYTHONPATH=/home/ray/default/IsoExec:/home/ray/default/SkyRL:/home/ray/default/SkyRL/skyrl-gym` resolves the correct source and passes. Production launchers already set this path.

The numerical cause of the earlier router discrepancy remains unresolved. A uniform workspace discrepancy across all ranks does not explain why only ranks 2/6 disagreed. The correction removes a demonstrated configuration error and closes a test-coverage gap; optimizer-boundary evidence from production is still required.

Generated logs, source hashes, exact tensor pairs and summaries remain under `/mnt/local_store/refusal-work-20260919/step13-investigation/`, including `workspace-context-verified-summary.json`, `workspace-fixed-host-startup/`, `workspace-fixed-host-source.json`, and `workspace-{host,early}-snapshots/`. The reproducible launcher and probe are [run-router-dw.sh](../../../../isoexec/debug/tools/refusal_investigation/run-router-dw.sh) and [router_dw_probe.py](../../../../isoexec/debug/tools/refusal_investigation/router_dw_probe.py).
