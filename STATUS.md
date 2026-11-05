# IsoExec status

Updated 2026-09-10; the requested four-run, five-step native RL matrix passed.

The standalone package and fresh environment build passed the checks below.
**MiMo-7B-RL passed five native training steps in both verl Megatron/SGLang and
SkyRL Megatron/vLLM.** **GLM-4.7-Flash also passed five steps in both combinations.**
General production readiness is not established.

## Model and framework qualification

| Scope | Validated result |
| --- | --- |
| MiMo-7B-RL, standalone | All 435 decoder parameters mapped; finite full backward; exact trainer/vLLM and SGLang eager scores. vLLM graph replay, sleep/wake and changed-weight rescoring pass. |
| MiMo-7B-RL, native verl | Five Megatron/SGLang graph-mode training steps; 597,780 exact token comparisons and finite nonzero gradients throughout. |
| MiMo-7B-RL, native SkyRL | Five Megatron/vLLM graph-mode training steps, exact scores and finite nonzero gradients throughout; step-five checkpoint saved. |
| GLM-4.7-Flash, standalone | Corrected the released config's omitted rotary-layout default. Corrected output is coherent; teacher-forced next-token choices agree with native HF on 486/490 generated positions. Corrected long-prompt vLLM TP4 and SGLang TP2 gates pass exact trainer/rollout and batch/solo scores; SGLang replays 635 graphs. Earlier GLM receipts used the wrong rotary default and establish internal consistency only. |
| GLM-4.7-Flash, native SkyRL | Five Megatron TP4/EP8 and vLLM TP4 graph-mode steps, exact scores and finite nonzero gradients throughout; step-five checkpoint saved. |
| GLM-4.7-Flash, native verl | Five Megatron TP4/EP8 and SGLang TP2 graph-mode steps, 130,428 exact token comparisons and finite nonzero gradients; peak PyTorch allocation 67.70 GiB. |
| Qwen3.5-35B-A3B, native SkyRL | Five production DAPO iterations, twenty optimizer mini-batches, exact pre-update scores and finite nonzero gradients throughout; final AIME evaluation and clean exit. Historical performance parity remains unestablished. |
| Qwen3.5-9B, native verl | Five graph-mode lanes pass: FSDP/SGLang, FSDP2/vLLM, FSDP2/SGLang, Megatron/vLLM and Megatron/SGLang. Eight total optimizer updates, 345,080 exact token comparisons and nonzero gradients. |
| Qwen3.5-9B, SkyRL Megatron/vLLM | Real-checkpoint receiver checks pass exact prefill/captured decode, sleep/wake and changed/restored weight transfers. This does not qualify a full real-9B PPO run on the fresh machine. |
| Tiny model fixture, native SkyRL | Full PPO with synthetic checksum rewards passes backward, optimizer update, export and post-update weight synchronization. |

The verl FSDP/FSDP2 checks use two GPUs; Megatron uses four GPUs with TP2/DP2.
The actor token budget is 2,048; Megatron/vLLM uses engine memory fraction 0.35.
These are short validation runs of the recorded configurations.

## Fresh build and resolved failures

The bootstrap was independently rebuilt under `/mnt/local_store/isoexec-build-clean`.
It verifies five pinned numerical wheel hashes, the CUDA compiler/header toolchain
and actual framework imports. The clean CPU suite passed 760 tests with eight
skips and six subtests; another 32 targeted worker/bootstrap checks passed.
The later combined package quality pass completed 1,610 CPU tests with 28 skips.
The final wheel verified 535 packaged source files and isolated public imports.
The final HTTP-client suite passed 77 tests. A subsequent native tiny PPO run
checked the final source: exact scores, nonzero gradient, 47 changed weight
tensors, export and clean HTTP teardown.
Historical rebuild instructions, `tools/bootstrap_env.py` and validation tools are preserved on the
`debug` branch; `make setup` (`scripts/setup_env.py`) now builds the runtime.

The classic FSDP/SGLang OOM regression now passes two native Qwen9B updates.
Fixes release FSDP gathered layer weights before backward, move sleeping SGLang
static-buffer snapshots to CPU, and honor requested context and graph limits.
The tested configuration peaks at 45.25 GiB of PyTorch allocation per trainer.
Concurrent validation jobs also use isolated TransferQueue controller namespaces.

The GLM verl native run also exposed a DDP configuration bypass that duplicated
gradient storage during FP32 optimizer initialization. Using the native resolver
removed that duplication; all five GPU-Adam updates then fit. GLM rotary-layout
and borrowed MoE reduction-buffer fixes are documented in the native run report.

## Standalone naming cleanup

The master switch is `ISOEXEC`; settings use `ISOEXEC_` throughout the package,
bootstrap, active SkyRL integration and active verl integration. Runtime modules
and validation scripts now use descriptive names. Completed milestone commentary
and stale CPU failure exemptions were removed; unfinished work remains documented.

Post-cleanup validation passed 1,930 CPU tests (79 skips), 146 focused checks
(9 skips), four verl environment-forwarding tests, and the native tiny SkyRL
Megatron/vLLM PPO check: exact scores, nonzero gradient and 47 changed tensors.
The SGLang engine gate passed exact trainer scores, batch invariance and temperature
checks in 175.2 seconds. It exited successfully with a multiprocessing resource-tracker
warning during teardown. The rebuilt wheel matches all 536 packaged source files
and passes isolated public imports. These checks supplement the production runs
above; those earlier receipts retain their original source identities.

Cleanup receipts are under `/mnt/local_store/isoexec-bringup/naming-cleanup`.

## Remaining work and limits

- SkyRL saved step-five checkpoints for both models; resume remains untested.
  The two verl lanes did not test checkpoint/resume.
- Corrected GLM vLLM TP4 and SGLang TP2 long-prompt score gates pass.
  Earlier lifecycle receipts used the wrong rotary default; corrected native
  runs provide the new qualification evidence. SGLang MLA prefix-cache reuse
  and vLLM MLA level-2 sleep remain refused.
- IsoExec MTP training is unsupported.
- Historical FC2 register-spill and Qwen GDN backward nondeterminism issues
  remain open, along with pinned Megatron precision-aware/CPU-offloaded optimizer
  checkpoint limitations.
- Longer endurance/recovery runs, broader parallel configurations and performance
  qualification remain outstanding. Native Hugging Face bitwise fidelity is not claimed.

## Evidence and history

- 35B production DAPO investigation (local report, 2026-09-10):
  completed five-step run, historical W&B comparison and package quality corrections.
  Total step time is 1.35% higher than the September 8 predecessor over shared
  steps; generation throughput is 9.91% lower. Performance parity is not established.

- Native RL validation (local report, 2026-09-10):
  all four completed five-step results, configurations and resolved failures.

- Fresh-machine validation (local report, 2026-09-09):
  detailed checks, configurations, receipts and OOM investigation.
- [Historical standalone bringup status](docs/history/standalone-bringup-status.md):
  earlier results, superseded matrix entries and previous-machine hardware issues.
- [Original extraction manifest](docs/history/EXTRACTION.json): source revision and
  original file hashes; this is provenance, not a checksum of the current package.

Receipts and logs are under `/mnt/local_store/isoexec-bringup`; they are local
validation artifacts. Experiment reports are kept locally in the ignored
`docs/validation/` directory. Debug instrumentation and reproducible validation
scripts are preserved on the `debug` branch.
