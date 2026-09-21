# Qwen3.5-9B: native verl versus IsoExec

Both runs completed five GRPO training steps and exited successfully. W&B independently confirms both runs are finished with exactly steps 1–5. Every gradient norm was finite and nonzero. IsoExec's pre-update trainer/rollout raw-logprob check was exactly zero on every step, covering 2,395,027 response tokens in total.

This is an end-to-end implementation comparison using native verl training, not a custom trainer or a claim that the two implementations produce identical sampled trajectories.

## Runs and provenance

- [Native W&B run](https://wandb.ai/zander-jiang/isoexec-verl-qwen3-5-9b-ab-20260920/runs/40970988eef7)
- [IsoExec W&B run](https://wandb.ai/zander-jiang/isoexec-verl-qwen3-5-9b-ab-20260920/runs/59dcd7d50102)
- IsoExec branch `sm_90-ops`, commit `5c3902d8c38383213a2d1974ce3f9deb484fe481`.
- verl commit `84e014b4c2ba2ec32c9a47fb85067454f90e8e82`, including pre-existing uncommitted integration changes preserved and captured in source receipts. This is not a pristine upstream checkout.
- The launcher invokes the existing `verl/examples/grpo_trainer/run_qwen3_5_27b_fsdp.sh` unchanged. The dense Qwen3.5 example is adapted to the local original Qwen3.5-9B checkpoint and verl-format GSM8K with its native rule reward.
- Both runs started independently from the same original checkpoint. Full model/data SHA256 receipts and matching source receipts are stored with the experiment.
- Artifacts: `/mnt/local_store/isoexec-verl-9b-compare-20260920`. Detailed comparison: `comparison/comparison.{md,json}`, per-step CSVs alongside. W&B verification: `wandb-verification.json`.

## Common configuration

Eight H100 80GB GPUs; native verl V1 GRPO loop; FSDP2, BF16 parameters, eight training ranks, sequence parallelism 1; vLLM TP4 with two rollout replicas. Each step uses 64 prompts and five responses per prompt. Prompt/response limits are 1024/2048; model length 3072; rollout capacity 320; memory utilization 0.6. PPO minibatch 16, per-GPU microbatch 1, learning rate 1e-6, gradient checkpointing enabled, dynamic batching disabled. Seeds are 42 and data shuffling is disabled.

KL loss/reward and the reference policy are disabled in both runs. Parameter/optimizer offload is disabled. Raw rollout logprobs are enabled; temperature 1, top-p 1, top-k -1. Prefix caching is disabled; chunked prefill is enabled. Both use `FULL_DECODE_ONLY` graphs, compilation mode 0, one graph warmup, and FP32 recurrent-state cache. Checkpointing, evaluation, and resume are disabled; the training limit is five steps.

The resolved configurations differ only in IsoExec activation and explicit run/deployment identities: 31 allowed differences, zero unexpected differences. IsoExec's activation inherently selects its batch-invariant numerical profile and owned providers.

## Measured results

| Step | Native seconds | IsoExec seconds | Native reward | IsoExec reward | IsoExec checked tokens | Max raw logprob gap |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 256.98 | 575.06 | 0.490625 | 0.506250 | 492,324 | 0 |
| 2 | 77.64 | 57.66 | 0.606250 | 0.612500 | 455,547 | 0 |
| 3 | 78.10 | 56.06 | 0.506250 | 0.537500 | 473,734 | 0 |
| 4 | 76.30 | 91.10 | 0.584375 | 0.565625 | 480,275 | 0 |
| 5 | 76.56 | 58.74 | 0.603125 | 0.531250 | 493,147 | 0 |

All five timed steps totaled **565.57 seconds native versus 838.62 seconds IsoExec**: IsoExec took 48.3% longer including its cold first step. Startup before training is excluded from these totals. First-step IsoExec scoring performed substantial GEMM autotuning for unseen sequence lengths; backward kernels also initialized during this step.

For steps 2–5, normalize by the sum of actual response-token counts, not by the average of individual step ratios. Native generated 1,874,126 response tokens and IsoExec generated 1,902,703. The slower IsoExec fourth step is included.

| Phase | Native seconds / million response tokens | IsoExec seconds / million response tokens | IsoExec time change |
|---|---:|---:|---:|
| Generation | 57.13 | 67.97 | +19.0% |
| Trainer scoring | 22.54 | 12.58 | -44.2% |
| Policy update | 72.94 | 45.15 | -38.1% |
| Weight synchronization | 11.51 | 12.29 | +6.8% |
| Entire step | **164.66** | **138.52** | **-15.9%** |

IsoExec's fourth-step slowdown was in generation (57.33 seconds, versus 23.34–25.29 on its other later steps). Rollout-worker logs show additional GEMM autotuning in the step 3–4 interval, supporting tuning as a contributor; concurrent, buffered logs cannot attribute the entire excess wall time. Steps 2–5 are therefore post-first-step measurements, not guaranteed fully warm measurements. The aggregate above retains this slower step. Five steps do not establish a stable long-run throughput distribution.

## Interpretation and limits

- The exact zero gap compares IsoExec trainer scoring against its own rollout engine before each update. It does not compare IsoExec outputs or weights against the native run.
- Native `training/rollout_probs_diff_*` measures absolute probability differences after exponentiating logprobs. Its maximum was nonzero; it is not a raw tokenwise logprob maximum. The native summaries do not provide that raw maximum.
- Native verl's Qwen3.5 implementation retains the visual branch and executes a dummy visual forward with zero contribution even on text inputs. IsoExec executes its text core. The timing difference therefore includes this implementation difference, not just operator speed.
- Average rewards across the five batches were 0.558125 native and 0.550625 IsoExec. This short, sampled training comparison does not establish learning-quality equivalence or superiority. Roughly 30–37% of responses reached the configured length limit.
- Native FA2 2.8.4 and causal-conv1d 1.7.0 were built in a private external overlay against the shared PyTorch 2.14 nightly environment. Native ABI imports and packed GPU forward/backward smoke checks passed. Both arms used this same environment; core packages were not replaced.
- Startup provider audits verified native FSDP/Qwen3.5 and native FlashInfer GDN for the baseline, and the IsoExec unified model and private extension mappings for the second run. Some CPU-prebuilt IsoExec libraries rebuilt before first use because Ray inherited `CUDNN_PATH`; all eight engines mapped current, consistent binaries, with no stale/deleted mappings observed.
- PyTorch's FSDP view-output warning was reviewed: the active verl loss path pads/stacks returned logprobs and uses out-of-place operations; its scalar loss adjustments do not mutate the returned views. No runtime change was made for this advisory. Finite gradients are not a per-parameter gradient-completeness proof.

## Validation and cleanup

The comparison tool returned PASS: five consecutive steps per arm, successful exits, finite gradients, every IsoExec exact-score gate zero with positive token coverage, and matching scientific configuration/source/model/data receipts. The comparer passed its 18 CPU tests; native dependency GPU smoke checks passed. W&B history was independently queried after both runs completed.

Both owned jobs exited, and the GPU compute-process list was empty afterward. The externally managed Ray cluster was left running. Workspace usage remained 6.2GB. Environments, build products, caches, logs, and run outputs remain outside the source workspace.

Reproduction tools: `examples/validation/run_verl_qwen35_compare.py` and `examples/validation/compare_verl_runs.py`. Use a fresh external output root and W&B target, prepare and review both resolved configurations, then run native followed by IsoExec. Existing run directories are deliberately protected from reuse.
