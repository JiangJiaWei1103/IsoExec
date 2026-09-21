# Qwen3.5-9B: five-step verl Megatron/SGLang validation

**PASS:** IsoExec completed five consecutive training steps and exited with code 0.
Every step had exactly zero rollout/trainer logprob difference, positive verified-token
counts, finite nonzero gradient norms, and zero sampled-probability differences
(maximum, mean, and standard deviation; validity metric 1).

[W&B run `8c389830ccfa`](https://wandb.ai/zander-jiang/isoexec-verl-qwen3-5-9b-sglang-megatron-20260921/runs/8c389830ccfa)
is finished. Its five history rows match the local step times, exact-score checks, token
counts, and gradient norms. Total verified response tokens: **2,184,782**.

## Configuration

- Qwen3.5-9B, eight H100 GPUs, verl Megatron trainer and SGLang rollouts with IsoExec enabled.
- Trainer TP4/PP1, bf16, sequence parallelism off, remove-padding on; parameter and
  optimizer offload disabled. Full uniform activation recomputation, one layer per span.
- GSM8K; train batch 64, five responses per prompt, microbatch size 1, learning rate
  `1e-6`, seed 42. Prompt/response limits 1024/2048, model length 3072; five training steps.
- Rollout TP4, `gpu_memory_utilization=0.45`, `free_cache_engine=True`,
  `max_num_seqs=320`; CUDA graphs enabled. Explicit SGLang arguments:
  `disable_radix_cache=True`, `chunked_prefill_size=-1`, `max_prefill_tokens=8192`,
  `mamba_ssm_dtype=float32`. Both high-level prefix caching and chunked prefill are off.
- Checkpoints and validation runs disabled. This is an IsoExec-only validation;
  the native comparison was cancelled.

## Correctness and timing

Generated tokens below come from verl's generation timing denominator,
`timing_s/gen * 1000 / timing_per_token_ms/gen`, cross-checked against mean response
length times 320 trajectories. Verified-token counts were checked independently and
happen to equal generated-token counts at every step.

| Step | Generated / verified tokens | Raw logprob gap | Gradient norm | Generation s | Scoring s | Update s | Weight sync s | Total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 493,857 | 0 | 0.479154 | 52.548 | 16.202 | 56.013 | 11.103 | 163.501 |
| 2 | 449,229 | 0 | 0.460814 | 36.530 | 9.661 | 47.877 | 10.784 | 105.125 |
| 3 | 442,650 | 0 | 0.453740 | 34.525 | 17.533 | 49.747 | 10.861 | 112.966 |
| 4 | 413,985 | 0 | 0.371198 | 35.331 | 9.615 | 47.766 | 13.047 | 106.028 |
| 5 | 385,061 | 0 | 0.240499 | 33.225 | 9.951 | 48.680 | 11.254 | 103.389 |

Excluding step 1, steps 2–5 took **427.5076 seconds**, averaging **106.8769 seconds per
step**, for **1,690,925 generated response tokens**. The weighted rate is **252.8247
seconds per million generated tokens** (3,955.31 tokens/s across the job).

| Phase, steps 2–5 | Total seconds | Seconds per million generated tokens |
| --- | ---: | ---: |
| Generation | 139.612 | 82.565 |
| Scoring | 46.762 | 27.654 |
| Actor update | 194.069 | 114.771 |
| Weight synchronization | 45.945 | 27.172 |
| Entire step | 427.508 | 252.825 |

Normalized timing uses sum(time) / sum(generated tokens), not an average of per-step
rates. Total step time includes work outside the listed phase timers. These measurements
establish no matched native speed or overhead ratio, and five successful steps do not
establish long-run stability.

## Evidence

Artifact root: `/mnt/local_store/isoexec-verl-sglang-megatron-20260921-r7`.

- `isoexec/metrics.jsonl`, `resolved-config.yaml`, `manifest.json`, `source-receipts.json`,
  and `exit.json`: recorded run, source, configuration, and successful termination.
- `analysis/summary.json` and `summary.md`: exact per-step acceptance and timing results.
- `analysis/wandb-verification.json`: finished W&B state and five matching history rows.
- `analysis/summarize.py`: reproducible analysis; `gate-controls.json` records eleven
  controls covering incomplete runs, missing/duplicate steps, nonzero exit, nonzero
  differences, invalid verification counts, and zero/nonfinite gradients.

The [SGLang GDN factory correction](2026-09-21-sglang-gdn-dispatch.md) was included.
