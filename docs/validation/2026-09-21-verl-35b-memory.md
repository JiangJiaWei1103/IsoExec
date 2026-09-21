# Qwen3.5-35B verl training memory

The first verl DAPO production attempt, W&B
[`141fe61409b3`](https://wandb.ai/zander-jiang/isoexec-verl-qwen35-35b-dapo/runs/141fe61409b3),
failed during the first actor backward pass. It completed no training steps.
The pre-update exact-score gate precedes actor training and had returned; the
failure was a CUDA allocation error, not a score-contract refusal.

`logprobs_sm90._SampledFn.backward` requested a 1.92 GiB logits gradient with
1.75 GiB free on rank 6. The trainer occupied 70.98 GiB and its sleeping rollout
worker occupied 6.41 GiB. The failed job exited with code 1 and released its GPUs.
Its logs, resolved configuration and W&B failure receipt are under
`/mnt/local_store/isoexec-verl-qwen35-35b-dapo-20260921T065443Z/`.

## Changes

### Release obsolete eager GEMM workspaces

PIK's flat scratch buffer previously grew to each exact requested size and kept
every replaced buffer forever, even in an eager trainer with no captured graph.
A run with progressively longer sequences therefore retained the sum of earlier
maximum sizes. Monotonic growth did not bound that sum to a useful multiple of
the largest request.

The buffer now grows geometrically and retains only generations actually used
by CUDA graphs. Eager uses record their CUDA stream before storage can be
recycled. Capture requires an already warmed allocation. This changes storage
ownership, not kernels or reduction order.

An isolated GPU control made 32 increasing requests ending at 1 GiB:

| Allocation | Before | After |
| --- | ---: | ---: |
| Current workspace | 1 GiB | 1 GiB |
| Retired eager generations | 31 | 0 |
| Total allocated workspace | 16.5 GiB | 1 GiB |

FP32 and BF16 capture → eager growth → replay checks passed, as did a queued
cross-stream eager-use check and four CPU ownership tests. The failed production
process did not record a workspace inventory, so this isolated 15.5 GiB saving
is not a measurement of that process's retained scratch memory.

### Match SkyRL's bounded sampled-logprob scoring

The accepted 50-step SkyRL configuration used `logprobs_chunk_size=1024` and
requested BF16 head output. The verl adapter instead requested the host's
default full FP32 logits and scored every token row at once. Backward then
allocated another full FP32 tensor.

The verl Megatron adapter now requests raw BF16 head output and promotes
1,024-row chunks for sampled-logprob scoring. Scoring and its gradient still use
the same FP32 arithmetic before casting the head gradient back to BF16. Optional
entropy and squared-probability statistics retain the original full, shared FP32
calculation because ATen reductions need not be bitwise invariant to row count.

At 8,192 rows × 62,080 local vocabulary entries, isolated scoring peak allocation
fell from 5,085,931,008 to 3,305,944,576 bytes: **4.74 → 3.08 GiB**. Sampled scores
and BF16 head gradients were exactly equal at temperatures 1.0 and 0.7. Optional
statistics also passed exact comparisons. Eight GPU tests passed.

The model, loss, response length and optimizer precision remain unchanged.
The earlier SkyRL run also used FP32 gradient buffers and Adam moments; changing
those to BF16 would not match the accepted baseline. The production shape remains
trainer TP4/EP8/ETP1, rollout TP8, 128 prompts × 16 responses, microbatch 1,
2,048 prompt tokens plus 8,192 response tokens, with CPU optimizer offload.

## Validation and evidence

- CPU regression: **598 passed, 17 skipped**, plus six subtests, covering
  collectives, verl integration, contract checks and SGLang integration.
- Workspace controls: `/mnt/local_store/isoexec-pik-workspace-20260921/`.
- Scoring equality and memory measurements:
  `/mnt/local_store/isoexec-verl-scoring-memory-20260921/`.
- Full-model memory validation:
  `/mnt/local_store/isoexec-verl-35b-oom-fix-20260921/full16-fixed/`.

The full-model test passed on all eight ranks, exiting successfully in 370.03
seconds. It used the real verl engine, native PPO loss, TP4/EP8 placement, 16
maximum-length (10,240-token) microbatches per DP rank and two optimizer updates.
All 524,288 unique response-token scores matched exactly between scoring and
training. Gradient norms were finite and positive (35.440876 and 35.440830).

Peak PyTorch allocated/reserved memory was 44.52/46.96 GiB per GPU, including a
6.5 GiB allocation accounting for the sleeping rollout engine's observed
residency. Retired GEMM workspace stayed at zero; the active workspace peaked
at 0.25 GiB. The durable harness is
`examples/validation/verl_megatron_memory_gpu.py`.

This validates the actual trainer and CPU optimizer at the production minibatch
and maximum sequence length. It does not reproduce rollout allocator
fragmentation or weight transfer. Device free-memory samples are phase-boundary
observations, not a continuous device-wide peak. A production relaunch is still
needed to validate the complete loop.
