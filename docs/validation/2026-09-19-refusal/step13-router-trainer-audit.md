# Step-13 replicated-router trainer audit

Read-only source/receipt audit, 2026-09-19. Run `avoueh70`; no source changes, GPU work, imports of runtime packages, or restart. This report supersedes the initial interpretation of provenance transition records as a two-by-two split.

**Finding:** the failed resident router differs on **ranks 2 and 6 only**, one complete data-parallel pair. Its entire distributed-optimizer shard is owned by **rank 6**. Normal parameter all-gather would copy a rank-6 update difference onto rank 2; simultaneous independent faults on both ranks are unnecessary. Source inspection establishes this ownership and the intended ordering, but does not establish whether the first bad value was a backward gradient, an Adam state value, the CPU update, or later storage mutation.

## Evidence boundary

The parent and bundle-core decoded the step-13 provenance fingerprints and independently confirmed them in the preceding `sync.json`: only `lm.layers.1.mlp.router.weight` differs, ranks 2/6 agree with each other, and 30 of its 32 64-KiB chunks differ from the six-rank majority. Step 12's eight resident router hashes agree. These are exact-byte findings, **not a measurement of numerical magnitude or number of unequal elements**: one changed float per chunk would also change 30 chunk hashes. The actual tensor bytes were not dumped by source-duplicate preparation, and gradient/Adam-state hashes are absent.

The refusal happens before reshard output, IPC transfer, engine generation, or step-13 scoring. Thus an engine-only attention/GDN state error cannot directly explain this recorded resident-trainer replica mismatch. It does not yet prove that the historical run's token divergence had the same cause.

The gate covers training batches, not individual optimizer updates. Configuration is train batch 128, policy minibatch 32, one update epoch: four optimizer updates per batch. SkyRL explicitly steps after each minibatch ([training loop](/home/ray/default/SkyRL/skyrl/train/trainer.py:1587)). Equal model bytes at the preceding gate do not prove equal Adam `exp_avg`/`exp_avg_sq`: small gradient differences can accumulate in hidden moments before changing a rounded FP32 parameter value.

## Router replication and exact optimizer ownership

The logical declaration is FP32 `[256,2048]`, fully replicated, loaded from checkpoint BF16 by exact upcast ([router declaration](/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/common/vocabulary.py:129)). Its Megatron attributes are `tensor_model_parallel=False`, `allreduce=True` (ordinary dense DP buffer), `isoexec_tp_replicated=True`, `reduce_grad_over_tp=False` ([attribute protocol](/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/runtimes/megatron/checkpoint.py:179)).

The last attribute is intentional. Expert dispatch slices routing probabilities over TP tokens; backward fills each rank's disjoint token interval in an otherwise-zero full tensor and TP-SUMs it. The complete routing-probability gradient is thus returned to every TP peer ([token-shard backward](/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/runtimes/parallel.py:1384), [probability sharding](/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/runtimes/parallel.py:1477)). Summing the router parameter gradient again would multiply a supposedly complete gradient by four. The host's extra final TP SUM selects only `reduce_grad_over_tp=True` parameters ([selection](/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/runtimes/megatron/host.py:1202)); it does not reconcile routers after the optimizer.

Production TP groups are `[0,1,2,3]` and `[4,5,6,7]`; DP pairs are `[0,4]`, `[1,5]`, `[2,6]`, `[3,7]`. Every rank's persisted step-13 storage receipt independently reports the same layout for layer-1 router:

| Quantity | Value |
|---|---:|
| FP32 buffer storage | 83,886,080 bytes = 20,971,520 floats |
| Router offset | 19,922,944 floats = 79,691,776 bytes |
| Router extent | 524,288 floats = 2,097,152 bytes |
| DP2 shard boundary | 10,485,760 floats |
| Router interval | `[19,922,944,20,447,232)` floats |

Example immutable evidence: [rank-6 step-13 receipt](/mnt/local_storage/isoexec-refusals/isoexec-refusal-dapo35-20260919T102838Z/.trainer/rank6-pid1100763/step13/sync.json:1). All eight receipts have equal buffer size, offset, and `[2048,1]` stride.

`overlap_grad_reduce=False` forces one bucket per dtype group ([disable bucketing](/mnt/local_storage/isoexec-build-clean/envs/core/lib/python3.12/site-packages/megatron/core/distributed/distributed_data_parallel.py:70)). Distributed optimizer lays parameters in reverse order ([buffer layout](/mnt/local_storage/isoexec-build-clean/envs/core/lib/python3.12/site-packages/megatron/core/optimizer/distrib_optimizer.py:505)), then splits each bucket into equal contiguous DP-owned intervals ([ownership](/mnt/local_storage/isoexec-build-clean/envs/core/lib/python3.12/site-packages/megatron/core/optimizer/distrib_optimizer.py:138), [split calculation](/mnt/local_storage/isoexec-build-clean/envs/core/lib/python3.12/site-packages/megatron/core/optimizer/distrib_optimizer.py:225)). The buffer is exactly forty 2-MiB routers, with no split inside this router. Consequently each DP-rank-1 process owns the complete layer-1 update: ranks 4/5/6/7 own the four TP replicas. Rank 2 owns no optimizer state for this router; rank 6 owns all of it for their pair.

```mermaid
flowchart LR
  R2["rank 2 local router dW"] --> RS["DP pair 2,6: average reduce-scatter"]
  R6["rank 6 local router dW"] --> RS
  RS --> G6["rank 6 owns whole layer-1 router gradient"]
  G6 --> CL["global-norm clipping on GPU"]
  CL --> CPU["D2H gradient → rank-6 CPU AdamW + moments"]
  CPU --> P6["H2D updated FP32 router on rank 6"]
  P6 --> AG["DP parameter all-gather"]
  AG --> B2["rank 2 resident router"]
  AG --> B6["rank 6 resident router"]
  B2 --> CHECK["next sync/provenance: 2 and 6 differ from majority"]
  B6 --> CHECK
```

This pattern follows from ordinary DP update ownership. A differing contribution from either rank 2 or rank 6, or a later error only on owner 6, is sufficient. The observed pair does not implicate a special two-rank TP subgroup or prove a NCCL reduction-tree fault.

## Actual gradient/update ordering

1. SkyRL defers finalization until the complete accumulated minibatch, then invokes it once ([deferred finalization](/home/ray/default/SkyRL/skyrl/backends/skyrl_train/workers/megatron/megatron_model_wrapper.py:212), [worker optimizer boundary](/home/ray/default/SkyRL/skyrl/backends/skyrl_train/workers/megatron/megatron_worker.py:1582)). This avoids a known non-idempotent repeated reduce-scatter; the inspected path contains the guard.
2. Megatron synchronously reduce-scatters the FP32 dense gradient buffer over the DP pair, with `ReduceOp.AVG` because `average_in_collective=True`. It uses the current stream with `async_op=False` in this configuration ([collective selection](/mnt/local_storage/isoexec-build-clean/envs/core/lib/python3.12/site-packages/megatron/core/distributed/param_and_grad_buffer.py:669)). Router owner rank 6 then receives a `decoupled_grad` view of its entire local router gradient ([owned grad view](/mnt/local_storage/isoexec-build-clean/envs/core/lib/python3.12/site-packages/megatron/core/optimizer/distrib_optimizer.py:2746)).
3. Chained optimizer computes the global gradient norm, then clips before stepping ([chained step](/mnt/local_storage/isoexec-build-clean/envs/core/lib/python3.12/site-packages/megatron/core/optimizer/optimizer.py:1854)). TP replicas are deduplicated for the norm, while the same coefficient is applied to all owned parameters. The production precision-aware path installs a dtype-grouped TE multi-tensor adapter, avoiding mixed BF16/FP32 interpretation ([dtype-safe norm and scale](/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/runtimes/megatron/grad_kernels.py:19)). The router FP32 gradient remains a view, without BF16 conversion at this stage.
4. Offload fraction is 1.0. CPU optimizer is `torch.optim.AdamW`, `fused=True` ([CPU Adam selection](/mnt/local_storage/isoexec-build-clean/envs/core/lib/python3.12/site-packages/megatron/core/optimizer/__init__.py:510)). Overlap creates **one CPU optimizer per parameter**, including a separate layer-1 router optimizer ([CPU optimizer partition](/mnt/local_storage/isoexec-build-clean/envs/core/lib/python3.12/site-packages/megatron/core/optimizer/cpu_offloading/hybrid_optimizer.py:227)). CPU FP32 parameters/moments persist across steps, separately from resident GPU weights.
5. D2H stream waits on the caller; each parameter's gradient copy records an event; CPU waits for that event before AdamW. The post-step H2D stream waits on the caller and its completion event is inserted back into the caller stream ([copy hooks](/mnt/local_storage/isoexec-build-clean/envs/core/lib/python3.12/site-packages/megatron/core/optimizer/cpu_offloading/hybrid_optimizer.py:117), [CPU step](/mnt/local_storage/isoexec-build-clean/envs/core/lib/python3.12/site-packages/megatron/core/optimizer/cpu_offloading/hybrid_optimizer.py:150)). Source inspection found no missing wait at these edges.
6. IsoExec additionally drains the device, re-copies CPU masters, drains again, initiates force-synchronous DP parameter gathers, and drains again ([optimizer completion repair](/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/runtimes/megatron/optimizer_sync.py:6)). With precision-aware optimizer, native `_copy_main_params_to_model_params` returns early because HybridDeviceOptimizer owns copy-back; the repair's explicit CPU-copy loop still executes ([precision-aware early return](/mnt/local_storage/isoexec-build-clean/envs/core/lib/python3.12/site-packages/megatron/core/optimizer/distrib_optimizer.py:2810)). The subsequent buffer-zeroing happens after this completion ([worker completion and zeroing](/home/ray/default/SkyRL/skyrl/backends/skyrl_train/workers/megatron/megatron_worker.py:1584)).
7. Model/optimizer offload and reload each end in `torch.cuda.synchronize()` ([offload/reload](/home/ray/default/SkyRL/skyrl/backends/skyrl_train/distributed/megatron/megatron_strategy.py:230)). This excludes the previously suggested simple unfinished CPU-master copy-back story on the inspected configuration; it does not certify every earlier backward producer or tensor alias.

The FP32 router shard needs the existing leaf-view repair for CPU optimizer construction. It preserves storage and swaps both optimizer/shard references ([FP32 leaf repair](/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/runtimes/megatron/host.py:1005)). The dtype-uniform optimizer-group fix prevents checkpoint index mismatches; its own comment correctly notes that optimizer stepping does not use that index map ([dtype-uniform groups](/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/runtimes/megatron/host.py:982)). Neither is new evidence of the present failure.

## Most discriminating next checks — proposals only

1. **Locate the first router-gradient difference across TP before DP reduction.** Compare layer-1 router inputs, returned full `dprobs`, router-logit gradients, and resulting `dW` on TP peers for an actual offending minibatch. Independent forward/operator tests do not cover this complete backward composition, all tensor layouts, or native backward GEMM selection. If input and upstream gradient bytes match but `dW` differs, the GEMM/backend call becomes sharply isolated. If `dprobs` already differs, investigate its producer/lifetime and TP reconstruction instead.
2. **Bracket the DP and CPU-optimizer boundary on owners 4/5/6/7.** Record router gradient just after reduce-scatter, after clipping, pinned CPU gradient after its D2H event, CPU parameter plus both Adam moments and step counter before/after CPU Adam, and GPU parameter before/after DP gather. This distinguishes a rank-2/6 contribution from owner-6 update state or transport. Since router ownership is whole-tensor, comparisons need no reassembly. A dense-gradient global norm can be clean while a single router is wrong; it is not an equality proof.
3. **Check optimizer state equality before relying on clean model equality.** The first unequal parameter bytes may lag the first unequal gradient/moment. The four updates within a batch also need separate identifiers. Neither current sync/scoring hashes nor inference replay records gradients or moments. Checkpoints were disabled, so missing historical optimizer state cannot be recovered from weight hashes.
4. **Keep clipping/global-scalar faults as lower-priority candidates.** A different global clipping scalar should generally touch many parameters, while only one of forty routers differs; prior reported norms are below the clipping threshold, but those aggregated metrics do not certify every minibatch or per-rank coefficient in the failing interval. Existing dtype grouping is present. No evidence currently supports removing it or adding a TP broadcast to hide unequal replicas.

A source-only audit cannot distinguish ordinary low-bit numerical nondeterminism from a race or corrupted values using hashes alone. Thirty changed chunks do not mean thirty large numerical errors. The fail-closed source proof successfully prevents this inconsistent trainer policy from being served; it has localized the fault without demonstrating a causal fix.

## Companion backward audit

[Router numerics audit](step13-router-numerics-audit.md) traced the native backward GEMM provider and tested 4,800 calls across eight GPUs without cross-rank or repeat mismatches. This limits that isolated provider hypothesis under the tested layouts; it does not validate the full backward producer chain. The separate controlled-gradient optimizer harness and results are recorded under [step13-investigation](step13-investigation/optimizer-probe-README.md).

## Controlled-gradient follow-up

The [native optimizer diagnostic](step13-investigation/optimizer-probe-report.md) passed 128 controlled updates with the exact 40-router FP32 buffer, native TP4/DP2/EP8 groups and production CPU optimizer configuration. All 40 final router weights stayed equal; layer 1 gradients and Adam states stayed equal at every observed boundary. A planted CPU-gradient bit flip was caught. This narrows the update-pipeline hypothesis under the documented synchronization and reduced-BF16-geometry limitations; it is not a causal fix.
