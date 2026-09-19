# GDN recurrent-state lifecycle causal audit — 2026-09-19

Read-only audit of the active production snapshot and installed vLLM while production `avoueh70` owns the GPUs. No source/cache edits, GPU work, imports of production code, or deferred debug wiring were performed. Only this report was written.

The later [native scheduler reachability audit](gdn-native-scheduler-reachability.md) narrows the conditional history below: the proposed combined silent-inheritance path is blocked under the tested production assumptions. Read both reports together.

## Finding

No demonstrated lifecycle cause of the historical step-25 divergence was found. Static invariants protect ordinary row reuse, chunk continuation, sleep/wake and graph replay. Two concrete integration edges remain: **zero-token scheduler iterations bypass the lifecycle driver**, and **a fresh one-token prefill is classified as decode without allocating a private row**. Individually, both often lead to a later missing-row refusal. Their composition can bypass that protection if a fresh one-token decode inherits another preempted request’s still-mapped row. Ordinary FIFO ordering restricts that composition; production reachability has not been established. See the follow-up below. This is static reasoning, not proof that either transition is unreachable or harmless.

Clean weight/constant hashes do not cover recurrent state, convolution history, slot maps, or scheduler correctness. Prior GDN arithmetic audits therefore do not eliminate this class.

## Sources and existing evidence

Paths below use `I=/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec` and `V=/mnt/local_store/isoexec-build-clean/envs/core/lib/python3.12/site-packages/vllm`.

Reviewed existing reports before inspecting code:

- `/mnt/local_storage/logs/divergence-analysis-20260919/BRIEF.md` and `step25-metadata-recovery.md`: the old dump lacks request IDs, token positions and scheduler trace. Normal stop conditions and low sampled KV usage are weak negative evidence for preemption, not a reconstruction of lifecycle events.
- `gdn/adversarial_identity_output.txt` under that directory: varied lengths/chunk plans produced identical outputs and states. `gdn/battery/pytest_output.txt`: 34 tests passed. These cover arithmetic and selected binding/reset operations, not a production native preemption history.
- `/mnt/local_store/refusal-work-20260919/packed-storage-causal-audit.md`: previously reviewed weight/storage aliasing, explicitly outside recurrent/KV state.
- Existing hybrid GPU trace replay in `extra-replay-gpu/hybrid-moe-trace-replay.log`: FULL_DECODE_ONLY replay exercised actual GDN metadata and graph execution, but did not deliberately exercise native preemption.

The completed production step-7 rank-0 receipt at `/mnt/local_store/isoexec-refusals/isoexec-refusal-dapo35-20260919T102838Z/.engine/step7/rank0-pid1096897/pre-sleep.json` confirms **mamba_cache_mode=none, prefix caching=false, FULL_DECODE_ONLY**. Thus ALIGN block rotation and prefix reuse are not active production explanations.

The root agent's already-parsed `/mnt/local_store/refusal-work-20260919/step7-trace-lifecycle-statistics.json` records 36,776 frames, 2,048 requests and completions, maximum 512 scheduled requests, 1,118 mixed new/ongoing frames, **zero preemptions and resumptions**. Root additionally reported zero per-request slot or non-null row changes. This clean step exercises considerable allocation/reuse churn, but cannot validate preemption recovery. I did not rescan its 2.59 GB trace.

## Ordinary lifecycle invariants

The active implementation is `Sm90GDN(RecurrentGDN)` (`I/ops/gdn/gdn_sm90_state.py:144`), using the shared CPR host lifecycle. It has no chunk-boundary resynchronization arithmetic (`needs_boundary_resync=False`, lines 148, 209–231). Legacy CPR phase-counter explanations do not automatically apply to this implementation.

`I/runtimes/vllm/gdn_engine_patch.py:606–623` selects the Mamba block-table slot. With production mode `none`, column zero is stable for a request's lifetime. `_sync_slot_lifecycle` at 640–719:

- Keeps temporarily unscheduled requests because their objects remain in `runner.requests`.
- Releases explicit finished/preempted requests, absent requests, and resumed requests before rebinding.
- Treats `num_computed_tokens=0` as fresh even if a resumed flag is absent.
- Renames a continuing row when its native slot changes, without moving its bytes.

Native vLLM preemption frees KV and resets `num_computed_tokens=0` (`V/v1/core/sched/scheduler.py:1033–1054`); resumption metadata includes resumed IDs and full token history (1181–1185). Native runner removes finished requests and removes unscheduled rows from the input batch while retaining their request objects (`V/v1/worker/gpu_model_runner.py:1135–1180`). This matches the intended IsoExec release/retain distinction.

Private allocation does not evict an unscheduled live request once the driver owns the pool: exhaustion raises rather than using LRU (`I/ops/gdn/gdn_recurrent_state.py:418–529`). Release and rebind check inverse ownership/free-list consistency (574–664). Missing continuing slots explicitly raise (605–623); the driver performs this check before forward for every positive computed-token count, though **only on the first layer** (`gdn_engine_patch.py:810–827`).

Fresh prefill checks native initial-state metadata before assigning a row. Convolution receives the fresh/continuing flag, and recurrence receives a negative input slot for fresh state, so stale contents of a recycled row are not read (`gdn_sm90_state.py:264–312`). Continuing prefill requires both a mapped row and a native initial-state indication (`gdn_recurrent_state.py:671–697`).

## Concrete edge 1: lifecycle driver misses zero-token iterations

The lifecycle hook only wraps `_prepare_inputs` (`I/runtimes/vllm/gdn_engine_patch.py:849–857`). Native `execute_model` first calls `_update_states`, then returns early when total scheduled tokens are zero, before calling `_prepare_inputs` (`V/v1/worker/gpu_model_runner.py:4042–4084`). Therefore the driver's comment that zero-row outputs reach release/flush (`gdn_engine_patch.py:766–767`) is not ensured by its actual hook.

Consequences must be distinguished:

1. **Terminal completion:** private rows are not immediately released, but the next nonempty pass normally removes IDs absent from `runner.requests`. If no further nonempty pass occurs, production sleep resets the entire pool. This is delayed bookkeeping, not evidence that old state leaks into the next generation.
2. **Preemption:** native runner may retain the preempted request. A missed preemption event can retain its private ownership until resumption. If another request reuses its native slot meanwhile, fresh prefill overwrites that row correctly, but both driver IDs can temporarily name the slot. A later resumed-ID release could then remove the newer request's row. The release-before-check ordering excludes the proposed same-forward silent path: `_drive` calls the entire `_sync_slot_lifecycle` at line 785; all releases finish at 701–707 and all rebindings at 709–719 before it returns; only then does `_drive` check every scheduled positive-position request at 825–827 and flush at 833. If B is scheduled alongside resumed A, its missing first-layer row refuses before forward. If B is unscheduled, its next positive-position scheduling should refuse unless it was legitimately reinitialized meanwhile. Categorize this as a bookkeeping/refusal/capacity hazard, not established silent corruption. This transition has not been reproduced, and the clean step-7 trace has no preemptions.
3. The pure-decode fast path relies on empty explicit lifecycle deltas plus equal owned/live counts (`gdn_engine_patch.py:653–685`); it does not independently prove every identity when native `scheduled_new_reqs=[]`. Correct delivery/reconciliation of prior transitions is therefore an assumption.

**The diagnostic trace does capture zero-token iterations.** Besides the `_prepare_inputs` wrapper, `I/refusal/trace.py:125–134` independently wraps `_update_states` and records whenever total scheduled tokens are zero. That wrapper does not run the GDN lifecycle driver. There is no demonstrated full-trace capture gap here. The root's summarized statistics do not include a zero-token-frame count, so this report does not invent one.

## Concrete edge 2: fresh one-token chunk

Native `split_decodes_and_prefills(..., decode_threshold=1)` classifies an all-short batch, or length-one queries before the first multi-token query, as decode regardless of whether their computed position is zero (`V/v1/attention/backends/gdn_attn.py:211`; `backends/utils.py:538–606`). The scheduler permits `min(num_new_tokens, token_budget)` for a new chunked prefill, including a remaining budget of one (`V/v1/core/sched/scheduler.py:741–757`). Production mode `none` does not invoke the ALIGN rounding guard.

IsoExec's core directly dispatches such a lane to decode (`I/runtimes/vllm/gdn_engine_patch.py:390–408`), while private rows are allocated only in prefill (`I/ops/gdn/gdn_sm90_state.py:264–268`). The driver skips `require_row` at position zero. A fresh one-token lane can consequently resolve to null state without recording the first token's recurrent state. Its next positive-position step should refuse because the private row is missing. A truly single-token completed request is a separate boundary case. No actual occurrence was established in the running job, and this is not a demonstrated explanation for the historical long completed sequences.

## Sleep/wake and graph references

Level-2 sleep resets each arena layer before unmapping: host maps, pending edits, inverse ownership, free lists and device slot maps are cleared (`I/ops/gdn/gdn_cpr_sleep.py:158–211,248–283`). Weights-only wake leaves the arena unmapped. KV wake remaps it and zeroes its state/convolution storage, then resets bookkeeping again (285–310). Thus terminal rows that never receive another scheduled forward do not survive into the next generation.

The global `_DRIVER_SLOT_BY_REQ` dictionary is not cleared by that layer reset. Fresh next-step requests force reconciliation through new IDs or position zero. Sleeping with still-live positive-position continuations would lose their state and should refuse on missing rows; correctness depends on the production generation-drain boundary. No evidence that production sleeps mid-request was found in the reviewed artifacts.

The VMM allocator remaps existing handles rather than replacing graph-owned tensor views (`V/device_allocator/cumem.py:167–241`). The slot-map buffer is finalized before capture; later required growth raises (`I/ops/gdn/gdn_recurrent_state.py:259–287`). Native GDN graph metadata copies current state indices into persistent capture buffers and fills padding (`V/v1/attention/backends/gdn_attn.py:464–479`). Captured row lookup reads the current slot tensor and current map every replay (`I/ops/gdn/gdn_cpr_rows.py:41–48`); host row numbers are not baked into the graph. Host edits are flushed before forward (`gdn_engine_patch.py:830–835`). These are concrete protections against ordinary stale graph addresses, not a proof against device memory corruption or asynchronous ordering faults.

## Limits and causal interpretation

The trace records host slot ownership and **first-layer** host row mappings (`I/refusal/trace.py:12–29`). A clean trace cannot prove that every layer's device map, convolution history or FP32 recurrent bytes agreed with those host maps. A corruption in a later layer could evade the first-layer live-row check. This is an observability limit, not evidence that such corruption occurred.

The historical step-25 artifacts cannot be joined to lifecycle transitions. Current clean generation, weight hashes, and static source review do not close that historical gap. On an actual refusal, the already-captured schedule can distinguish onset near preemption/resumption, first chunks, request completion/reuse, and step boundaries; exact replay can test whether that same host schedule reproduces it. This audit did not implement fixes, debug instrumentation, or new soaks.


## Follow-up: composition of missed preemption and fresh one-token decode

The two individual fail-closed arguments do **not** by themselves exclude silent inheritance. Static state trace:

1. A zero-token preemption frees A's native block `s`, while driver ownership `A -> s` and private map `s -> r` remain.
2. Native allocation gives `s` to a different request B. B enters at computed position zero.
3. `_sync_slot_lifecycle` (`I/runtimes/vllm/gdn_engine_patch.py:709–719`) looks up B's **old request ownership**, not the owner of its new target slot. For a new B there is no old ownership to release. For resumed B it releases B's previous slot first; that need not equal its new slot. It does not proactively clear target `s` still associated with unscheduled A.
4. If B's one-token first chunk lands in the native decode region, the driver skips its position-zero row check and `Sm90GDN.decode` resolves `s -> r`. It can read A's convolution history and recurrent state. No negative/null initial slot is supplied because fresh-prefill initialization was bypassed.
5. Subsequent `require_row(s)` checks can succeed because `s -> r` exists. Following chunked-prefill continuation can also accept that mapping together with positive native position. Thus B can continue from incorrect history. If B completes before A resumes, A's later release need not cause an intervening missing-row refusal. This is a conditional silent-corruption path, not merely capacity/refusal behavior.

There are substantial native reachability constraints:

- In FCFS, a preempted request is pushed to the **front** of `waiting` (`V/v1/core/sched/scheduler.py:1054`; `request_queue.py:92–94`). The preempting scheduler iteration does not admit waiting requests at all (`scheduler.py:576`). On a subsequent ordinary text-only iteration, A precedes an ordinary new B; failure to allocate A breaks admission, rather than skipping it (`scheduler.py:834–842`). If A and B are both admitted in that next step, all resumed-ID releases complete before any B forward. Therefore the simplest **single preempted A / ordinary new B** overtaking story is blocked under ordinary FCFS conditions.
- FCFS does not establish that a resumed request receives its own old block. Preemption can remove multiple tail requests; each is prepended to the queue, reversing their preemption order. Freed blocks enter a shared free queue, allocated from its front (`V/v1/core/block_pool.py:347,419–441`; `single_type_kv_cache_manager.py:363–377,1121–1132`; `kv_cache_coordinator.py:264–272`). No old-owner reservation exists. A resumed B can in principle receive an unscheduled preempted peer A's old slot. This weakens an argument based solely on request FIFO order, but is not proof that the complete first-token trigger occurs in production.
- FCFS also selects `skipped_waiting` before `waiting` (`scheduler.py:1724–1726`). Structured-output, remote-KV, streaming, LoRA and encoder/connector paths can allow skipped entries. No evidence that these bypass paths apply to this production DAPO workload was found; they cannot be used as a claimed production trigger.
- **Metadata ordering further restricts the one-token trigger.** Native batch reorder groups decode, short extension, long extension, then fresh prefill (`V/v1/attention/backends/utils.py:640–683`). Split uses the first query length greater than one as its boundary (`utils.py:581–606`). A fresh length-one request after an earlier multi-token prefill stays on the safe prefill path; length one alone does not imply decode. Production's baseline `max_num_batched_tokens=10240` and `max_num_seqs=512` mean ordinary one-token decodes alone cannot consume all but one token of the budget. An earlier multi-token request consuming that budget commonly also establishes the safe prefill boundary.
- The runner inserts newly admitted requests before cached/resumed additions, then condenses/reorders its batch (`V/v1/worker/gpu_model_runner.py:1189–1254,1392,1438–1443`). Therefore scheduler admission order alone is insufficient to prove final metadata order. This audit has not constructed a complete production-valid scheduler/block-allocation/batch-order sequence satisfying every condition above.

**Corrected conclusion:** target-slot freshness is not independently enforced, so the composed silent inheritance path cannot be dismissed by the individual missing-row checks. Conversely, ordinary FIFO plus metadata ordering blocks the simplest proposed transition. There is no demonstrated production instance or established explanation of historical step 25. Current clean step 7 has no preemptions and cannot decide this composition. No source edits, GPU tests or new instrumentation were performed.


## Follow-up: native reordering can expose the fresh one-token lane

The root agent identified a concrete correction to any general reliance on fresh-prefill ordering. `reorder_batch_to_split_decodes_and_prefills` sorts **only mismatched indices**, not all requests stably within their regions (`V/v1/attention/backends/utils.py:690–711`). Input `[A fresh multi-token, B fresh length-one, C ongoing decode]` has regions `[3,3,0]` and target `[0,3,3]`. B is already in its target region and stays at index 1; swapping A/C produces `[C,B,A]`. The subsequent length-based split places B in decode before the first query greater than one.

**The native runner can present exactly this input ordering.** A prior persistent batch `[F0,F1,C]` loses F0/F1 to completion or unscheduling (`V/v1/worker/gpu_model_runner.py:1148–1179`). Their indices 0/1 are registered as holes (`gpu_input_batch.py:523–528`). Added A then B fill the smallest holes in order (`gpu_input_batch.py:311–315`; `v1/sample/logits_processor/state.py:93–108`), leaving C at index 2. `condense()` immediately returns because no holes remain (`gpu_input_batch.py:695–698`). Only afterward does `_may_reorder_batch` run (`gpu_model_runner.py:1438–1445`). The runner does not first compact C to index zero. The same construction can use two resumed requests because their states are appended to `reqs_to_add` and passed through this identical insertion path (`gpu_model_runner.py:1392,1438–1439`).

This establishes compatibility of the root's metadata counterexample with actual worker batch maintenance. It does not establish the complete silent-corruption history: fresh/resumed lengths and the 10,240-token budget must produce B's one-token first chunk; an unscheduled preempted peer's stale mapping must still occupy B's new native slot; and release events for that peer must not clear it before B runs. A zero-token iteration itself removes all requests from the persistent input batch, so the above mixed batch requires intervening nonempty iterations; it is not automatically the immediate next batch. These remaining scheduler/allocator-history constraints were not fully constructed or reproduced. Nevertheless, fresh-prefill grouping is **not** a sufficient invariant to exclude the combination, and the earlier isolated-refusal arguments remain insufficient.


## CPU reproductions: metadata classification and stale target ownership

Two bounded CPU reproductions now verify the component behavior using unchanged function bodies extracted from the installed sources with Python AST. They do not import production runtime modules or execute GPU work.

1. Root artifact `gdn-metadata-order-reproduction.json` / script `reproduce-gdn-metadata-order.py`: native reorder and split functions receive scheduled queries `[10238,1,1]`, positions `[0,0,100]`, order `[A,B,C]`, total budget 10,240. They produce `[C,B,A]`, query lengths `[1,1,10238]`, and split `(2 decodes,1 prefill)`: fresh B is in the decode region. This is synthetic metadata, not proof that native admission produced those inputs.
2. `gdn-stale-target-reproduction.json` / script `reproduce-gdn-stale-target.py`: unchanged `_sync_slot_lifecycle`, `release_slot`, `require_row`, and `rebind_slot` from the active snapshot, using minimal host-only pool fields and bookkeeping helpers. File hashes, extracted AST hashes and original line ranges are recorded in the JSON. Command: `CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python -B /mnt/local_store/refusal-work-20260919/reproduce-gdn-stale-target.py`.

All four ownership assertions passed:

| Synthetic transition | Actual lifecycle result | Subsequent actual `require_row` |
| --- | --- | --- |
| A owns slot8/private row2; fresh B receives slot8 after an undelivered preemption | A and B both retain driver ownership of slot8; private row2 unchanged | Passes and returns A's old row2, including at B computed position1 |
| Same, but resumed B previously owned slot11/private row3 | Releases B's row3; retains A's row2 at new slot8 | Passes and returns A's old row2 |
| Control: A's explicit preemption event is delivered before B | Releases row2 | Refuses missing slot8 |
| Control: A resumes while B remains scheduled at a positive position | A's resumed-ID release removes row2 before checks | B refuses missing slot8 |

This proves that an undelivered preemption plus target-slot reuse can evade the host row-presence check; it is not only an inference from code comments. Combined with the separate metadata reproduction, the individual fail-closed claims cannot rule out silent inheritance. **It still does not prove a complete native scheduler/block-allocation history, numerical state contamination, or the historical production cause.** Target-slot reassignment and A remaining unscheduled are explicit synthetic assumptions. Device map flushing, graph execution and recurrent kernels were not executed.

Root additionally scanned completed clean production step 8: `step8-fresh-token-trace.json` records 35,076 frames, two zero-token frames, zero preemptions/resumptions and zero fresh one-token lanes. This confirms zero-token frames are actually captured, and shows this clean production step did not exercise the proposed combination. Root retained `inspect-fresh-token-trace.py` for an eventual refusal trace.
