# Native GDN scheduler reachability — CPU audit, 2026-09-19

**Result:** an ordinary native asynchronous scheduler can emit **zero model tokens together with preemption**, including with the exact production scheduling and cache geometry. The combined proposed silent-inheritance history is nevertheless blocked by FCFS admission and a single-tail-preemption invariant under the production assumptions below. This is a scoped conclusion about that composed path, not a declaration that the generic lifecycle or one-token classification defects are harmless, and not a retrospective identification of the historical cause.

No source/cache changes, GPU work, production changes or §6 work. Only external CPU fixtures/reports were written. Existing component evidence in `gdn-lifecycle-causal-audit.md` and the metadata/stale-target reproductions was read first.

## Native configuration and exact reproduction

The historical run explicitly logged **“Asynchronous scheduling is enabled”** twice: `/mnt/local_storage/isoexec-sm90-prod/isoexec-arch-diag-20260918T162615Z/logs/infra-260918_163033.log:17` and `:922`. Installed `vllm/config/vllm.py:942–986` defaults compatible generation executors to async. Its `max_concurrent_batches` property (`:495–505`) chooses two batches for async PP=1. `v1/engine/core.py:484–573` schedules the next batch before consuming the oldest output when filling that two-batch queue. The fixture follows that queue order.

Fixture: `/mnt/local_store/refusal-work-20260919/reproduce-gdn-production-zero-preemption.py`, sharing construction/output helpers with `reproduce-native-gdn-schedule.py`. Result: `gdn-production-zero-preemption.json`; stdout: corresponding `.log`; native source SHA receipts: `gdn-native-scheduler-source-receipt.json`.

It imports and executes the installed **AsyncScheduler, Request, KVCacheManager, KVCacheCoordinatorNoPrefixCache and BlockPool**, including real request admission, block allocation, preemption, output processing and resumption. It does not assign final block IDs or slot ownership. Lightweight configuration/unused multimodal/structured-output objects replace unavailable model loading; model outputs are synthetic successful CPU token IDs. No GPU runner or recurrent numerical kernel executes.

Geometry matches `step8-engine-config-receipt.json`: 244,093 blocks; three Mamba groups with block size 10,240, mode `none`; one full-attention group with block size 16; prefix cache off; FCFS; max model/batch tokens 10,240; max sequences 512. Each cache group uses one representative layer because the host allocator allocates by group, not layer count. Sampling limit is 8,192 tokens. Synthetic prompt lengths are 17; outputs never emit EOS, so requests stop at the token limit. These are adversarial synthetic arrivals, not recovered production requests.

- Frame 0: admit 473 requests F0…F472.
- Frame 7,872: admit tail request A.
- Frame 8,191: all 474 requests execute one token; the shared free pool is empty. Each F is at computed position 8,208 after scheduling; A is at position 336.
- Frame **8,192**: Fs are skipped because their final outputs are pending. A needs one additional attention block; native FCFS preempts A itself. Output has **0 tokens, preempted={A}**, releasing 24 native blocks. A's old first-group Mamba slot is 235082. Processing the previous queued output then finishes all 473 Fs.
- Frame **8,193**: A is first in waiting and resumes at position zero with **337 tokens**. Native allocation returns first-group slot235082. Output carries **resumed={A}** and 473 finished IDs. The existing nonempty lifecycle driver releases A's prior ownership before its fresh prefill resets state. No other request can inherit that stale mapping first.

The exact-geometry fixture completed 8,197 scheduler frames in ~73 CPU seconds. It asserts a zero-token preemption and next-frame resumption. Command:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 VLLM_LOGGING_LEVEL=ERROR /mnt/local_store/isoexec-build-clean/envs/core/bin/python -B /mnt/local_store/refusal-work-20260919/reproduce-gdn-production-zero-preemption.py
```

A separate deterministic search (`search-gdn-native-history.py`, result `gdn-native-history-search.json`) ran **1,200 seeds / 205,320 native frames**, using reduced model/budget32, block size2, up to16 sequences and13–160 blocks. It found **10,494 preemption frames and134 zero-token preemption frames**. Every zero-token preemption affected exactly one request; every retained running request was a terminal async wait. There were **0 multiple-preemption zero-token frames and0 retained nonterminal requests**. This supports the invariant below but is not exhaustive proof. Reduced-cache search is explicitly separate from the exact-geometry fixture.

## Why the proposed composition is blocked under these settings

Assumptions: initially consistent ownership; **FCFS, pure text, PP=1, no speculative decoding/lookahead, no streaming/partial-input/structured-output/remote-KV/LoRA bypasses, no encoder constraints, prefix cache off, Mamba mode `none`, long-prefill threshold0**, positive tokenized prompts, and ordinary async output processing. The geometry has exactly one growing full-attention group and three single-block Mamba groups within the maximum model length. This reasoning does not cover scheduler reset/forced control operations or device-memory corruption.

1. **Only the running tail can remain mid-prefill.** New/resumed admissions append to `running`; with no prefill threshold, alignment or encoder restriction, an incomplete prefill takes all remaining token budget. Therefore no later request can be appended after it until it completes that prefill. Running requests are processed before new admissions. See installed `v1/core/sched/scheduler.py:427–444,741–757,885–907,1059–1083`. Thus a non-tail running request is past prefill and needs at most one new token under normal PP=1/no-spec async accounting (`async_scheduler.py:19–41`).
2. **A non-tail decode cannot produce a zero-token preemption frame.** Its next token needs at most one new attention block; Mamba groups stay in their existing single block. If allocation fails, FCFS pops the tail. With uncached independent blocks, that tail releases at least three Mamba blocks plus one attention block. Retrying the earlier decode therefore succeeds, making total scheduled tokens positive. Allocation/retry: `scheduler.py:483–530`; group allocation/free: `kv_cache_coordinator.py:211–272`; no-align Mamba allocation: `single_type_kv_cache_manager.py:1073–1087,1121–1132`. Earlier scheduled work cannot be removed by FCFS tail eviction here, unlike priority policy.
3. Consequently, **zero-token preemption can only be the sole eligible tail preempting itself**, while every preceding request is skipped for terminal async/model-length completion. Those preceding requests do not produce a continuing decode that could consume the next admission budget. The latest pending output is processed by the two-batch queue before the next admission; it finishes these terminal requests. The exact fixture verifies this transition without modifying final ownership.
4. The sole preempted request is prepended to waiting (`scheduler.py:1033–1054`), and waiting admission is disabled in the preempting iteration (`:576`). At the next admission it precedes ordinary new requests; inability to allocate it stops admission (`:834–842`). Its eventual resumed-ID event releases the sole stale private owner before any other scheduled request runs (`IsoExec-production/isoexec/runtimes/vllm/gdn_engine_patch.py:701–719,785–827`). If that preempted request instead finishes from its pending output, the normal finished/absent-request cleanup releases it before reuse. There is no unscheduled stale peer available to supply the synthetic B-targets-A inheritance scenario.

A fresh one-token lane can still be misclassified by the independent metadata bug. Under healthy prior ownership it cannot acquire the proposed missed-preemption peer's stale row through this history; missing-row refusal remains the expected continuation outcome. The component reproductions stay valid outside the narrowed native reachability argument.

## Limits

The fixture establishes scheduler/allocator reachability and the cleanup ordering relevant to the proposed history. It does **not** exercise worker InputBatch reordering, private GDN maps/device flush, CUDA graphs, numerical state contamination or historical step25 requests. Current installed source hashes document what was tested, not what historical processes loaded. Other independent state corruption or feature/configuration combinations remain outside this conclusion. No fixes or new production instrumentation were introduced.
