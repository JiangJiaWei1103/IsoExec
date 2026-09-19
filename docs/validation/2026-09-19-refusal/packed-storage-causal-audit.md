# Packed storage causal audit

Read-only review of the frozen production snapshot while run `avoueh70` was active. No source/cache changes or GPU work.

No concrete packed-buffer address blind spot was found in the active production path. Persistent expert and projection packs are the named logical parameters' storage, rather than independent transformed-weight caches. While that alias invariant holds, moving the packed base necessarily moves at least its first logical parameter, so the existing cross-step logical pointer comparison detects it. A buffer-only replacement that leaves logical parameters behind is covered separately by each pack's stored original pointer and storage size checks. Sync refresh also refuses movement or allocation instead of silently replacing a graph-bound buffer.

Exact evidence in the production snapshot:

- `/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/ops/moe/packed_experts.py:156`: registers the packed buffer and records its original `buf_ptr` and `buf_bytes`; `:177` retrieves the owning module's registered buffer.
- `/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/ops/moe/packed_experts.py:504`: copies each expert parameter into its packed slice and rebinds `p.data` to that slice. The first slice starts at the packed base.
- `/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/ops/moe/packed_experts.py:281`: full checks validate the buffer's original pointer/size and each logical parameter's recorded pointer; `:295` retains the buffer check on the fast path.
- `/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/ops/moe/packed_experts.py:606`: the sync hook refreshes into the existing buffer and refuses pointer movement or any new packed allocation.
- `/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/ops/mm/packed_proj.py:185`: projection metadata records the registered buffer object, pointer, size and member slices.
- `/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/ops/mm/packed_proj.py:449`: constructs adjacent slices, copies and rebinds each projection parameter to its slice.
- `/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/ops/mm/packed_proj.py:286`: full checks validate buffer identity, pointer, size and logical parameter membership; `:299` retains the buffer check on the fast path.
- `/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/ops/mm/packed_proj.py:543`: the projection sync hook refuses pointer movement or new allocation.
- `/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/ops/moe/param_storage.py:232`: sync invokes all registered refresh hooks without suppressing their exceptions.
- `/mnt/local_storage/isoexec-build-clean/envs/core/lib/python3.12/site-packages/vllm/v1/worker/gpu_worker.py:192`: native wake restores saved buffers through `buffer.data.copy_`; it does not replace their tensor storage.
- `/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/refusal/weights.py:150`: boundary diagnostics independently compare each pack's current pointer/size against `buf_ptr`/`buf_bytes`.
- `/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/refusal/capture.py:195`: previous-step pointer metadata retains logical tensors and excludes physical aliases and constants. That exclusion does not establish a concrete gap for the persistent packed-weight path above.

Scope limits:

- Not every possible graph operand is an alias. `/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/common/moe/layer.py:174` falls back to per-forward `cat`/`stack` operations; `/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/common/gdn.py:104` similarly falls back to `packed_view`. These are recomputed operands, not independent persistent model-weight caches. The production receipts inspected earlier had all 40 executed MoE layers and all 40 projection sites packed; inactive MTP weights remained covered as logical tensors.
- RoPE tables are independent allocations. `/mnt/local_store/refusal-work-20260919/IsoExec-production/isoexec/ops/rope_sm90/integration.py:39` owns them in `_TableSet`; its `get` method creates a table only for a missing key. Constants have cross-step byte-hash comparison but not cross-step pointer comparison. No sleep/wake path that replaces these table entries was found.
- This review does not prove the integrity of CUDA graph internals, transient temporary buffers, runtime KV/GDN state, or metadata under arbitrary corruption. It establishes that the ordinary persistent packing and sleep/wake code does not provide a route for an unnoticed packed-base change while all logical pointers remain unchanged.
