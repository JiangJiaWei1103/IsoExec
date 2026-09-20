# Engine metadata retained across steps

The existing post-sync and pre-sleep weight receipts now include a small host
metadata inventory. The persistent-state journal retains these fields without
archiving clean historical scheduler traces. Collection adds no device-value
reads, graph calls, per-decode callbacks or RPCs.

The inventory records the outer CUDA graph wrappers, graph pools and entries,
capture-time positional input addresses, selected static tensor pointers and
geometry, attention KV buffers, block-table and zeroer metadata, and the worker's
request-to-row map. It also records the already loaded cuBLASLt provider's
admissions, counters, extension path and native pinned-algorithm count. The
observer never imports or initializes that provider. Python provider counters
exclude calls performed inside captured graph replay.

The request map is retained as values and a hash so an old request/row association
can be identified after its clean trace rotates. Each inventory owns its metadata
snapshot and reports collection time. If collection fails, the completed weight
and trace evidence is saved with the inventory error before that original error
propagates. A secondary persistence failure cannot replace the inventory error.

This is not a complete engine-state snapshot. It excludes the EngineCore
scheduler's free-block queue ordering, private IsoExec GDN/conv arena identities
and ownership maps, numerical KV/GDN state, graph node bindings, native workspace
and stream identities, and native algorithm keys. Those gaps are explicit in
every receipt. Engine sleep discards numerical KV/GDN state before the trainer's
contract gate; gate-time dumps cannot recover earlier recycled state.

Ten CPU tests cover explicit metadata access, snapshot durability, JSON
serialization, absence without lazy initialization, and evidence preservation
under inventory and disk errors. The complete refusal CPU suite passes 96 tests.
A synthetic collection-plus-JSON check measured 0.584 ms for 64 graph entries
and 5.478 ms for 1,000, before adding the retained request-map field. These are
not real engine or disk timings. The real tiny-engine validation results follow below.

External evidence and the planned tiny validation are under
`/mnt/local_store/refusal-work-20260919/worker-inventory-candidate/`.

The first real hybrid tiny run (`tiny-worker-inventory-v1`) exposed a metadata
schema error: the installed runner binds recurrent KV entries as lists of
state tensors, despite its flat tensor type annotation. The inventory attempted
`data_ptr()` on a list and stopped at the first post-sync boundary before
generation. Its failure path preserved the base receipt, including 327 resident
and 209 source hashes, empty sync/physical mismatch sets, and the original error.
All test workers exited. This was a new diagnostic error, not evidence of the
historical numerical mismatch.

The inventory now recursively handles explicit list/tuple KV groups, retaining
their grouping and the unchanged flat tensor metadata representation. It still
reads no device values. A hybrid attention/conv/recurrent regression fails on
the original implementation and passes after the fix; snapshot durability is
also checked. A fresh tiny rerun with an independent copy of the quiescent
warm cache will validate the correction end to end.

The corrected `tiny-worker-inventory-v2` completed one real graph-enabled
SkyRL/Megatron/vLLM PPO step with exit 0: four requests, 12 scheduler iterations,
clean engine/trainer scoring and all three optimizer phases, and 66 changed
weight tensors. Both inventory boundaries succeeded, each serializing to
11,454 bytes, with five graph entries, four hybrid KV groups and 31 pinned
provider algorithms. Collection took 0.281 ms post-sync and 0.475 ms pre-sleep.
Both request maps were empty, as observed at those boundaries. These are tiny
model observations, not full production timings or multi-step lifecycle proof.

The same real inventory exposed an environment-forwarding omission: the engine
loaded its MM helper from `/home/ray/.cache/isoexec_mm_cublaslt/` even though the
launcher supplied a private `ISOEXEC_MM_CUBLASLT_CACHE`. That setting exists only
in the side-local flag catalog, so the registered-flag forwarding loop skipped
it. The explicit runtime cache allowlist now includes the key, with a regression
assertion in the existing environment-resolution test. Other kernel cache paths
were private in the completed tiny receipt. No helper source or numerical kernel
changed. This does not establish that shared-cache activity caused the historical
mismatch. A fresh warm tiny run will verify the actual loaded helper path.

Final `tiny-worker-inventory-v3`, frozen runtime commit `195c534`, passed the
complete real PPO test with exit 0 and all GPUs released. All reported logprob
gap statistics were zero, all three optimizer phases passed, 66 weight tensors
changed and gradient norm was finite (41.36926). Both real inventories and their
exact journal projections passed: four KV groups/seven tensor leaves, five
graph entries, 11,497 bytes per inventory and 0.288/0.354 ms collection time.
Graph/static/KV/block-table/zeroer metadata remained stable; only provider
counters changed. This is a single-step integration check, not a prolonged run.

The live worker's 12 checked cache settings were private. Its actual mapped MM
helper was under the run's `build/cublaslt`, with mapped and current inode equal
(82679898244), and the same binary SHA256 as the earlier helper. The saved
inventory independently recorded that private path. Evidence is under
`/mnt/local_store/refusal-work-20260919/tiny-worker-inventory-v3/`:
`runtime-inventory-validation.json`, `live-engine-cache-receipt.json`,
`refusal-integration-gate.json` and `gpu-release.json`. The earlier v1 schema
failure and v2 cache-isolation failure remain preserved as separate attempts.
