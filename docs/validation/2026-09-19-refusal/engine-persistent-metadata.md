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

Nine CPU tests cover explicit metadata access, snapshot durability, JSON
serialization, absence without lazy initialization, and evidence preservation
under inventory and disk errors. The complete refusal CPU suite passes 95 tests.
A synthetic collection-plus-JSON check measured 0.584 ms for 64 graph entries
and 5.478 ms for 1,000, before adding the retained request-map field. These are
not real engine or disk timings. Actual tiny-engine integration remains pending.

External evidence and the planned tiny validation are under
`/mnt/local_store/refusal-work-20260919/worker-inventory-candidate/`.
