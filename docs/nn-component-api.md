# `isoexec.nn` component setup

A unified model constructs `Attention`, `GDN`, `LatentAttention`, `MoE`, `MLP`,
`RMSNorm`, `Embedding`, `LMHead` and `DecoderBlock` as ordinary modules. Constructors
register global tensor shapes on meta; forward calls the numerical bindings held
by the components.

A component declares tensor axes, engine state requirements and effective model
configuration. `inventory(model)` derives the tensor and state inventory from the
constructed tree. `place(model, placement)` applies placement once and creates a
private production `ops.table.OpTable`; an internal caller can supply an existing
per-build table with `op_table=`.

Placement calls `Component.apply_placement(placement, site=..., op_table=...)`.
The component derives local activation geometry, resolves operations through the
table, and constructs placement-dependent communication seams. Bindings live in
`OpSlots` as immutable `core.bindings.BoundOp` values. Forward uses their retained
callables directly, without table lookup in the token execution path.

Engine-managed attention and recurrent-state operations remain unresolved until
the adapter calls `attach_core`. Fused ownership is explicit in the attached
binding. Adapters must finish required attachments before checks admit the model.
Optional stages absent from an architecture and required unbound stages have
different meanings; a missing required stage must fail setup.

`resolved_ops(model)` reports retained bindings, and `verify_placed(model)` reports
unresolved slots. Checks derive execution records from those bindings and compare
their numerical identity. Inventory and inspection skip unexecuted subtrees for
execution evidence while retaining their loaded and synchronized parameters.

Reference tests explicitly pass `OpTable(mode="reference")` to placement. Production
selection does not fall back to reference arithmetic. An independent flat-table
model interpreter remains under `tests/incumbent/` for forward/backward parity.
Production components import no test oracle or runtime implementation.

The dependency direction is `models/runtimes → nn → ops → core/schema`. Operation
families receive tensors and explicit setup inputs; cache pools, process groups
and runtime objects are supplied through their appropriate component interfaces.
See [private operation table](op-table-redesign.md) and
[execution validation](contract-redesign.md) for selection and comparison details.
