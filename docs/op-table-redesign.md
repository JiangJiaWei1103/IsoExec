# Private operation table

`isoexec.ops.table.OpTable` selects numerical implementations during model setup.
The unified model composes `isoexec.nn` components; its constructors and forward
methods neither receive nor index a table.

```text
model composition → isoexec.nn components → ops.table.OpTable → family resolver
forward           → component's retained BoundOp.fn
validation        → component's retained BoundOp metadata
```

A table belongs to one build and captures its architecture and execution mode.
`place(model, placement, op_table=table)` supplies that context to every component.
The default is production selection. CPU/reference execution must explicitly use
`OpTable(mode="reference")`; an unsupported production request fails instead of
silently substituting reference arithmetic.

Missing providers, failed required installations and unsupported kernel inputs
are errors. Reference recipes remain explicit test oracles. A selected provider
may still use qualified shape-specific kernels, storage copies or collective
transports within its declared numerical contract; those are part of the
production implementation, not alternate table defaults.

`table.bind(op, site=..., inputs=..., convention=..., facts=...)` delegates to the
operation family. It returns the immutable `core.bindings.BoundOp` holding the
callable, operation ID, implementation ID and version, provider, numerical inputs
and explicit ownership of fused operations. Bindings remain per component site;
two sites may legitimately select different settings for the same operation ID.
The table is a setup service, not a whole-model map of resolved callables.

Family resolvers own selection rules, validated factory arguments and supported
configurations. The family definitions used for discovery describe available
implementations; they are not proof of what a model executes. Model validation
walks the bindings retained by the constructed components.

Placement supplies communication groups and layout. Engine adapters supply cache
and recurrent-state interfaces through component attachment methods. These resources
remain owned by their runtime. A table does not allocate engine state or replace
placement. Engine attachment must finish before the model's execution state is
validated, and any subsequent change to a binding requires revalidation.

Qualified fused implementations carry explicit ownership in `BoundOp.owns`.
Callable attributes are not a second source of implementation identity. Execution
checks retain logical site identities and compare versioned numerical identities;
see [execution validation](contract-redesign.md).

The flat `op_id -> OpBinding` table survives only in `isoexec/tests/incumbent/`.
It supports an independent model interpreter used for numerical parity tests.
Production must not import that oracle or its binding adapters. Its existence is
test evidence, not another supported production binding path.
