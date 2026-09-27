# Execution validation

IsoExec compares the numerical implementations actually bound by the trainer and
rollout model trees. The implementation catalog describes available recipes;
`BoundOp` values retained by components describe what executes.

An execution record is derived from a binding and its component site. It carries
operation and implementation identity, recipe version, declared numerical inputs
and fused ownership. The canonical execution view is keyed by operation and site,
so two sites can select different supported settings without being collapsed into
one global operation entry.

Unqualified recipe changes rotate the numerical identity. Qualified twin classes
compare equivalent fused and unfused implementations through an identity that
includes the class's implementation/version membership. A binding whose version
contradicts the registry is rejected. Dependency fingerprints do not substitute
for numerical recipe identity.

Whole-model peers must report complete matching execution. Different sets of
operations never authorize comparison of only their intersection. Pipeline stages
aggregate their actual records, precision and component sites over the live PP
group. Validation checks group size/rank, stage participation and the union of
executed sites against the snapshot captured before pipeline pruning. The
handshake compares the resulting whole-model views. Local engagement checks
continue to describe the operations actually reached by the local stage.

Runtime attachment precedes production admission: required attention/GDN state
bindings must be supplied and effective choices finalized before comparison.
Changing a binding requires rebuilding and validating execution state. Updating
cache contents alone does not change implementation identity.

The test-only flat-table oracle adapts its bindings into records through
`tests/incumbent/checks.py`. Production checks do not accept legacy table objects
or import test implementations. Numerical parity tests remain necessary: agreement
between metadata records cannot prove forward or backward equivalence.
