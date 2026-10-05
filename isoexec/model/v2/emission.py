"""Parameter emission identity without choosing distributed ownership policy."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isoexec.schema import ShardError
from isoexec.sync.native_weight_sync import emits_under_ties, tie_owner

if TYPE_CHECKING:
    from .prepare import PreparedStage


def emitted_parameter_names(prepared: PreparedStage) -> tuple[str, ...]:
    """Name held parameters this host owns under existing tie declarations.

    Names describe emission ownership, not an implemented weight transport or a
    synchronized weight version. Generic cross-stage parameters need the later
    ownership protocol; a tie already declares its single emitting local FQN.
    """
    ties = prepared.preparation.metadata.inventory.ties
    synchronized = getattr(prepared, "synchronization", None) is not None
    unsupported = tuple((name, stages) for name, stages in prepared.module.plan.cross_stage_parameters
                        if tie_owner(name, ties) is None and not synchronized)
    if unsupported:
        details = "; ".join(f"canonical parameter {name!r} is held by PP stages {stages}"
                            for name, stages in unsupported)
        raise ShardError(f"{details}, but no Phase 5 emission owner exists. "
                         "Cross-stage canonical emission ownership requires Phase 6")
    if synchronized:
        owned = {record.canonical_name for record in prepared.module.plan.emission_plans
                 if record.kind == "parameter" and record.emitter_stage == prepared.placement.pp.rank}
        return tuple(sorted({binding.canonical_name for binding in prepared.bindings
                             if binding.kind == "parameter" and binding.canonical_name in owned}))
    return tuple(sorted({binding.canonical_name for binding in prepared.bindings
                         if binding.kind == "parameter" and emits_under_ties(binding.local_name, ties)}))


__all__ = ["emitted_parameter_names"]
