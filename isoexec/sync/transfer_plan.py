"""Immutable transfer decisions; codecs do not define sharding policy."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

from isoexec.model.v2.ownership import PlacementEmissionPlan
from isoexec.runtimes.parallel import LocalSpec
from isoexec.schema import Placement


@dataclass(frozen=True)
class TensorTransfer:
    emission: PlacementEmissionPlan
    source: LocalSpec
    destination: LocalSpec
    action: Literal["reuse_local", "slice_local", "gather_tensor_axis", "gather_expert_axis"]

    @property
    def canonical_name(self) -> str:
        return self.emission.canonical_name


@dataclass(frozen=True)
class TransferPlan:
    """This destination's exact LocalSpec projection and collective actions.

    Physical process routing belongs to the native transport/participant manifest.
    A full logical tensor is an explicit qualified fallback; this plan does not
    claim efficient cross-EP point-to-point resharding that is not implemented.
    """

    tensors: tuple[TensorTransfer, ...]


def tensor_transfer_plan(
    records: Iterable[PlacementEmissionPlan],
    source: Mapping[str, LocalSpec],
    destination: Mapping[str, LocalSpec],
    src: Placement,
    dst: Placement,
    matched: Mapping[bool, bool],
) -> TransferPlan:
    entries = []
    for record in records:
        name = record.canonical_name
        current, target = source[name], destination[name]
        expert = current.expert_id is not None
        axis, destination_axis = (src.etp, dst.etp) if expert else (src.tp, dst.tp)
        same = (
            matched[expert]
            and current.tp == target.tp
            and axis.rank == destination_axis.rank
            and current.dim == target.dim
            and current.ranges == target.ranges
        )
        if expert and src.ep.size > 1:
            action: Literal["reuse_local", "slice_local", "gather_tensor_axis", "gather_expert_axis"] = (
                "gather_expert_axis"
            )
        elif not current.sharded:
            action = "slice_local"
        elif same:
            action = "reuse_local"
        else:
            action = "gather_tensor_axis"
        entries.append(TensorTransfer(record, current, target, action))
    return TransferPlan(tuple(entries))


__all__ = [
    "TensorTransfer",
    "TransferPlan",
    "tensor_transfer_plan",
]
