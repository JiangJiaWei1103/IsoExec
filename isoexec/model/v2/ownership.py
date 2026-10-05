"""Topology-independent tensor identity and placement-specific byte emitters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from isoexec.nn.inspect import Inventory
from isoexec.schema import ShardError
from isoexec.sync.native_weight_sync import tie_owner

if TYPE_CHECKING:
    from .partition import StagePlan


@dataclass(frozen=True)
class CanonicalTensorOwnership:
    """An authored logical owner; its identity does not depend on PP placement."""

    canonical_name: str
    kind: Literal["parameter", "buffer"]
    logical_owner: str
    aliases: tuple[str, ...] = ()
    # Inventory's owner="first" describes inferred Parameter registration.
    # A named TieDecl.owner is a separate, strict authored emission contract.
    explicit_owner: bool = False

    def __post_init__(self) -> None:
        members = (self.canonical_name, *self.aliases)
        if (
            not self.canonical_name
            or self.kind not in ("parameter", "buffer")
            or self.logical_owner not in members
            or len(members) != len(set(members))
            or type(self.explicit_owner) is not bool
        ):
            raise ValueError(f"{self.canonical_name!r}: invalid logical tensor ownership")


@dataclass(frozen=True)
class PlacementEmissionPlan:
    """One deployment's holders and emitter, referencing the authored identity."""

    tensor: CanonicalTensorOwnership
    consumer_stages: tuple[int, ...]
    emitter_stage: int
    emitter_local_name: str
    policy: Literal["declared_tie", "first_consumer"]
    aliases_by_stage: tuple[tuple[int, tuple[str, ...]], ...]

    def __post_init__(self) -> None:
        stages = self.consumer_stages
        if (
            self.policy not in ("declared_tie", "first_consumer")
            or not stages
            or stages != tuple(sorted(set(stages)))
            or any(stage < 0 for stage in stages)
            or self.emitter_stage not in stages
            or tuple(index for index, _ in self.aliases_by_stage) != stages
            or any(not names or len(names) != len(set(names)) for _, names in self.aliases_by_stage)
            or self.emitter_local_name not in self.local_names(self.emitter_stage)
        ):
            raise ValueError(f"{self.canonical_name!r}: invalid placement emission plan")

    @property
    def canonical_name(self) -> str:
        return self.tensor.canonical_name

    @property
    def kind(self) -> Literal["parameter", "buffer"]:
        return self.tensor.kind

    @property
    def owner_stage(self) -> int:
        """Compatibility spelling for the physical emitter, never logical identity."""
        return self.emitter_stage

    @property
    def owner_local_name(self) -> str:
        return self.emitter_local_name

    def local_names(self, stage: int) -> tuple[str, ...]:
        return next((names for index, names in self.aliases_by_stage if index == stage), ())


# Keep the previous internal type spelling while making its placement role explicit.
TensorOwnership = PlacementEmissionPlan


def canonical_tensor_ownership(inventory: Inventory) -> tuple[CanonicalTensorOwnership, ...]:
    records = []
    for name in sorted((*inventory.tensors, *inventory.buffers)):
        kind: Literal["parameter", "buffer"] = "parameter" if name in inventory.tensors else "buffer"
        tied = next((tie for tie in inventory.ties if tie.logical == name), None) if kind == "parameter" else None
        aliases = () if tied is None else tuple(alias for alias in tied.aliases if alias != name)
        owner = tie_owner(name, inventory.ties) if tied is not None else name
        records.append(CanonicalTensorOwnership(name, kind, owner or name, aliases,
                                               explicit_owner=tied is not None and tied.owner != "first"))
    return tuple(records)


def placement_emission_plan(
    logical: Sequence[CanonicalTensorOwnership],
    tensor_stages: Mapping[str, tuple[int, ...]],
    stages: Sequence[StagePlan],
) -> tuple[PlacementEmissionPlan, ...]:
    """Choose physical emitters after partition, without changing logical owners."""
    records = []
    for tensor in logical:
        name, kind = tensor.canonical_name, tensor.kind
        consumers = tensor_stages.get(name, ())
        if not consumers:
            continue  # Checkpoint-only logical identities remain in the global inventory.
        aliases = tuple(
            (
                index,
                tuple(
                    binding.local_name
                    for binding in stages[index].tensors
                    if binding.canonical_name == name and binding.kind == kind
                ),
            )
            for index in consumers
        )
        if any(not names for _, names in aliases):
            raise ValueError(f"{name}: canonical tensor has a consumer without a local binding")
        candidates = tuple(index for index, names in aliases if tensor.logical_owner in names)
        if tensor.explicit_owner and len(candidates) != 1:
            raise ShardError(
                f"{name}: explicit TieDecl.owner {tensor.logical_owner!r} must be held by exactly one consumer "
                f"stage; matched stages={candidates}, consumer stages={consumers}, local aliases={aliases}. "
                "Declare an owner FQN held by exactly one stage, or use owner='first' for inferred alias emission"
            )
        if tensor.explicit_owner or (tensor.aliases and len(candidates) == 1):
            emitter, local, policy = candidates[0], tensor.logical_owner, "declared_tie"
        else:
            emitter, names = aliases[0]
            local, policy = names[0], "first_consumer"
        records.append(PlacementEmissionPlan(tensor, consumers, emitter, local, policy, aliases))
    return tuple(records)


def tensor_ownership(
    inventory: Inventory, tensor_stages: Mapping[str, tuple[int, ...]], stages: Sequence[StagePlan]
) -> tuple[PlacementEmissionPlan, ...]:
    """Compatibility projection of physical emission facts."""
    return placement_emission_plan(canonical_tensor_ownership(inventory), tensor_stages, stages)


__all__ = [
    "CanonicalTensorOwnership",
    "PlacementEmissionPlan",
    "TensorOwnership",
    "canonical_tensor_ownership",
    "placement_emission_plan",
    "tensor_ownership",
]
