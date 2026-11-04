"""Topology-independent tensor identity and placement-specific byte emitters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal


if TYPE_CHECKING:
    pass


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

    def local_names(self, stage: int) -> tuple[str, ...]:
        return next((names for index, names in self.aliases_by_stage if index == stage), ())


__all__ = ["CanonicalTensorOwnership", "PlacementEmissionPlan"]
