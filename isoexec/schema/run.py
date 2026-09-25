"""Describe runtime placements, parallel groups, and execution settings."""

from __future__ import annotations

from dataclasses import dataclass, field

#: The two sides of the composition. A trainer holds gradients; an engine does not.
SIDES = ("trainer", "engine")

#: The leaf dtypes the pik fixed tree admits on the wire.
LEAF_DTYPES = ("bf16", "fp32")


class ShardError(ValueError):
    """A Placement / ShardAxis / checkpoint combination shard() refuses.

    It lives beside the types its refusals are about rather than in the host that raises most of
    them, because the placement-derived collectives in ``ops/collectives/`` refuse the same way and
    ``ops -> runtimes`` is not an edge this tree has. One refusal type means a caller that wraps
    ``shard()`` still catches a factory that will not wire the tree it was handed.
    """


@dataclass(frozen=True)
class Axis:
    """One parallel axis on this rank: its size, this rank's position in it, and the host's
    process-group handle (opaque here -- ``schema`` imports no torch)."""

    size: int
    rank: int
    group: "object | None" = None

    def __post_init__(self) -> None:
        if not isinstance(self.size, int) or self.size < 1:
            raise ValueError(f"Axis.size must be an int >= 1, got {self.size!r}")
        if not isinstance(self.rank, int) or not (0 <= self.rank < self.size):
            raise ValueError(f"Axis.rank={self.rank!r} out of range for size={self.size}")


@dataclass(frozen=True)
class Placement:
    """The live placement of a model on this rank."""

    tp: Axis
    ep: Axis
    dp: Axis
    pp: Axis
    etp: Axis
    cp: Axis
    side: str
    leaves: int
    leaf_dtype: str = "bf16"
    host_groups: "object | None" = None
    #: SP partitions the TP residual stream by tokens without changing weight-shard shapes.
    sp: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.sp, bool):
            raise ValueError(f"Placement.sp must be a bool, got {self.sp!r}")
        for name in ("tp", "ep", "dp", "pp", "etp", "cp"):
            if not isinstance(getattr(self, name), Axis):
                raise ValueError(f"Placement.{name} must be an Axis, got {type(getattr(self, name)).__name__}")
        if self.side not in SIDES:
            raise ValueError(f"Placement.side must be one of {list(SIDES)}, got {self.side!r}")
        if self.leaf_dtype not in LEAF_DTYPES:
            raise ValueError(f"Placement.leaf_dtype must be one of {list(LEAF_DTYPES)}, got {self.leaf_dtype!r}")
        # Validate leaf counts against operator pins during placement validation.
        if not isinstance(self.leaves, int) or self.leaves < 1:
            raise ValueError(f"Placement.leaves must be an int >= 1, got {self.leaves!r}")
        if self.cp.size not in (1, 2):
            raise ValueError(
                f"Placement.cp.size={self.cp.size}: context parallelism is admitted at degree 2 only (the "
                "attention gather's adjoint SUM is order-free only for two contributors); refusing rather "
                "than planning as if cp were 1"
            )
        if self.cp.size == 2 and (self.side != "trainer" or self.cp.group is None):
            raise ValueError(
                f"Placement.cp.size=2 needs side='trainer' and a live CP group (got side={self.side!r}, "
                f"group={self.cp.group!r}): context parallelism is a trainer layout of the token stream, and "
                "its attention gather communicates on that group"
            )
        if self.sp and self.tp.size < 2:
            raise ValueError(
                f"Placement.sp=True needs tp.size >= 2 (got side={self.side!r}, "
                f"tp.size={self.tp.size}): sequence parallelism shards the residual stream over the TP group, "
                "not an independent rank axis"
            )
        want_etp = self.tp.size if self.ep.size == 1 else 1
        if self.etp.size != want_etp:
            raise ValueError(
                f"Placement.etp.size={self.etp.size} but ep.size={self.ep.size} and tp.size={self.tp.size} "
                f"require etp.size={want_etp}: at EP=1 every rank tensor-shards every expert over the TP "
                "group; at EP>1 the expert-MODEL and expert-TENSOR grids together are a 2-D grid Placement "
                "carries no handle for"
            )
        if self.etp.size == self.tp.size and self.etp.size > 1:
            if self.etp.rank != self.tp.rank or self.etp.group is not self.tp.group:
                raise ValueError(
                    f"Placement.etp is the TP axis at etp.size == tp.size == {self.tp.size}, but carries "
                    f"rank={self.etp.rank}/group={self.etp.group!r} against tp rank={self.tp.rank}/"
                    f"group={self.tp.group!r}"
                )


@dataclass(frozen=True)
class PlacementSpec:
    """The serializable half of a `Placement` (no handles)."""

    tp: int
    ep: int
    dp: int
    leaves: int
    leaf_dtype: str = "bf16"
    side: str = field(kw_only=True)
    etp: int = field(kw_only=True)

    def __post_init__(self) -> None:
        if self.side not in SIDES:
            raise ValueError(f"PlacementSpec.side must be one of {list(SIDES)}, got {self.side!r}")
        for name in ("tp", "ep", "dp", "etp"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"PlacementSpec.{name} must be an int >= 1, got {getattr(self, name)!r}")
        if self.leaf_dtype not in LEAF_DTYPES:
            raise ValueError(f"PlacementSpec.leaf_dtype must be one of {list(LEAF_DTYPES)}, got {self.leaf_dtype!r}")
        want_etp = self.tp if self.ep == 1 else 1
        if self.etp != want_etp:
            raise ValueError(f"PlacementSpec.etp={self.etp} but ep={self.ep} and tp={self.tp} require etp={want_etp}")


@dataclass(frozen=True)
class RunConfig:
    """THE only input to ``build_contract`` besides the profile; delivered to both sides by file.
    It replaces the ``ISOEXEC_*`` env-flag surface."""

    profile_variant: str
    precision_variant: str  # key into the profile's published precision_variants
    host: str
    placement: PlacementSpec  # serializable; NOT live handles
    backward_tier: str  # uncontracted; logged
    capture_regime: str  # deployment digest input
    score_temperature: float = 1.0

    def __post_init__(self) -> None:
        import math

        if not math.isfinite(self.score_temperature) or self.score_temperature <= 0:
            raise ValueError("score_temperature must be finite and positive")


__all__ = ["Axis", "LEAF_DTYPES", "Placement", "PlacementSpec", "RunConfig", "SIDES", "ShardError"]
