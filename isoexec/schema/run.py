"""How a model is PLACED and RUN: the tensor/expert/pipeline/data parallel placement a host builds,
and the ``RunConfig`` that is the only input to a contract build besides the profile.

``Placement`` carries live process-group handles and is host-built -- never read out of
``torch.distributed`` globals -- while ``PlacementSpec`` is its serializable half, the one that
rides a ``RunConfig`` from the trainer to the engine by file.

Six axes, one side. ``tp``/``ep``/``dp`` were there from v1; M4 adds ``pp`` (so a pipeline stage's
``shard_meta`` can plan over its own rows rather than the whole table), ``etp`` (the UNIFIED
expert-tensor-parallel degree, which v1 re-derived from Megatron's ``tp*dp == ep*etp`` identity --
an identity that only holds at expert-DP == 1, so FSDP2 had to hand ``shard()`` a doctored
placement) and ``cp`` (the context-parallel axis: 1, or 2 on a trainer with a live group; any other
degree is REFUSED by name rather than silently planned as if cp were 1). ``side`` is the one field that changes what ``shard()`` computes: a
trainer splits a below-units axis finer than a unit and gathers the activation back, an engine
replicates the unit (design decision 1).

The invariants are enforced in ``__post_init__`` rather than by a validator someone must remember
to call: a Placement that exists is a Placement that is expressible.

Import-time rule (lint L2): stdlib only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: The two sides of the composition. A trainer holds gradients; an engine does not.
SIDES = ("trainer", "engine")

#: The leaf dtypes the pik fixed tree admits on the wire.
LEAF_DTYPES = ("bf16", "fp32")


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
    """The live placement of a model on this rank.

    ``leaves``/``leaf_dtype`` carry the leaf-tree all-reduce plan but do not own it: both stay
    pinned constants on ``collectives.tree_all_reduce``. ``host_groups`` is whatever handle
    collection the host wants to keep next to the axes (a ``DeviceMesh``, mcore's
    ``ProcessGroupCollection``); nothing in ``runtimes/`` reads it -- the axes carry the groups the
    collectives need.

    The refusals, all by construction:

    * ``side`` is one of :data:`SIDES`;
    * ``cp.size`` is 1, or 2 on the TRAINER with a live group -- context parallelism is a layout of the
      token stream (``ops/collectives/cp_gather.py``: every CP rank runs the unchanged full-sequence
      attention on the gathered q/k/v and keeps its own rows, so the forward is the CP=1 forward by
      construction). Degree 2 only, because the gather's adjoint SUM is order-free only for two
      contributors; an engine never sees it;
    * ``etp.size == tp.size`` at ``ep.size == 1`` and ``etp.size == 1`` at ``ep.size > 1`` -- the
      2-D expert grid (expert-MODEL and expert-TENSOR parallel together) needs a handle for the
      pair, and a row would have to reach every ETP rank holding a slice of its expert;
    * when ``etp.size == tp.size`` the two axes ARE the same axis, so the rank and the group must
      agree; a mismatch means the host built one of them from the wrong global.
    """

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
    #: Megatron-style SEQUENCE parallelism on the TP axis (trainer only): between layers each TP
    #: rank holds its equal, rank-ordered chunk of the packed token stream; module inputs are
    #: gathered and row-parallel outputs are reduce-scattered with the same fixed tree the SP-off
    #: all-reduce evaluates, so the forward is bitwise the SP-off forward. A LAYOUT of the live
    #: placement, not part of the serialized ``PlacementSpec``: it changes no destination shape and
    #: no value either side computes.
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
        # ``leaves`` is checked (power of two, divisible by tp) by ``parallel.validate_placement``,
        # against the composition's own pins -- a leaf count is only wrong relative to what the
        # bindings were built for, and this dataclass has no bindings.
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
        if self.sp and (self.side != "trainer" or self.tp.size < 2):
            raise ValueError(
                f"Placement.sp=True needs side='trainer' and tp.size >= 2 (got side={self.side!r}, "
                f"tp.size={self.tp.size}): sequence parallelism shards the residual stream over the TP group, "
                "and an engine never sees it"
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
    """The serializable half of a ``Placement`` (no handles).

    ``side`` and ``etp`` are keyword-required WITHOUT defaults on purpose: both decide how expert
    and below-units tensors are laid out, and a default silently reshards a destination the sync is
    about to write into. PP and CP are not carried: PP does not change any rank's local shapes (it
    selects which rows a stage holds, which ``StageRows`` says) and CP is refused.
    """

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


__all__ = ["Axis", "LEAF_DTYPES", "Placement", "PlacementSpec", "RunConfig", "SIDES"]
