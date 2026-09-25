"""Plan, shard, load, and bind models using a shared placement transform."""

from __future__ import annotations

import dataclasses
import inspect
import os
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

import torch
import torch.nn as nn

from ..common import GDN, Attention, MoE, OpBinding, OpTable, Stack
from ..core.bindings import ALL_GATHER, CP_GATHER, TP_COPY
from ..common.linear import ROW_PARALLEL, TREE_ALL_REDUCE
from ..common.vocabulary import LogicalTensor, sub_tensor_table
from ..models.qwen3_5_35b_a3b.weights import (
    HF_DIALECT_NAME,
    ONES_TO_ZERO_CENTERED,
    hf_dialect_map,
    hf_key_to_logical,
    hf_value_transforms,
)
from ..ops.collectives.tp_bytes import make_vocab_parallel_embed
from ..ops.collectives.tp_tree import (
    make_row_parallel,
    make_row_parallel_partial,
    make_row_parallel_rs,
    make_tree_all_reduce,
)
from ..ops.moe import expert_parallel as _expert_parallel

# The EP / ETP movement itself lives beside the family it wraps, because the component tier builds
# the same wires and ``nn -> runtimes`` is forbidden. What stays here is the OpBinding shape: the
# impl ids and pins a host attests, which are a table concern and not the movement's.
from ..ops.moe.expert_parallel import (
    EP_WIRE_DTYPE,
    SEAM_N_LEAVES,
    ep_combine,
    ep_routing_census,
    ep_routing_census_state,
    expert_dispatch,
    expert_reduce,
    token_shard,
)
from ..schema import GDN as GdnSpec
from ..schema import (
    Attn,
    Axis,
    DialectMap,
    ModelConfig,
    PackingRecipe,
    Placement,
    PlacementSpec,
    ShardAxis,
    ShardError,
    StateSpec,
    col,
    layer_ns,
    n_decoder,
    row,
)
from ..schema.run import LEAF_DTYPES

# Keyword-only seams a host binding exposes so shard() can hand it a collective. A binding that
# lacks the seam at TP>1 is REFUSED by name (never silently run at TP=1 numerics).
SEAM_ROW_PARALLEL = "row_parallel"  # moe.shared_expert: the fc2 K-reduction callable
# SEAM_N_LEAVES (moe.expert_mlp: the leaves this rank folds, G // ETP) is imported above: the
# wrapper that binds it lives beside the family now, and one name cannot drift from itself.

#: The EP routing tally the campaign evidence sink reads. It is the ops module's dict, bound here
#: rather than copied, so a reset through either name resets the one counter that exists.
_EP_CENSUS = _expert_parallel._EP_CENSUS
_EP_CENSUS_ENV = _expert_parallel._EP_CENSUS_ENV
SEAM_GROUP = "group"  # logprobs.log_softmax: the vocab-parallel process group
# moe.shared_expert: the fc1 INPUT wire (identity forward, TP SUM backward). Only the fc1 -- the
# replicated gate GEMM's dx is already complete.
SEAM_TP_COPY = "tp_copy"
# Pass the expert group to the owner combine for both routed and shared reductions.
SEAM_OWNER_GROUP = "owner_group"

#: The op id whose impl the expert-parallel invariance check judges.
COMBINE = "moe.combine"

#: The twin class that IS the expert-parallel invariance fact about ``moe.combine``: the impls of
#: that op proven bitwise-equal under an ascending-GLOBAL-expert-id fold in an fp32 accumulator with
#: one narrowing at the end. ``validate_placement`` checks MEMBERSHIP rather than restating the
#: order and the accumulator as literals, because the class is where the claim is proved
#: (``core/registry.TWIN_PROOFS`` names its battery) and a restated literal is a second copy of a
#: fact that can only ever drift from the first. It drifted once already: the eager host stopped
#: writing ``order`` / ``accum`` pins and ``ops/moe/moe_sm90/spec.py`` declares neither an input, so
#: the two pin comparisons that stood here read their own defaults and could not fail.
COMBINE_TWIN_CLASS = "moe.combine.korder_fp32"

Ranges = tuple[tuple[int, int], ...]


# Pure shard-range calculations.


BELOW_UNITS_MODES = ("refuse", "replicate", "split")


#: Distinguish row types that permit splitting below their declared unit size.
BELOW_UNITS_ROW_KINDS = ("attn", "gdn", "other")


def below_units_policy(side: str, row_kind: str) -> str:
    """Choose whether parameters with fewer units than TP ranks are replicated, split, or rejected."""
    if side not in ("trainer", "engine"):
        raise ShardError(f"below_units_policy: unknown side {side!r}")
    if row_kind not in BELOW_UNITS_ROW_KINDS:
        raise ShardError(f"below_units_policy: unknown row kind {row_kind!r} (vocabulary {BELOW_UNITS_ROW_KINDS})")
    if side == "engine":
        return "replicate"
    return "split" if row_kind == "attn" else "refuse"


def colwise_ranges(
    dim_size: int,
    tp: int,
    rank: int,
    *,
    stride: int = 1,
    units: int | None = None,
    below_units: str = "refuse",
) -> Ranges:
    """The half-open index ranges along a sharded dim that `rank` of `tp` owns."""
    if tp < 1 or not (0 <= rank < tp):
        raise ShardError(f"rank {rank} out of range for tp={tp}")
    if stride < 1:
        raise ShardError(f"stride must be >= 1, got {stride}")
    if below_units not in BELOW_UNITS_MODES:
        raise ShardError(f"below_units must be one of {BELOW_UNITS_MODES}, got {below_units!r}")
    if tp == 1:
        return ((0, dim_size),)
    if units is not None:
        if units < 1 or dim_size % units != 0:
            raise ShardError(f"dim {dim_size} is not a whole number of {units} units")
        if units < tp:
            if below_units == "refuse":
                raise ShardError(f"{units} units below tp={tp} and the below-units policy is {below_units!r}")
            if stride != 1:
                raise ShardError(f"below-units {below_units!r} needs stride 1")
            if tp % units != 0:
                raise ShardError(f"tp={tp} is not a multiple of the {units} declared units")
            if below_units == "split":
                # The ordinary grid: the unit granule is deliberately ignored, and the activation is
                # reassembled by ``Attention.kv_gather`` over the ranks that share a unit.
                if dim_size % tp != 0:
                    raise ShardError(f"dim {dim_size} does not split over tp={tp}")
                piece = dim_size // tp
                return ((rank * piece, (rank + 1) * piece),)
            unit = dim_size // units
            u = rank // (tp // units)
            return ((u * unit, (u + 1) * unit),)
        if units % (tp * stride) != 0:
            raise ShardError(f"{units} units do not divide over tp={tp} x stride={stride}")
    if dim_size % (tp * stride) != 0:
        raise ShardError(f"dim {dim_size} is not divisible by tp={tp} x stride={stride}")
    piece = dim_size // (tp * stride)
    return tuple(((rank + j * tp) * piece, (rank + j * tp + 1) * piece) for j in range(stride))


def units_replicate(tp: int, units: int | None, policy: str = "replicate") -> bool:
    """Do ``tp // units`` ranks hold the SAME bytes of this dim? Only under the replicate policy."""
    return policy == "replicate" and units is not None and tp > 1 and units < tp


def replica_ranks(tp: int, units: int | None, policy: str = "replicate") -> tuple[int, ...]:
    """One representative rank per distinct shard (all ranks unless units replicate)."""
    if not units_replicate(tp, units, policy):
        return tuple(range(tp))
    step = tp // units
    return tuple(u * step for u in range(units))


def segmented_ranges(
    segments: Iterable[tuple[int, int | None]],
    tp: int,
    rank: int,
    *,
    below_units: str = "refuse",
) -> Ranges:
    """Compute local ranges for independently sharded segments of a packed dimension."""
    out: list[tuple[int, int]] = []
    off = 0
    for size, units in segments:
        out += [(off + lo, off + hi) for lo, hi in colwise_ranges(size, tp, rank, units=units, below_units=below_units)]
        off += size
    return tuple(out)


def expert_range(num_experts: int, ep: int, ep_rank: int) -> tuple[int, int]:
    """The CONTIGUOUS global expert-id range ``[lo, hi)`` EP rank ``ep_rank`` owns (03 section 2.3)."""
    if ep < 1 or not (0 <= ep_rank < ep):
        raise ShardError(f"ep_rank {ep_rank} out of range for ep={ep}")
    if num_experts % ep != 0:
        raise ShardError(f"{num_experts} experts do not divide over ep={ep}")
    per = num_experts // ep
    return ep_rank * per, (ep_rank + 1) * per


def ranges_extent(ranges: Ranges) -> int:
    return sum(hi - lo for lo, hi in ranges)


def slice_ranges(src, dim: int, ranges: Ranges, *, ndim: int) -> torch.Tensor:
    """Read the ``ranges`` of ``src`` along ``dim`` and concatenate. ``src`` is anything indexable with
    a tuple of slices to a tensor (a tensor, or a safetensors ``get_slice`` handle)."""
    pieces = []
    for lo, hi in ranges:
        idx: list[Any] = [slice(None)] * ndim
        idx[dim] = slice(lo, hi)
        pieces.append(_as_tensor(src[tuple(idx)]))
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=dim)


def _as_tensor(x) -> torch.Tensor:
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x)


def assemble_full(shards: Mapping[int, torch.Tensor] | list, spec: "LocalSpec", tp: int) -> torch.Tensor:
    """Rebuild the FULL logical tensor from per-rank local shards (rank -> tensor). Handles stride,
    unit replication and segmented dims by placing each rank's ranges; duplicates (replicated units)
    are written once by their representative rank. Replicated tensors return rank 0's."""
    if isinstance(shards, list):
        shards = dict(enumerate(shards))
    if spec.dim is None:
        return shards[min(shards)]
    first = next(iter(shards.values()))
    full = torch.empty(spec.full_shape, dtype=first.dtype, device=first.device)
    # Choose one owner per distinct shard to avoid duplicate assembly.
    reps = replica_ranks(tp, spec.units if spec.segments is None else None, spec.policy or "replicate")
    for r in reps:
        piece = shards[r]
        ranges = spec.ranges_for(r, tp)
        off = 0
        for lo, hi in ranges:
            full.narrow(spec.dim, lo, hi - lo).copy_(piece.narrow(spec.dim, off, hi - lo))
            off += hi - lo
    return full


# Logical shard plan.


@dataclass(frozen=True)
class LocalSpec:
    """How THIS rank holds one logical tensor: the declared axis, the effective sharded dim and the
    index ranges it owns along it (``dim is None`` -> whole tensor), the EP ownership, and the
    ingredients to recompute any other rank's ranges (``ranges_for``)."""

    name: str
    full_shape: tuple[int, ...]
    axis: ShardAxis
    dim: int | None
    ranges: Ranges
    dtype: str
    tp: int
    stride: int = 1
    units: int | None = None
    segments: tuple[tuple[int, int | None], ...] | None = None  # conv_w: (size, units) per segment
    expert_id: int | None = None
    ep_local: bool = True
    #: Record the selected split/replication policy only when units are fewer than TP ranks.
    policy: str | None = None

    @property
    def local_shape(self) -> tuple[int, ...]:
        if self.dim is None:
            return self.full_shape
        s = list(self.full_shape)
        s[self.dim] = ranges_extent(self.ranges)
        return tuple(s)

    @property
    def sharded(self) -> bool:
        return self.dim is not None and self.local_shape != self.full_shape

    @property
    def replica_ranks(self) -> tuple[int, ...]:
        """Choose one representative rank for each distinct tensor shard."""
        if self.segments is not None:
            return tuple(range(self.tp))
        return replica_ranks(self.tp, self.units, self.policy or "replicate")

    def ranges_for(self, rank: int, tp: int | None = None) -> Ranges:
        tp = self.tp if tp is None else tp
        if self.dim is None:
            return ((0, self.full_shape[0]),)
        if self.segments is not None:
            return segmented_ranges(self.segments, tp, rank, below_units=self.policy or "refuse")
        return colwise_ranges(
            self.full_shape[self.dim],
            tp,
            rank,
            stride=self.stride,
            units=self.units,
            below_units=self.policy or "refuse",
        )

    def with_tp(self, tp: int, rank: int) -> "LocalSpec":
        """The same tensor's spec for another (tp, rank) of the same EP placement."""
        return dataclasses.replace(self, tp=tp, ranges=self.ranges_for(rank, tp))

    def slice(self, src) -> torch.Tensor:
        """This rank's local tensor out of a FULL-shape source."""
        if self.dim is None:
            return _as_tensor(src[(slice(None),) * len(self.full_shape)])
        return slice_ranges(src, self.dim, self.ranges, ndim=len(self.full_shape))


@dataclass(frozen=True)
class ExpertParallel:
    """The expert-parallel facts one call site needs, read straight off the Placement's axes."""

    ep: int
    ep_rank: int
    etp: int
    etp_rank: int
    group: object | None
    ep_group: object | None = None  # the EP process group (expert-id partition); None at ep == 1


def expert_parallel(placement: Placement) -> ExpertParallel:
    """``ExpertParallel`` for ``placement`` -- a pure read; the grid refusals live in ``Placement``."""
    etp = placement.etp
    if etp.size == 1:
        return ExpertParallel(placement.ep.size, placement.ep.rank, 1, 0, None, placement.ep.group)
    return ExpertParallel(placement.ep.size, placement.ep.rank, etp.size, etp.rank, etp.group, placement.ep.group)


_EXPERT_ROLE_AXIS = {"gate": col(), "up": col(), "down": row()}


def _expert_id(name: str) -> tuple[int, str] | None:
    parts = name.split(".")
    if "experts" in parts:
        i = parts.index("experts")
        if i + 2 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1]), parts[i + 2]
    return None


def _rows_by_ns(cfg: ModelConfig) -> dict[str, tuple[Attn | GdnSpec, object]]:
    """``{layer namespace: (mixer, mlp)}`` -- the row a logical parameter name belongs to."""
    return {layer_ns(cfg, i): layer for i, layer in enumerate(cfg.layers)}


def row_kinds_of(cfg: ModelConfig) -> dict[str, str]:
    """``{layer namespace: "gdn" | "attn"}`` -- the below-units policy's half of a row's identity."""
    return {ns: ("gdn" if isinstance(mixer, GdnSpec) else "attn") for ns, (mixer, _) in _rows_by_ns(cfg).items()}


def expert_counts_of(cfg: ModelConfig) -> dict[str, int]:
    """``{layer namespace: global routed-expert count}`` for every MIXTURE row and no other."""
    return {ns: int(mlp.num_experts) for ns, (_, mlp) in _rows_by_ns(cfg).items() if mlp.is_moe}


def _row_kind(row_kinds: Mapping[str, str], name: str) -> str:
    """Identify the attention, GDN, or other row owning a logical tensor."""
    head, sep, _ = name.partition(".mixer.")
    if not sep:
        return "other"
    return row_kinds.get(head, "attn")


@dataclass(frozen=True)
class PlanFacts:
    """The three facts :func:`plan_tensors` folds, for ONE model, stated once per model tier.

    ``common.Stack`` and an ``isoexec.nn`` model are the same model expressed in two tiers, and
    :func:`plan_tensors` asks them for exactly these three things. They answer through different
    doors -- a ``ModelConfig`` fold on one side, the modules that registered the parameters on the
    other -- and that difference is the whole of what a caller who plans a model has to know about
    its tier. :meth:`of_config` and :meth:`of_component` are the two adapters, one line each, and
    :meth:`plan` is the arithmetic neither of them repeats.

    The record exists because the plan is asked for TWICE with the same facts and two placements:
    once for this rank (``shard``/``shard_component``) and once for a weight sync's destination
    (``sync/weights.destination_plan``). Folding the facts at each call site made the second one
    reach for ``model.cfg`` as a ``ModelConfig``, which is the one thing a component model's ``cfg``
    is not.
    """

    #: ``{logical FQN: LogicalTensor}`` at GLOBAL shape. Whether that is the whole model or one
    #: pipeline stage is the CALLER's statement, and a weight sync needs the whole model: the
    #: destination plan says where any stage's tensor sits at the destination placement.
    table: Mapping[str, LogicalTensor]
    #: ``{layer namespace: "gdn" | "attn"}`` -- the below-units policy's half of a row's identity.
    row_kinds: Mapping[str, str]
    #: ``{layer namespace: GLOBAL routed-expert count}`` for the MIXTURE rows and no other.
    expert_counts: Mapping[str, int]

    @classmethod
    def of_config(cls, cfg: ModelConfig, table: Mapping[str, LogicalTensor] | None = None) -> "PlanFacts":
        """The facts of a ``ModelConfig`` fold -- the incumbent tier's adapter."""
        return cls(sub_tensor_table(cfg) if table is None else table, row_kinds_of(cfg), expert_counts_of(cfg))

    @classmethod
    def of_component(cls, model: nn.Module, table: Mapping[str, LogicalTensor] | None = None) -> "PlanFacts":
        """The facts of an ``isoexec.nn`` tree -- read off the modules that registered the tensors.

        Taken of an UNPLACED, UNCUT tree when the answer must describe the model rather than this
        rank's share of it: ``inventory`` reports ``param.shape``, which localization divides, and
        the pipeline cut drops the other stages' rows. ``component_expert_counts`` is the exception
        and says so -- ``MoE.num_experts`` stays the global count through ``apply_placement``.
        """
        from ..nn import inventory

        return cls(
            dict(inventory(model).tensors) if table is None else table,
            component_row_kinds(model),
            component_expert_counts(model),
        )

    def plan(self, placement: Placement) -> dict[str, LocalSpec]:
        """``logical FQN -> LocalSpec`` at ``placement``. Pure: no tensors, no groups."""
        return plan_tensors(self.table, placement, row_kinds=self.row_kinds, expert_counts=self.expert_counts)


def shard_plan(
    cfg: ModelConfig, placement: Placement, table: Mapping[str, LogicalTensor] | None = None
) -> dict[str, LocalSpec]:
    """``logical FQN -> LocalSpec`` for this rank. Pure: no tensors, no groups."""
    return PlanFacts.of_config(cfg, table).plan(placement)


def plan_tensors(
    table: Mapping[str, LogicalTensor],
    placement: Placement,
    *,
    row_kinds: Mapping[str, str],
    expert_counts: Mapping[str, int],
) -> dict[str, LocalSpec]:
    """The plan arithmetic itself, over a logical table and the two row facts it consults.

    Split out of :func:`shard_plan` so the component tier can reach it with the SAME arithmetic.
    A ``ModelConfig`` fold and an ``isoexec.nn`` tree state the two facts differently -- one reads
    ``cfg.layers``, the other asks each row what its mixer and its MLP ARE -- and everything after
    that is one function, because a second copy of this loop is a second rounding of every shard
    boundary in the fleet and nothing would compare the two.

    Args:
        table: ``{logical FQN: LogicalTensor}`` at GLOBAL shape.
        row_kinds: ``{layer namespace: "gdn" | "attn"}``; a namespace with no entry reads ``"attn"``,
            which is what a mixer-owned tensor outside the decoder rows has always read.
        expert_counts: ``{layer namespace: global routed-expert count}`` for the MIXTURE rows. A
            namespace absent from it holds no experts, and an expert tensor under one refuses.
    """
    tp, rank = placement.tp.size, placement.tp.rank
    xp = expert_parallel(placement)
    out: dict[str, LocalSpec] = {}
    for name, t in table.items():
        ax = t.shard
        # Split attention KV units only when the matching gather exists; reject unsupported GDN splits.
        pol = (
            below_units_policy(placement.side, _row_kind(row_kinds, name))
            if (ax.units is not None and ax.units < tp)
            else None
        )
        base = dict(name=name, full_shape=tuple(t.shape), axis=ax, dtype=t.dtype, tp=tp)
        if ax.kind == "replicated":
            out[name] = LocalSpec(dim=None, ranges=((0, t.shape[0]),), **base)
        elif ax.kind in ("col", "row"):
            if ax.dim is None:
                raise ShardError(f"{name}: ShardAxis({ax.kind}) needs a dim")
            if ax.kind == "row" and (ax.units is not None or ax.segments is not None):
                raise ShardError(f"{name}: units / segments are a col (output-row) rule, not a K-dim rule")
            if ax.segments is not None:
                if sum(size for size, _ in ax.segments) != t.shape[ax.dim]:
                    raise ShardError(f"{name}: declared segments {ax.segments} do not sum to dim {ax.dim} of {t.shape}")
                # Shard GDN convolution segments by their own head counts; no partial-head gather is available.
                below = any(u is not None and u < tp for _, u in ax.segments)
                seg_pol = below_units_policy(placement.side, _row_kind(row_kinds, name)) if below else None
                out[name] = LocalSpec(
                    dim=ax.dim,
                    ranges=segmented_ranges(ax.segments, tp, rank, below_units=seg_pol or "refuse"),
                    segments=ax.segments,
                    policy=seg_pol,
                    **base,
                )
            else:
                out[name] = LocalSpec(
                    dim=ax.dim,
                    ranges=colwise_ranges(
                        t.shape[ax.dim],
                        tp,
                        rank,
                        stride=ax.stride,
                        units=ax.units,
                        below_units=pol or "refuse",
                    ),
                    stride=ax.stride,
                    units=ax.units,
                    policy=pol,
                    **base,
                )
        elif ax.kind == "expert":
            eid = _expert_id(name)
            if eid is None:
                raise ShardError(f"{name}: ShardAxis('expert') on a tensor without an .experts.{{e}}. segment")
            e, role = eid
            ns = name.split(".mlp.experts.")[0]
            num_experts = expert_counts.get(ns)
            if num_experts is None:
                raise ShardError(f"{name}: expert tensor outside a mixture row")
            lo, hi = expert_range(num_experts, xp.ep, xp.ep_rank)
            tp_axis = _EXPERT_ROLE_AXIS.get(role)
            if tp_axis is None:
                raise ShardError(f"{name}: unknown expert role {role!r} (fc1 col / fc2 row are the ETP axes)")
            ranges = colwise_ranges(t.shape[tp_axis.dim], xp.etp, xp.etp_rank)
            held = lo <= e < hi
            if not held:
                # Remove unowned expert storage rather than merely skipping its checkpoint load.
                out[name] = LocalSpec(dim=0, ranges=(), expert_id=e, ep_local=False, **{**base, "tp": xp.etp})
            else:
                out[name] = LocalSpec(
                    dim=tp_axis.dim if xp.etp > 1 else None,
                    ranges=ranges if xp.etp > 1 else ((0, t.shape[0]),),
                    expert_id=e,
                    ep_local=True,
                    **{**base, "tp": xp.etp},
                )
        else:
            raise ShardError(f"{name}: unknown ShardAxis.kind {ax.kind!r}")
    return out


# Validate placement against the resolved operator requirements.


def combine_twin_members() -> frozenset[str]:
    """The declared members of :data:`COMBINE_TWIN_CLASS`, read off the built registry.

    Read rather than listed: an impl joins the class by declaring it in its family's ``spec.py``,
    and a list here would have to be edited a second time for every impl that does. An EMPTY class
    refuses outright -- the name is then either a typo or a class that stopped existing, and
    admitting every impl because nothing declares the class would turn this gate into a no-op,
    which is exactly the failure it replaced.
    """
    from ..core.registry_build import build_registry

    registry = build_registry()
    op = registry.get_op(COMBINE)
    members = frozenset(impl.impl_id for impl in op.impls.values() if impl.twin_class == COMBINE_TWIN_CLASS)
    if not members:
        raise ShardError(
            f"no impl of {COMBINE!r} declares twin class {COMBINE_TWIN_CLASS!r} (declared: "
            f"{sorted(op.impls)}); expert parallelism cannot be admitted against a class no "
            f"declaration names"
        )
    return members


def _binding_pins(table: OpTable, op_id: str) -> Mapping[str, Any]:
    b = table.get(op_id)
    return dict(b.pins) if b is not None and b.pins else {}


def _validate_leaf_plan(placement: Placement, *, fc2_leaves: int | None = None) -> tuple[dict[str, Any], list[str]]:
    """The half of :func:`validate_placement` that is about the PLACEMENT and no composition.

    Returns ``(facts, problems)``. The refusals raised here are malformed placements -- a leaf count
    that is not a power of two, a leaf dtype outside the vocabulary, a TP that does not divide the
    fixed tree -- and they are raised rather than collected because no composition can make them
    admissible. What is collected is the one thing a composition's own pins can still contradict.
    """
    tp, g = placement.tp.size, int(placement.leaves)
    if g < 1 or (g & (g - 1)) != 0:
        raise ShardError(f"leaves must be a power of two, got {g}")
    if placement.leaf_dtype not in LEAF_DTYPES:
        raise ShardError(f"leaf_dtype must be one of {LEAF_DTYPES}, got {placement.leaf_dtype!r}")
    if tp > g or g % tp != 0:
        raise ShardError(f"tp={tp} must divide leaves={g} (every rank owns whole leaves of the fixed tree)")
    xp = expert_parallel(placement)
    fc2 = g if fc2_leaves is None else int(fc2_leaves)
    problems: list[str] = []
    if xp.etp > fc2 or fc2 % xp.etp != 0:
        problems.append(f"expert fc2 leaves {fc2} not divisible by etp={xp.etp}")
    facts = {
        "leaves": g,
        "leaf_dtype": placement.leaf_dtype,
        "tp": tp,
        "etp": xp.etp,
        "ep": xp.ep,
        "ep_rank": xp.ep_rank,
        "fc2_leaves": fc2,
        "combine_wire_dtype": EP_WIRE_DTYPE,
    }
    return facts, problems


def validate_placement(placement: Placement, table: OpTable) -> dict[str, Any]:
    """Refuse a Placement whose leaf plan disagrees with the composition entry's pins (the host's
    ``collectives.row_parallel`` / ``moe.expert_mlp`` bindings carry ``leaves`` / ``leaf_dtype``),
    or whose TP is not expressible under the plan. Returns the resolved plan facts."""
    g = int(placement.leaves)
    epins = _binding_pins(table, "moe.expert_mlp")
    facts, leaf_problems = _validate_leaf_plan(placement, fc2_leaves=int(epins.get("leaves", g)))
    pins = _binding_pins(table, ROW_PARALLEL)
    problems = []
    if "leaves" in pins and int(pins["leaves"]) != g:
        problems.append(f"leaves: composition pins {pins['leaves']}, Placement carries {g}")
    if "leaf_dtype" in pins and str(pins["leaf_dtype"]) != placement.leaf_dtype:
        problems.append(
            f"leaf_dtype: composition pins {pins['leaf_dtype']!r}, Placement carries {placement.leaf_dtype!r}"
        )
    xp = expert_parallel(placement)
    problems += leaf_problems
    if xp.ep > 1:
        # The 2-D expert grid refusal (ep>1 together with etp>1) now lives in
        # ``Placement.__post_init__``: a Placement that exists cannot express it.
        if placement.ep.group is None:
            problems.append("ep>1 needs Placement.ep.group (shard() never creates groups: host-owned handles)")
        if COMBINE in table:
            # The CLASS, not a restated literal. A k-order fp32 combine is what makes an expert
            # result independent of how experts were placed, and membership of
            # ``COMBINE_TWIN_CLASS`` is precisely that claim, proved by the battery
            # ``core/registry.TWIN_PROOFS`` names for it. The pin comparison that stood here read
            # values no host writes and no impl declares, so both of its refusals were dead.
            impl = table[COMBINE].impl_id
            members = combine_twin_members()
            if impl not in members:
                problems.append(
                    f"moe.combine is bound to {impl!r}, which is not a member of twin class "
                    f"{COMBINE_TWIN_CLASS!r} (members: {sorted(members)}); EP invariance IS that "
                    f"class's claim -- a token's k contributions folded over ascending GLOBAL "
                    f"expert ids in an fp32 accumulator, one narrowing at the end -- and an impl "
                    f"outside it may fold a different order at a different EP layout"
                )
    if problems:
        raise ShardError(
            "shard() refuses a Placement whose reduction plan disagrees with the composition entry (a host "
            "cannot change reduction order without rotating numerical_policy): " + "; ".join(problems)
        )
    return facts


# Apply local parameter shapes and module dimensions.


def _param_owner(model: nn.Module, name: str) -> tuple[nn.Module, str]:
    mod_path, _, attr = name.rpartition(".")
    return (model.get_submodule(mod_path) if mod_path else model), attr


def _localize_parameters(model: nn.Module, plan: Mapping[str, LocalSpec]) -> None:
    """Re-create every parameter on the meta device at its LOCAL shape, keeping names and order."""
    params = dict(model.named_parameters())
    unknown = sorted(set(params) - set(plan))
    if unknown:
        raise ShardError(f"parameters without a ShardAxis in the plan: {unknown[:5]}")
    for name, p in params.items():
        spec = plan[name]
        if tuple(p.shape) != spec.full_shape:
            raise ShardError(
                f"{name}: parameter shape {tuple(p.shape)} != logical {spec.full_shape} (already sharded?)"
            )
        if p.device.type != "meta":
            raise ShardError(f"{name}: shard() takes a META-constructed model, got device {p.device}")
        owner, attr = _param_owner(model, name)
        owner._parameters[attr] = nn.Parameter(
            torch.empty(spec.local_shape, dtype=p.dtype, device="meta"), requires_grad=p.requires_grad
        )


def _set_local_dims(model: Stack, placement: Placement) -> None:
    """Divide the kind modules' head/dim counts per their declared units, in place."""
    from ..common.mla import LatentAttention
    tp, rank = placement.tp.size, placement.tp.rank
    for layer in model.blocks():
        ns = layer.ns
        m = layer.mixer
        if isinstance(m, LatentAttention):
            heads = m.spec.num_q_heads
            if heads % tp:
                raise ShardError(f"{ns}: MLA query heads {heads} must divide TP {tp}")
            m.num_q_heads = heads // tp
        elif isinstance(m, Attention):
            p: Attn = m.spec
            hq = ranges_extent(colwise_ranges(p.num_q_heads, tp, rank))
            # Count complete activation units, including units whose weights are replicated.
            hk_act = ranges_extent(
                colwise_ranges(p.num_kv_heads, tp, rank, units=p.num_kv_heads, below_units="replicate")
            )
            if hq % hk_act != 0:
                raise ShardError(f"{ns}: local q heads {hq} not a multiple of local kv heads {hk_act}")
            m.num_q_heads, m.num_kv_heads = hq, hk_act
        elif isinstance(m, GDN):
            s: GdnSpec = m.spec
            # GDN has no gather seam, so a trainer plan below the granule was already REFUSED in
            # ``shard_plan``; here the replicate arithmetic is simply the head count either side has.
            hk = ranges_extent(
                colwise_ranges(s.num_key_heads, tp, rank, units=s.num_key_heads, below_units="replicate")
            )
            hv = ranges_extent(
                colwise_ranges(s.num_value_heads, tp, rank, units=s.num_value_heads, below_units="replicate")
            )
            if hv % hk != 0:
                raise ShardError(f"{ns}: local value heads {hv} not a multiple of local key heads {hk}")
            m.hk, m.hv = hk, hv
            m.key_dim, m.value_dim = hk * m.dk, hv * m.dv


def _set_expert_ranges(model: Stack, placement: Placement) -> dict[str, list[int]]:
    """Assign each MoE layer the contiguous global expert range owned by this rank."""
    xp = expert_parallel(placement)
    out: dict[str, list[int]] = {}
    for layer in model.blocks():
        mlp = layer.mlp
        if not isinstance(mlp, MoE):
            continue
        if xp.ep == 1:
            mlp.ep_range = None
            continue
        lo, hi = expert_range(mlp.spec.num_experts, xp.ep, xp.ep_rank)
        mlp.ep_range = (lo, hi)
        out[layer.ns] = [lo, hi]
    return out


# Read checkpoint slices using the declared packing and shard layout.


class _Store:
    """Uniform read access to HF-keyed weights: a safetensors file/dir (memory-mapped, ``get_slice``
    reads only the requested slices) or an in-memory mapping of tensors (tests)."""

    def __init__(self, weights: str | Mapping[str, torch.Tensor]) -> None:
        self._handles: list = []
        self._by_key: dict[str, Any] = {}
        self._tensors: Mapping[str, torch.Tensor] | None = None
        if isinstance(weights, str):
            from safetensors import safe_open

            files = (
                sorted(os.path.join(weights, f) for f in os.listdir(weights) if f.endswith(".safetensors"))
                if os.path.isdir(weights)
                else [weights]
            )
            if not files:
                raise FileNotFoundError(f"no .safetensors under {weights}")
            for path in files:
                h = safe_open(path, "pt", device="cpu")
                h.__enter__()
                self._handles.append(h)
                for k in h.keys():
                    if k in self._by_key:
                        raise ShardError(f"HF key {k!r} present in two safetensors files")
                    self._by_key[k] = h
        else:
            self._tensors = weights

    def keys(self) -> list[str]:
        return sorted(self._by_key) if self._tensors is None else sorted(self._tensors)

    def shape(self, key: str) -> tuple[int, ...]:
        if self._tensors is not None:
            return tuple(self._tensors[key].shape)
        return tuple(self._by_key[key].get_slice(key).get_shape())

    def reader(self, key: str):
        if self._tensors is not None:
            return self._tensors[key]
        return self._by_key[key].get_slice(key)

    def close(self) -> None:
        for h in self._handles:
            h.__exit__(None, None, None)
        self._handles = []


class _Offset:
    """A view of a reader shifted into a fused physical tensor: ``prefix`` fixes leading dims (the
    stacked-expert index), ``row_off`` shifts dim 0 of the member into the physical's dim."""

    def __init__(self, reader, prefix: tuple[int, ...], row_off: int, rows: int) -> None:
        self.reader, self.prefix, self.row_off, self.rows = reader, prefix, row_off, rows

    def __getitem__(self, idx):
        idx = tuple(idx) if isinstance(idx, tuple) else (idx,)
        d0 = idx[0]
        if isinstance(d0, slice):
            lo = 0 if d0.start is None else d0.start
            hi = self.rows if d0.stop is None else d0.stop
            d0 = slice(self.row_off + lo, self.row_off + hi)
        else:
            d0 = self.row_off + int(d0)
        return _as_tensor(self.reader[self.prefix + (d0,) + tuple(idx[1:])])


def _member_reader(reader, src_shape: tuple[int, ...], member_shape: tuple[int, ...], row_off: int):
    """Address member rows ``[row_off, row_off + rows)`` of a concat recipe inside the physical tensor,
    which is either flat (same ndim) or stacked 3-D ``[E, block, ...]`` (weights.py sharp edge 8)."""
    rows = member_shape[0]
    if len(src_shape) == len(member_shape):
        return _Offset(reader, (), row_off, rows)
    if len(src_shape) == len(member_shape) + 1:
        block = src_shape[1]
        e, a = divmod(row_off, block)
        if a + rows > block:
            raise ShardError(f"member rows [{row_off}, {row_off + rows}) straddle the stacked block of {block}")
        return _Offset(reader, (e,), a, rows)
    raise ShardError(f"physical tensor rank {len(src_shape)} vs member rank {len(member_shape)}")


def _read_member_gqa_grouped(reader, spec: LocalSpec, per: list[int], m: int, groups: int) -> torch.Tensor:
    """``gqa_grouped``: per group, ``per[j]`` rows of member j. Member ``m``'s column ranges are in
    member-row space (whole units of ``per[m]`` rows == one group each)."""
    block = sum(per)
    off_in_group = sum(per[:m])
    if spec.dim not in (None, 0):
        raise ShardError(f"{spec.name}: gqa_grouped members shard along dim 0 only")
    ranges = spec.ranges if spec.dim == 0 else ((0, spec.full_shape[0]),)
    pieces = []
    for lo, hi in ranges:
        if lo % per[m] or hi % per[m]:
            raise ShardError(f"{spec.name}: range [{lo},{hi}) is not whole groups of {per[m]} rows")
        g0, g1 = lo // per[m], hi // per[m]
        if g1 > groups:
            raise ShardError(f"{spec.name}: group {g1} > {groups}")
        raw = _as_tensor(reader[(slice(g0 * block, g1 * block),) + (slice(None),) * (len(spec.full_shape) - 1)])
        view = raw.reshape(g1 - g0, block, *raw.shape[1:]).narrow(1, off_in_group, per[m])
        pieces.append(view.reshape((g1 - g0) * per[m], *raw.shape[1:]))
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)


def _read_plain(spec: LocalSpec, reader, src_shape: tuple[int, ...]) -> torch.Tensor:
    if src_shape == spec.full_shape:
        return spec.slice(reader)
    # Zero vocabulary-padding rows consistently on every owning rank.
    if (
        len(src_shape) == len(spec.full_shape)
        and all(a == b for i, (a, b) in enumerate(zip(src_shape, spec.full_shape)) if i != 0)
        and src_shape[0] < spec.full_shape[0]
        and spec.dim in (None, 0)
    ):
        out = torch.zeros(
            spec.local_shape,
            dtype=_as_tensor(reader[(slice(0, 1),) + (slice(None),) * (len(src_shape) - 1)]).dtype,
            device="cpu",
        )
        off = 0
        for lo, hi in spec.ranges if spec.dim == 0 else ((0, spec.full_shape[0]),):
            n = hi - lo
            keep = max(0, min(hi, src_shape[0]) - lo)
            if keep > 0:
                out.narrow(0, off, keep).copy_(
                    _as_tensor(reader[(slice(lo, lo + keep),) + (slice(None),) * (len(src_shape) - 1)])
                )
            off += n
        return out
    raise ShardError(f"{spec.name}: checkpoint shape {src_shape} != logical {spec.full_shape}")


def _read_recipe(
    recipe: PackingRecipe,
    reader,
    src_shape: tuple[int, ...],
    table,
    plan: Mapping[str, LocalSpec],
    gqa_groups: Mapping[str, int],
) -> dict[str, torch.Tensor]:
    shapes = [tuple(table[m].shape) for m in recipe.members]
    out: dict[str, torch.Tensor] = {}
    if recipe.interleave == "concat":
        rows = [s[0] for s in shapes]
        total = sum(rows)
        flat_rows = src_shape[0] if len(src_shape) == len(shapes[0]) else src_shape[0] * src_shape[1]
        if total != flat_rows:
            raise ShardError(f"{recipe.physical}: HF {src_shape} does not split into member rows {rows}")
        off = 0
        for m, shp in zip(recipe.members, shapes):
            spec = plan[m]
            if spec.ep_local:
                out[m] = spec.slice(_member_reader(reader, src_shape, shp, off))
            off += shp[0]
        return out
    if recipe.interleave == "gqa_grouped":
        groups = gqa_groups.get(recipe.physical)
        if groups is None:
            raise ShardError(f"{recipe.physical}: gqa_grouped recipe on a non-GQA row")
        per = [s[0] // groups for s in shapes]
        if any(s[0] % groups for s in shapes) or sum(per) * groups != src_shape[0]:
            raise ShardError(f"{recipe.physical}: {src_shape} is not {groups} groups of {per} rows")
        for j, m in enumerate(recipe.members):
            out[m] = _read_member_gqa_grouped(reader, plan[m], per, j, groups)
        return out
    raise ShardError(f"unknown interleave {recipe.interleave!r}")


@dataclass(frozen=True)
class LoadVocabulary:
    """Everything a load needs in order to say what a checkpoint key MEANS.

    The loader below reads bytes, slices them to this rank's plan and copies them in; what it never
    does is decide what a name is. That decision is a model folder's, and the two tiers reach it by
    different doors -- a ``ModelConfig`` fold (:func:`config_load_vocabulary`) and a constructed
    ``isoexec.nn`` tree (:func:`component_load_vocabulary`) -- so it is gathered into one object
    here and the reading half stays one function. A second copy of that half is a second answer to
    "which rows of this HF tensor are mine", which is the question a silent weight corruption is.
    """

    #: The rename table and packing recipes of the checkpoint dialect.
    dialect: DialectMap
    #: ``(hf_key, dialect) -> logical targets``; ``None`` for a known-and-ignored key.
    key_to_logical: Callable[[str, DialectMap], tuple[str, ...] | None]
    #: ``{logical FQN: transform id}`` where the stored value is not the held value.
    transforms: Mapping[str, str]
    #: ``{logical FQN: LogicalTensor}`` at GLOBAL shape -- the member shapes a recipe splits into.
    table: Mapping[str, LogicalTensor]
    #: ``{recipe physical name: q-head group count}`` for the ``gqa_grouped`` recipes and no others.
    gqa_groups: Mapping[str, int]


def _gqa_groups_of(dialect: DialectMap, heads_at: Callable[[str], int | None]) -> dict[str, int]:
    """``{physical: groups}`` for every ``gqa_grouped`` recipe whose row ``heads_at`` recognises."""
    out: dict[str, int] = {}
    for recipe in dialect.recipes:
        if recipe.interleave != "gqa_grouped":
            continue
        heads = heads_at(recipe.physical.rsplit(".mixer.", 1)[0])
        if heads is not None:
            out[recipe.physical] = int(heads)
    return out


def config_load_vocabulary(
    cfg: ModelConfig,
    *,
    dialect: DialectMap | None = None,
    value_transforms: Mapping[str, str] | None = None,
) -> LoadVocabulary:
    """The checkpoint vocabulary a ``ModelConfig`` resolves to, through its own folder's importer."""
    from ..models import weight_dialect_for

    model_dialect = weight_dialect_for(cfg)
    dmap = model_dialect.hf_dialect_map(cfg) if dialect is None else dialect
    rows = _rows_by_ns(cfg)

    def heads_at(ns: str) -> int | None:
        mixer = rows.get(ns, (None, None))[0]
        return mixer.num_q_heads if isinstance(mixer, Attn) else None

    return LoadVocabulary(
        dialect=dmap,
        key_to_logical=model_dialect.hf_key_to_logical,
        transforms=model_dialect.hf_value_transforms(cfg) if value_transforms is None else dict(value_transforms),
        table=sub_tensor_table(cfg),
        gqa_groups=_gqa_groups_of(dmap, heads_at),
    )


def load_sharded_weights(
    model: nn.Module,
    cfg: ModelConfig,
    plan: Mapping[str, LocalSpec],
    weights: str | Mapping[str, torch.Tensor],
    *,
    dialect: DialectMap | None = None,
    value_transforms: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Load this rank's shards from HF-keyed weights."""
    return load_weights(
        model,
        plan,
        weights,
        vocabulary=config_load_vocabulary(cfg, dialect=dialect, value_transforms=value_transforms),
    )


def load_weights(
    model: nn.Module,
    plan: Mapping[str, LocalSpec],
    weights: str | Mapping[str, torch.Tensor],
    *,
    vocabulary: LoadVocabulary,
) -> dict[str, Any]:
    """Load this rank's shards from HF-keyed weights, under a stated :class:`LoadVocabulary`."""
    dialect = vocabulary.dialect
    key_to_logical = vocabulary.key_to_logical
    transforms = vocabulary.transforms
    table = vocabulary.table
    gqa_groups = vocabulary.gqa_groups
    recipes = {r.physical: r for r in dialect.recipes}
    by_hf = {hf: name for name, hf in dialect.renames}
    params = dict(model.named_parameters())
    store = _Store(weights)
    all_keys = store.keys()
    loaded: dict[str, str] = {}
    ignored: list[str] = []
    skipped_ep: list[str] = []
    stage_filtered: list[str] = []
    applied: dict[str, str] = {}
    try:
        # Read checkpoint data on CPU; allocate only the destination shard on GPU.
        with torch.no_grad(), torch.device("cpu"):
            for hf_key in all_keys:
                targets = key_to_logical(hf_key, dialect)
                if targets is None:
                    ignored.append(hf_key)
                    continue
                name = by_hf[hf_key]
                # Skip checkpoint keys whose logical targets belong to another pipeline stage.
                targets_here = [n for n in targets if n in plan]
                if not targets_here:
                    stage_filtered.append(hf_key)
                    continue
                if len(targets_here) != len(targets):
                    raise ShardError(
                        f"{hf_key}: logical targets {sorted(targets)} straddle the stage plan "
                        f"(present: {sorted(targets_here)}); a packing recipe's members are one row's tensors"
                    )
                src_shape = store.shape(hf_key)
                reader = store.reader(hf_key)
                if name in recipes:
                    pieces = _read_recipe(recipes[name], reader, src_shape, table, plan, gqa_groups)
                    for m in recipes[name].members:
                        if not plan[m].ep_local:
                            skipped_ep.append(m)
                            loaded[m] = hf_key
                else:
                    spec = plan[name]
                    if not spec.ep_local:
                        skipped_ep.append(name)
                        loaded[name] = hf_key
                        continue
                    pieces = {name: _read_plain(spec, reader, src_shape)}
                for lname, t in pieces.items():
                    p = params[lname]
                    if tuple(t.shape) != tuple(p.shape):
                        raise ShardError(f"{lname}: HF {hf_key} slice {tuple(t.shape)} != local {tuple(p.shape)}")
                    tr = transforms.get(lname)
                    if tr == ONES_TO_ZERO_CENTERED:
                        t = t.to(torch.float32) - 1.0
                        applied[lname] = tr
                    elif tr is not None:
                        raise ShardError(f"{lname}: unknown value transform {tr!r}")
                    if lname in loaded:
                        raise ShardError(f"{lname} loaded twice ({loaded[lname]} and {hf_key})")
                    p.copy_(t.to(p.dtype))
                    loaded[lname] = hf_key
    finally:
        store.close()
    missing = sorted(set(params) - set(loaded))
    # A checkpoint shipping NO mtp.* tensors (the tiny oracle checkpoints) leaves the MTP row zero-filled
    # and reported, exactly as the eager host does; any other gap refuses.
    mtp_absent = not any(k.startswith("mtp.") for k in all_keys)
    unloaded_mtp = [m for m in missing if m.startswith("mtp.")] if mtp_absent else []
    missing = [m for m in missing if m not in unloaded_mtp]
    if missing:
        raise ShardError(f"{len(missing)} logical tensors not loaded: {missing[:8]}")
    with torch.no_grad():
        for m in unloaded_mtp:
            params[m].zero_()
    return {
        "loaded": len(loaded) - len(skipped_ep),
        "ep_filtered": len(skipped_ep),
        "ignored_hf_keys": ignored,
        "stage_filtered_hf_keys": len(stage_filtered),
        "value_transforms": applied,
        "unloaded_mtp_zero_filled": len(unloaded_mtp),
        "dialect": dialect.name,
    }


# The placement-derived collectives are built in ``ops/collectives`` and imported at the top of
# this module; ``sharded_op_table`` below is what installs them.


def _accepts_kw(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    p = params.get(name)
    if p is not None and p.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
        return True
    return any(q.kind is inspect.Parameter.VAR_KEYWORD for q in params.values())


def _with_seam(binding: OpBinding, op_id: str, **kw) -> OpBinding:
    for k in kw:
        if not _accepts_kw(binding.fn, k):
            raise ShardError(
                f"{op_id} binding {binding.impl_id!r} has no keyword-only seam {k!r}; shard() cannot hand it the "
                "collective it needs at TP>1 (a host binding that reduces over a sharded K must expose the seam)"
            )
    fn = binding.fn

    def bound(*a, **k):
        return fn(*a, **kw, **k)

    bound.__name__ = bound.__qualname__ = getattr(fn, "__name__", "bound") + "|sharded"
    return OpBinding(bound, binding.impl_id, owns=dict(binding.owns), pins={**binding.pins, "seams": tuple(kw)})


def make_expert_reduce(
    base: OpBinding,
    xp: ExpertParallel,
    fc2_leaves: int,
    *,
    deferred: bool = False,
    tp_copy: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> OpBinding:
    """Combine FP32 expert partials with the fixed ETP tree before the ordered expert fold."""
    n_leaves = fc2_leaves // xp.etp
    inner = _with_seam(base, "moe.expert_mlp", **{SEAM_N_LEAVES: n_leaves}).fn
    # A single rounded leaf is lossless in BF16. The deferred owner widens it
    # before the rank tree; multi-leaf roots must remain FP32.
    compact_root = deferred and n_leaves == 1 and getattr(base.fn, "supports_compact_root", False)
    f = expert_reduce(
        inner, etp=xp.etp, group=xp.group, deferred=deferred, tp_copy=tp_copy, compact_root=compact_root
    )
    pins = {**base.pins, "etp": xp.etp, "fc2_leaves_local": n_leaves}
    if tp_copy is not None:
        pins["input_tp_copy"] = "x,probs"
    if deferred:
        pins["cross_rank_tree"] = "owner_combine"
    # Keep the registered implementation ID; describe placement differences through pins.
    return OpBinding(f, base.impl_id, owns=dict(base.owns), pins=pins)



def expert_data_parallel_degree(tp: int, dp: int, ep: int) -> int:
    """Compute how many replicas of each expert shard the dense TP/DP mesh contains."""
    tp, dp, ep = int(tp), int(dp), int(ep)
    if ep <= 1:
        return 1
    if ep % tp != 0 or (tp * dp) % ep != 0:
        raise ShardError(
            f"expert_model_parallel_size={ep} must be a multiple of the TP degree {tp} that divides TP x DP = "
            f"{tp * dp}: at expert TP 1 every TP rank owns experts, and an EP group is a union of whole TP groups"
        )
    return tp * dp // ep


#: Admit expert-shard replication only at degrees backed by recorded qualification.
EXPERT_DP_PROVEN: dict[int, str] = {
    2: "qualification:psc-bridges2/2026-09-17-parallelism/C9"
}


def expert_data_parallel_refusal(
    expert_dp: int, live_expert_dp: int, ep_group_ranks, tp_group_ranks, *, qualifying: bool
) -> str | None:
    """Why a mesh with `expert_dp > 1` replicas per expert shard may not run, or `None`."""
    if int(expert_dp) <= 1:
        return None
    if int(live_expert_dp) != int(expert_dp):
        return (
            f"expert data parallelism: the config implies {expert_dp} replicas per expert shard and the live "
            f"expert-DP group has world {live_expert_dp}; the strategy initialized a different mesh"
        )
    if not set(tp_group_ranks) <= set(ep_group_ranks):
        return (
            f"expert data parallelism: the EP group {sorted(ep_group_ranks)} does not contain this rank's TP group "
            f"{sorted(tp_group_ranks)}; TP peers hold the same tokens and must dispatch inside one EP group"
        )
    if int(expert_dp) not in EXPERT_DP_PROVEN and not qualifying:
        return (
            f"expert data parallelism ({expert_dp} replicas per expert shard) is under qualification by the "
            "SkyRL + IsoExec full-distribution campaign; set ISOEXEC_TOPOLOGY_QUALIFYING=1 only inside that run. "
            f"Proved so far: {sorted(EXPERT_DP_PROVEN)} replicas ({', '.join(EXPERT_DP_PROVEN.values())})"
        )
    return None



def make_expert_parallel(base: OpBinding, xp: ExpertParallel, combine, placement: Placement) -> OpBinding:
    """Dispatch token slices to expert owners and fold returned terms in fixed expert order.
    Under SP, keep folded rows local instead of gathering and slicing them again."""
    f = expert_dispatch(
        base.fn, ep=xp.ep, ep_rank=xp.ep_rank, ep_group=xp.ep_group, combine=combine, placement=placement
    )
    # The selected family declares its expert-provider EP counterpart under this suffix.
    return OpBinding(
        f,
        f"{base.impl_id}_ep_owner_a2a",
        owns=dict(base.owns),
        pins={
            **base.pins,
            "ep": xp.ep,
            "combine_wire_dtype": EP_WIRE_DTYPE,
            "ep_exchange": "token_owner_alltoall",
            "dispatch_shard": placement.tp.size,
        },
    )


def make_ep_combine(base: OpBinding, xp: ExpertParallel) -> OpBinding:
    """Add shared output to already-folded expert rows; local layouts require matching shared slices.

    KEEPS ``base.impl_id`` and records the EP movement as a pin, which is the same doctrine
    ``nn/moe.py::_install_expert_parallel`` applies and for the same reason. This used to stamp the
    literal ``"pik_leaf_tree_ep_owner_fold"`` whatever it wrapped: a host whose ``moe.combine`` was
    the plain-torch reference then digested under the SM90 kernel's registered id, so a CPU peer at
    EP=2 could read byte-equal to an accelerator peer -- a handshake that passes while the two sides
    run different arithmetic. An impl id is READ OFF what was selected; it is never a name this tier
    invents, and "the wrapper moved bytes" is a fact about the placement, which is what a pin is for.

    What the pin does NOT do, and this is stated rather than assumed: it does not reach the
    execution digest. ``checks/execution._digested_inputs`` keeps only the keys the impl's
    ``ImplSpec`` DECLARES, and neither ``moe.combine`` impl in ``ops/moe/moe_sm90/spec.py`` declares
    any -- so the digest sees ``inputs={}`` at every EP degree, exactly as it did before. Closing
    that (so a peer at EP=1 and a peer at EP=4 cannot read equal on this op) is a declaration change
    in that ``spec.py`` plus a value supplied at EP=1, because a declared key that is absent raises
    ``MissingInput``. Both halves are outside this file.
    """
    from ..nn.moe import EP_FOLD  # ONE spelling of the movement, shared by the two tiers

    return OpBinding(
        ep_combine(base.fn, ep=xp.ep),
        base.impl_id,
        owns=dict(base.owns),
        pins={**base.pins, "ep": xp.ep, "ep_movement": EP_FOLD},
    )


def combine_owns_reductions(table: OpTable, xp: ExpertParallel) -> bool:
    """Check whether the combine operation owns both expert reductions at this placement."""
    return (
        xp.ep == 1
        and xp.etp > 1
        and "moe.combine" in table
        and "moe.expert_mlp" in table
        and _accepts_kw(table["moe.combine"].fn, SEAM_OWNER_GROUP)
    )


def sharded_op_table(table: OpTable, placement: Placement, facts: Mapping[str, Any]) -> OpTable:
    """The host's OpTable with the contracted collectives installed for this Placement."""
    tp = placement.tp.size
    cp = placement.cp.size
    xp = expert_parallel(placement)
    if tp == 1 and xp.etp == 1 and xp.ep == 1 and cp == 1:
        return table
    extra: dict[str, OpBinding] = {}
    if cp > 1:
        # CP changes token layout around attention while retaining the same numerical binding.
        from ..ops.collectives.cp_gather import make_cp_attention_core, make_cp_gather

        if "attention.core.gqa" not in table:
            raise ShardError("cp>1 needs an attention.core.gqa entry: context parallelism wraps that core")
        core = table["attention.core.gqa"]
        extra["attention.core.gqa"] = OpBinding(
            make_cp_attention_core(core.fn, placement), core.impl_id, owns=dict(core.owns), pins=dict(core.pins)
        )
        extra[CP_GATHER] = OpBinding(
            make_cp_gather(placement),
            "all_gather_unzigzag_fwd_sum_rs_bwd",
            pins={"cp": cp},
        )
    owner = combine_owns_reductions(table, xp)
    if owner and "moe.shared_expert" in table:
        if not getattr(table["moe.shared_expert"].fn, "accepts_partial_row_parallel", False):
            raise ShardError(
                "moe.combine exposes the owner_group seam but moe.shared_expert "
                f"({table['moe.shared_expert'].impl_id!r}) cannot hand it a SharedExpertPartial; a host that "
                "binds the owner combine must bind the owner-aware shared expert with it, or the shared "
                "expert's fc2 tree would run twice"
            )
    trainer = placement.side == "trainer"
    sp = bool(getattr(placement, "sp", False))
    tp_copy_fn = None
    if tp > 1 and (trainer or sp):
        from ..ops.collectives.tp_bytes import make_all_gather, make_seq_all_gather, make_tp_copy

        # Install trainer-only tensor-parallel movement.
        tp_copy_fn = make_tp_copy(placement) if trainer else None
        if sp:
            extra[TP_COPY] = OpBinding(
                make_seq_all_gather(placement),
                "seq_all_gather_fwd_tree_rs_bwd",
                pins={"tp": tp, "leaves": facts["leaves"], "leaf_dtype": facts["leaf_dtype"]},
            )
        else:
            extra[TP_COPY] = OpBinding(
                tp_copy_fn,
                "identity_fwd_tree_sum_bwd",
                pins={"tp": tp, "leaves": facts["leaves"], "leaf_dtype": facts["leaf_dtype"]},
            )
        if trainer:
            extra[ALL_GATHER] = OpBinding(
                make_all_gather(placement),
                "nccl_bytes_tree_rs_bwd",
                pins={"tp": tp},
            )
    if tp > 1:
        rp = make_row_parallel(placement)
        # Bind SP reduce-scatter as the registered slice-equivalent of the fixed-tree all-reduce.
        extra[ROW_PARALLEL] = OpBinding(
            make_row_parallel_rs(placement) if sp else rp,
            "pik_tree_rs" if sp else "pik_tree",
            pins={"leaves": facts["leaves"], "leaf_dtype": facts["leaf_dtype"], "tp": tp},
        )
        # The reduction rp folds with, as its own contracted region: pins come off the placement
        # the plan was built from, so a leaves/leaf_dtype split with the manifest is visible.
        extra[TREE_ALL_REDUCE] = OpBinding(
            make_tree_all_reduce(placement),
            "pik_tree",
            pins={"leaves": facts["leaves"], "leaf_dtype": facts["leaf_dtype"], "tp": tp},
        )
        emb = table["embed.lookup"]
        # Preserve the registered embedding ID and record vocabulary placement through pins.
        extra["embed.lookup"] = OpBinding(
            make_vocab_parallel_embed(emb.fn, placement),
            emb.impl_id,
            pins={**dict(emb.pins), "vocab_parallel": "select_masked_then_tree_all_reduce", "tp": tp},
        )
        extra["logprobs.log_softmax"] = _with_seam(
            table["logprobs.log_softmax"], "logprobs.log_softmax", **{SEAM_GROUP: placement.tp.group}
        )
        if "moe.shared_expert" in table:
            seam_rp = make_row_parallel_partial(placement) if owner else rp
            seams = {SEAM_ROW_PARALLEL: seam_rp}
            if tp_copy_fn is not None:
                # Wrap only shared FC1 inputs; the replicated gate already produces a complete input gradient.
                seams[SEAM_TP_COPY] = tp_copy_fn
            se = _with_seam(table["moe.shared_expert"], "moe.shared_expert", **seams)
            if owner:
                se = OpBinding(se.fn, se.impl_id, owns=dict(se.owns), pins={**se.pins, "fc2_tree": "owner_combine"})
            extra["moe.shared_expert"] = se
    if owner:
        c = _with_seam(table["moe.combine"], "moe.combine", **{SEAM_OWNER_GROUP: xp.group})
        extra["moe.combine"] = OpBinding(
            c.fn, c.impl_id, owns=dict(c.owns), pins={**c.pins, "etp": xp.etp, "tree_site": "owner_combine"}
        )
    if (xp.etp > 1 or xp.ep > 1) and "moe.expert_mlp" in table:
        b = table["moe.expert_mlp"]
        if xp.etp > 1:
            b = make_expert_reduce(b, xp, int(facts["fc2_leaves"]), deferred=owner, tp_copy=tp_copy_fn)
        if xp.ep > 1:
            if "moe.combine" not in table:
                raise ShardError("EP>1 needs a moe.combine entry: the owner-side fold IS that kernel")
            b = make_expert_parallel(b, xp, table["moe.combine"].fn, placement)
            extra["moe.combine"] = make_ep_combine(table["moe.combine"], xp)
        extra["moe.expert_mlp"] = b
    return table.with_entries(extra)


# Apply the model placement transform.


def trivial_placement(*, side: str = "trainer", leaves: int = 8, leaf_dtype: str = "bf16") -> Placement:
    """Every axis at size 1: what a single-process host (the eager oracle, a TP=1 Megatron stage)
    hands ``shard()``. ``side`` still matters -- it selects the below-units policy -- and has no
    silent default at any other call site, so it is spelled here too."""
    one = Axis(1, 0, None)
    return Placement(tp=one, ep=one, dp=one, pp=one, etp=one, cp=one, side=side, leaves=leaves, leaf_dtype=leaf_dtype)


def placement_from_spec(
    spec: PlacementSpec,
    *,
    tp: Axis,
    ep: Axis,
    dp: Axis,
    pp: Axis,
    etp: Axis,
    cp: Axis,
    host_groups: object | None = None,
    sp: bool = False,
) -> Placement:
    """The host builds the live Placement (with group handles) from the serializable half."""
    axes = {"tp": tp, "ep": ep, "dp": dp, "etp": etp}
    for name, axis in axes.items():
        if axis.size != getattr(spec, name):
            raise ShardError(
                f"placement_from_spec: {name} axis size {axis.size} != PlacementSpec.{name}={getattr(spec, name)}"
            )
    return Placement(
        tp=tp,
        ep=ep,
        dp=dp,
        pp=pp,
        etp=etp,
        cp=cp,
        side=spec.side,
        leaves=spec.leaves,
        leaf_dtype=spec.leaf_dtype,
        host_groups=host_groups,
        sp=sp,
    )


def placement_spec_of(placement: Placement) -> PlacementSpec:
    """The serializable half of a live Placement (the inverse of ``placement_from_spec``)."""
    return PlacementSpec(
        tp=placement.tp.size,
        ep=placement.ep.size,
        dp=placement.dp.size,
        leaves=placement.leaves,
        leaf_dtype=placement.leaf_dtype,
        side=placement.side,
        etp=placement.etp.size,
    )


class StageRows(NamedTuple):
    """Describe decoder rows and embedding/head ownership for one pipeline stage."""

    rows: range
    pre: bool
    post: bool


def slice_stage(model: Stack, stage_rows: StageRows) -> None:
    """Keep only one pipeline stage's modules before sharding the meta model."""
    layers = list(model.lm.layers)
    rows = stage_rows.rows
    if rows.step != 1 or rows.start < 0 or rows.stop > len(layers) or rows.start > rows.stop:
        raise ShardError(f"stage rows [{rows.start}, {rows.stop}) exceed the table ({len(layers)} rows)")
    local = nn.ModuleList()
    for layer in layers[rows.start : rows.stop]:
        local._modules[str(layer.index)] = layer
    model.lm.layers = local
    if not stage_rows.pre:
        model.lm.embed = None
    if not stage_rows.post:
        model.lm.final_norm = None
        model.lm.head = None
        model.mtp = nn.ModuleList()


def stage_names(cfg: ModelConfig, stage_rows: StageRows) -> set[str]:
    """The logical parameter names a stage described by `stage_rows` holds."""
    prefixes = tuple(f"{layer_ns(cfg, i)}." for i in stage_rows.rows)
    out: set[str] = set()
    for name in sub_tensor_table(cfg):
        if name.startswith(prefixes):
            out.add(name)
        elif name.startswith("lm.embed."):
            if stage_rows.pre:
                out.add(name)
        elif name.startswith("lm.final_norm.") or name.startswith("lm.head.") or name.startswith("mtp."):
            if stage_rows.post:
                out.add(name)
    return out


def stage_rows_of(model: Stack) -> StageRows | None:
    """The ``StageRows`` a sharded model was cut to (from its ``shard_report``), or ``None`` for a
    model that holds every row. What a weight receiver asks to learn which stage it is writing."""
    stage = (getattr(model, "shard_report", None) or {}).get("stage_rows")
    if stage is None:
        return None
    start, stop = stage["rows"]
    return StageRows(range(int(start), int(stop)), bool(stage["pre"]), bool(stage["post"]))


#: Where a decoder row's parameters live, on both model tiers: ``schema.layer_ns`` folds this out of
#: a ``ModelConfig`` and ``nn.place`` stamps the same string as a component row's site.
_DECODER_NS = "lm.layers."


def decoder_row_namespaces(model) -> tuple[str, ...]:
    """The WHOLE model's decoder-row namespaces, in row order, from EITHER model tier.

    What :func:`other_stage_prefixes` consumes, and the only thing it ever folded out of a
    ``ModelConfig``. A ``Stack`` carries that config as ``cfg``; an ``isoexec.nn`` model's ``cfg`` is
    its model folder's FAMILY config and answers nothing here, so the namespaces are read off the
    :class:`PlanFacts` :func:`shard_component` recorded of the whole tree before the pipeline cut --
    the same record, taken at the same moment and for the same reason, as
    ``sync/weights.plan_facts_of``. The MTP rows are excluded on both tiers: they are named
    ``mtp.{d}.layers`` and are covered by the ``"mtp."`` prefix below.

    This and :func:`stage_rows_of` are the two questions a weight RECEIVER asks a sharded model.
    """
    cfg = getattr(model, "cfg", None)
    if isinstance(cfg, ModelConfig):
        return tuple(layer_ns(cfg, i) for i in range(n_decoder(cfg)))
    facts = getattr(model, "plan_facts", None)
    if facts is None:
        raise ShardError(
            f"{type(model).__name__}: naming the other pipeline stages needs the WHOLE model's decoder "
            "rows, and this model has neither a ModelConfig `cfg` (the incumbent tier) nor the "
            "`plan_facts` shard_component records (the component tier) -- it did not go through "
            "shard() or shard_component()"
        )
    rows = [ns for ns in facts.row_kinds if ns.startswith(_DECODER_NS)]
    return tuple(sorted(rows, key=lambda ns: int(ns[len(_DECODER_NS) :])))


def other_stage_prefixes(rows: Sequence[str], stage_rows: StageRows) -> tuple[str, ...]:
    """Return prefixes belonging to other pipeline stages.

    ``rows`` is the WHOLE model's decoder-row namespaces in row order
    (:func:`decoder_row_namespaces`) -- stated rather than folded here, so that this stays the
    arithmetic both model tiers share instead of a second reader of one tier's config.
    """
    prefixes = [f"{ns}." for i, ns in enumerate(rows) if i not in stage_rows.rows]
    if not stage_rows.pre:
        prefixes.append("lm.embed.")
    if not stage_rows.post:
        prefixes.extend(("lm.final_norm.", "lm.head.", "mtp."))
    return tuple(prefixes)


#: Census sites that run where the head is (``schema/kinds.STACK_SITES`` names them ``lm.<stage>``).
_HEAD_STAGE_SITES = ("lm.final_norm", "lm.head", "lm.log_softmax", "lm.lm_head_slice")


def stage_reached_ops(cfg: ModelConfig, stage_rows: StageRows) -> frozenset[str]:
    """Return the operators reachable from this pipeline stage's rows and stack endpoints."""
    from ..schema.kinds import sites

    row_prefixes = tuple(f"{layer_ns(cfg, i)}." for i in stage_rows.rows)
    out: set[str] = set()
    for site, op in sites(cfg):
        if site.startswith(row_prefixes):
            out.add(op)
        elif site == "lm.embed":
            if stage_rows.pre:
                out.add(op)
        elif site in _HEAD_STAGE_SITES or site.startswith("mtp."):
            if stage_rows.post:
                out.add(op)
        elif not site.startswith("lm.layers."):
            raise ShardError(f"census site {site!r} belongs to no pipeline stage rule; extend stage_reached_ops")
    return frozenset(out)


def _prune_unheld_experts(model: Stack, plan: Mapping[str, LocalSpec]) -> int:
    """Unregister experts owned by other ranks and return the removal count."""
    removed = 0
    for layer in model.blocks():
        mlp = layer.mlp
        if not isinstance(mlp, MoE):
            continue
        for key in list(mlp.experts._modules):
            spec = plan.get(f"{layer.ns}.mlp.experts.{key}.gate")
            if spec is not None and not spec.ep_local:
                del mlp.experts._modules[key]
                removed += 1
    return removed


def _install_kv_gather(model: Stack, placement: Placement) -> list[str]:
    """Install KV-head gathering where the trainer splits heads across TP ranks."""
    tp = placement.tp.size
    if tp == 1 or placement.side != "trainer":
        return []
    from ..ops.collectives.tp_bytes import make_kv_gather

    out: list[str] = []
    for layer in model.blocks():
        m = layer.mixer
        if not isinstance(m, Attention):
            continue
        hk = m.spec.num_kv_heads
        if hk >= tp:
            continue
        m.kv_gather = make_kv_gather(placement, hk)
        out.append(layer.ns)
    return out


def _install_sp_block_seams(model: Stack, placement: Placement) -> list[str]:
    """Install sequence gathering and scattering for blocks with replicated input consumers."""
    if not getattr(placement, "sp", False):
        return []
    from ..common.mla import LatentAttention
    from ..ops.collectives.tp_bytes import make_seq_all_gather_replicated, make_seq_scatter

    out: list[str] = []
    for layer in model.blocks():
        if isinstance(layer.mixer, LatentAttention):
            raise ShardError(f"{layer.ns}: sequence parallelism does not cover MLA rows (unclassified consumers)")
        mlp = layer.mlp
        if hasattr(mlp, "sp_gather") and hasattr(mlp, "sp_scatter"):
            mlp.sp_gather = make_seq_all_gather_replicated(placement)
            mlp.sp_scatter = make_seq_scatter(placement)
            out.append(layer.ns)
    return out


def _refuse_context_parallel_rows(cfg: ModelConfig, placement: Placement) -> None:
    """Reject context-parallel rows whose state or communication has not been qualified."""
    if placement.cp.size == 1:
        return
    problems = []
    for index, (mixer, mlp) in enumerate(cfg.layers):
        if isinstance(mixer, GdnSpec):
            problems.append(f"row {index} is GDN (recurrent state and conv halo cross the CP cut)")
        elif not isinstance(mixer, Attn):
            problems.append(f"row {index} is {type(mixer).__name__} (only attention.core.gqa is wrapped)")
        if int(getattr(mlp, "num_experts", 0) or 0) > 0:
            problems.append(f"row {index} is MoE (expert dispatch under a CP-cut token set is unqualified)")
    if problems:
        raise ShardError(
            f"context parallelism (cp={placement.cp.size}) is admitted for dense softmax-attention models only: "
            + "; ".join(problems[:4])
            + (f"; and {len(problems) - 4} more" if len(problems) > 4 else "")
        )


def shard_meta(model: Stack, placement: Placement, *, stage_rows: StageRows | None = None) -> Stack:
    """Plan local shapes and bind placement-specific operations on the meta model."""
    if not isinstance(model, Stack):
        raise TypeError("shard_meta() takes a Stack built by build_unified_model")
    if getattr(model, "placement", None) is not None:
        raise ShardError("the model is already sharded (the shard transform is applied once, to the meta model)")
    table = model.ops
    facts = validate_placement(placement, table)
    _refuse_context_parallel_rows(model.cfg, placement)
    logical = sub_tensor_table(model.cfg)
    if stage_rows is not None:
        keep = stage_names(model.cfg, stage_rows)
        logical = {n: t for n, t in logical.items() if n in keep}
    plan = shard_plan(model.cfg, placement, logical)
    have = {n for n, _ in model.named_parameters()}
    if have != set(plan):
        missing, extra = sorted(set(plan) - have), sorted(have - set(plan))
        raise ShardError(
            "the model's parameters and the shard plan are not the same set (design 03 section 2.3: one "
            f"LocalSpec per logical tensor of this stage). In the plan but not on the model: {missing[:4]}; "
            f"on the model but not in the plan: {extra[:4]}"
            + ("" if stage_rows is None else f" (stage_rows={stage_rows})")
        )
    held = {n: spec for n, spec in plan.items() if spec.ep_local}
    _prune_unheld_experts(model, plan)
    _localize_parameters(model, held)
    _set_local_dims(model, placement)
    ep_ranges = _set_expert_ranges(model, placement)
    kv_gathers = _install_kv_gather(model, placement)
    sp_blocks = _install_sp_block_seams(model, placement)
    report: dict[str, Any] = {
        "placement": {
            "tp": placement.tp.size,
            "ep": placement.ep.size,
            "dp": placement.dp.size,
            "pp": placement.pp.size,
            "cp": placement.cp.size,
            "side": placement.side,
            "sp": bool(getattr(placement, "sp", False)),
            **facts,
        }
    }
    if sp_blocks:
        report["sp_gathered_moe_rows"] = sp_blocks
    if stage_rows is not None:
        report["stage_rows"] = {
            "rows": [stage_rows.rows.start, stage_rows.rows.stop],
            "pre": stage_rows.pre,
            "post": stage_rows.post,
        }
    if ep_ranges:
        report["expert_ranges"] = ep_ranges
    if kv_gathers:
        report["kv_gather_rows"] = kv_gathers
    new_table = sharded_op_table(table, placement, facts)
    if new_table is not table:
        # Every module re-resolves its op attributes from the new table; head counts are read at
        # call time, so nothing else needs rebuilding.
        model.bind(new_table)
    report["rebound"] = new_table is not table
    if placement.side == "trainer":
        # Reject trainer parameters replicated over only a proper subset of TP ranks.
        replicated = sorted(n for n, s in plan.items() if s.policy == "replicate")
        if replicated:
            raise ShardError(
                f"{len(replicated)} parameter(s) planned as below-units REPLICATE on a trainer, e.g. "
                f"{replicated[:3]}: tp // units ranks would hold the same bytes and each compute a "
                "different partial gradient for them, with no reduction over that subgroup anywhere. "
                "Decision 1 splits instead; this is unreachable by construction and is asserted so."
            )
    got = {n: tuple(p.shape) for n, p in model.named_parameters()}
    if set(got) != set(held):
        raise ShardError("logical parameter names changed under shard_meta()")
    for n, shp in got.items():
        if shp != held[n].local_shape:
            raise ShardError(f"{n}: localized {shp} != planned {held[n].local_shape}")
    model.placement = placement
    model.shard_plan = plan
    model.shard_report = report
    return model


def materialize(model: Stack, device, *, pack_experts_at_allocation: bool = False) -> Stack:
    """SHARDED META MODEL -> real (uninitialized) storage on ``device``. ``shard_meta`` runs first."""
    if getattr(model, "shard_plan", None) is None:
        raise ShardError("materialize() takes a model that went through shard_meta()")
    if pack_experts_at_allocation:
        if model.placement.side != 'engine':
            raise ShardError('direct packed expert allocation is an engine storage policy')
        from ..ops.moe import materialize_meta_experts

        count = materialize_meta_experts(model, device)
        model._apply(lambda tensor: torch.empty_like(tensor, device=device) if tensor.is_meta else tensor)
        model.shard_report['experts_packed_at_allocation'] = count
    else:
        model.to_empty(device=device)
    return model


def _attach_packed_experts(model: Stack) -> Any:
    from ..ops.moe import attach

    return attach(model)


def _attach_packed_proj(model: Stack) -> Any:
    """The same inversion for the COLUMN-parallel projections (GDN in_proj, attention q|k|v|gate,
    dense fc1): ``ops/`` installs a hook on modules that ``common/`` may not import it from."""
    from ..ops.mm.packed_proj import attach

    return attach(model)


def load(
    model: Stack,
    weights: str | Mapping[str, torch.Tensor],
    *,
    dialect: DialectMap | None = None,
    value_transforms: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Load this rank's weights into the materialized model and record the load report."""
    plan = getattr(model, "shard_plan", None)
    if plan is None:
        raise ShardError("load() takes a model that went through shard_meta() and materialize()")
    report = load_sharded_weights(model, model.cfg, plan, weights, dialect=dialect, value_transforms=value_transforms)
    report["packed_expert_layers"] = _attach_packed_experts(model)
    report["packed_proj_sites"] = _attach_packed_proj(model)
    model.shard_report.update(report)
    return report


def shard(
    model: Stack,
    placement: Placement,
    *,
    device,
    weights: str | Mapping[str, torch.Tensor] | None = None,
    dialect: DialectMap | None = None,
    value_transforms: Mapping[str, str] | None = None,
    stage_rows: StageRows | None = None,
    pack_experts_at_allocation: bool = False,
) -> Stack:
    """Plan, materialize, and load the model at the requested placement."""
    shard_meta(model, placement, stage_rows=stage_rows)
    materialize(model, device, pack_experts_at_allocation=pack_experts_at_allocation)
    if weights is not None:
        load(model, weights, dialect=dialect, value_transforms=value_transforms)
    else:
        model.shard_report["loaded"] = 0
        model.shard_report["packed_expert_layers"] = _attach_packed_experts(model)
        model.shard_report["packed_proj_sites"] = _attach_packed_proj(model)
    return model


# =====================================================================================================
# The same transform over an ``isoexec.nn`` component tree
# =====================================================================================================
#
# ``shard()`` above does six things to a ``Stack``: it plans local shapes, derives activation
# geometry, installs the placement's seams, drops what another rank owns, allocates, and loads. In
# the component tier the middle three belong to the components -- ``nn.place`` is the one walk that
# reaches every ``apply_placement`` -- so what is left here is the three that are nobody's component:
# the PLAN (one ``LocalSpec`` per logical tensor of this stage), the ALLOCATION, and the LOAD.
#
# Everything shared between the two is shared as code, not as a second statement of the same rule:
# the plan arithmetic is :func:`plan_tensors`, the reading half of the load is :func:`load_weights`,
# and the leaf-plan validation is :func:`_validate_leaf_plan`. What differs is only where the two
# row facts and the checkpoint vocabulary are READ -- a ``ModelConfig`` fold on one side, the
# constructed tree on the other -- and that difference is one function per fact, below.


def component_rows(model: nn.Module) -> dict[str, nn.Module]:
    """``{layer namespace: DecoderBlock}`` for every row of a component tree, decoder and MTP alike.

    Found by TYPE rather than by walking a model folder's own attribute names, because the namespace
    a row occupies is the path ``named_modules()`` gives it and that is the same string the logical
    tensor names are built from. A folder that nests its rows differently therefore needs no entry
    here, and one that renamed ``lm.layers`` would move its tensors with it.
    """
    from ..nn import DecoderBlock

    return {path: mod for path, mod in model.named_modules() if isinstance(mod, DecoderBlock)}


def component_row_kinds(model: nn.Module) -> dict[str, str]:
    """``{layer namespace: "gdn" | "attn"}`` read off each row's mixer (cf. :func:`row_kinds_of`)."""
    from ..nn import GDN as NnGDN

    return {ns: ("gdn" if isinstance(block.mixer, NnGDN) else "attn") for ns, block in component_rows(model).items()}


def component_expert_counts(model: nn.Module) -> dict[str, int]:
    """``{layer namespace: GLOBAL routed-expert count}`` for the mixture rows (cf. :func:`expert_counts_of`).

    ``MoE.num_experts`` stays the global count after placement -- ``MoE.narrow_held`` narrows
    ``ep_range`` and unregisters the modules, never this -- so the plan a placed tree would produce
    is the plan an unplaced one produces. It is still built before ``place`` by
    :func:`shard_component`, because the plan has to carry a ``LocalSpec`` for the experts this rank
    does NOT hold: that row is what tells the loader to charge the checkpoint key to another rank
    rather than report it missing.

    Every mixture row of the tree is charged, ``mtp.`` alike -- :func:`component_rows` is by TYPE --
    and that is the plan side of a symmetry the tree side owes back: ``nn.place`` narrows the MTP
    row's mixture to the same range without placing it (``nn/inspect.py``), so the two halves name
    one set of expert tensors per rank. They are derived independently and compared in
    :func:`shard_component` rather than one being made from the other, which is what leaves that
    comparison able to catch a disagreement at all.
    """
    from ..nn import MoE as NnMoE

    return {
        ns: int(block.mlp.num_experts) for ns, block in component_rows(model).items() if isinstance(block.mlp, NnMoE)
    }


def component_shard_plan(
    model: nn.Module, placement: Placement, table: Mapping[str, LogicalTensor] | None = None
) -> dict[str, LocalSpec]:
    """``logical FQN -> LocalSpec`` for this rank, over the tensors the tree registers."""
    return PlanFacts.of_component(model, table).plan(placement)


def component_weights_module(model: nn.Module):
    """The ``weights.py`` beside the module this model's class is defined in.

    A model folder is ``config.py`` / ``model.py`` / ``weights.py``, and the checkpoint vocabulary
    of the model in hand is the one in ITS folder. Resolved from ``type(model).__module__`` rather
    than from a registry keyed on a model id, because the object is already the answer: two
    checkpoints of one family build the same class out of the same folder and read the same
    ``weights.py``, and a folder whose model this is not cannot be reached this way at all.
    """
    import importlib

    package = type(model).__module__.rpartition(".")[0]
    try:
        module = importlib.import_module(f"{package}.weights")
    except ImportError as exc:
        raise ShardError(
            f"{type(model).__name__} is defined in {type(model).__module__!r} and there is no "
            f"{package}.weights beside it: a component model's checkpoint vocabulary is its own "
            f"folder's, and this load has no way to say what an HF key means"
        ) from exc
    missing = [n for n in ("hf_dialect_map", "hf_value_transforms", "hf_key_to_logical") if not hasattr(module, n)]
    if missing:
        raise ShardError(f"{package}.weights does not define {missing}; that is the checkpoint-vocabulary surface")
    return module


def component_load_vocabulary(model: nn.Module, *, weights_module=None) -> LoadVocabulary:
    """The checkpoint vocabulary of an UNPLACED, UNSLICED component tree.

    Derived before ``place`` and before the pipeline cut, and this is not an ordering preference.
    ``hf_dialect_map`` walks the rows it is given and numbers them as it goes, so a sliced tree
    would name stage 1's first row ``lm.layers.0``; and a placed mixture has already dropped the
    experts another EP rank owns, which the folder's own map refuses to describe. Either would
    produce a rename table that covers a model nobody is loading, so the map is taken from the whole
    meta tree and the per-rank narrowing is left where it belongs -- the plan.
    """
    from ..nn import Attention as NnAttention
    from ..nn import inventory

    module = component_weights_module(model) if weights_module is None else weights_module
    dmap = module.hf_dialect_map(model)
    rows = component_rows(model)

    def heads_at(ns: str) -> int | None:
        mixer = getattr(rows.get(ns), "mixer", None)
        return mixer.heads if isinstance(mixer, NnAttention) else None

    return LoadVocabulary(
        dialect=dmap,
        key_to_logical=module.hf_key_to_logical,
        transforms=module.hf_value_transforms(model),
        table=dict(inventory(model).tensors),
        gqa_groups=_gqa_groups_of(dmap, heads_at),
    )


def slice_component_stage(model: nn.Module, stage_rows: StageRows) -> None:
    """Keep only one pipeline stage's modules of a component tree (cf. :func:`slice_stage`).

    The surviving rows keep their ORIGINAL indices as ``ModuleList`` keys, exactly as the incumbent
    cut does, so a stage's logical names are the names the whole model gave those rows and a
    checkpoint key still finds its tensor on the stage that holds it.
    """
    layers = list(model.lm.layers)
    rows = stage_rows.rows
    if rows.step != 1 or rows.start < 0 or rows.stop > len(layers) or rows.start > rows.stop:
        raise ShardError(f"stage rows [{rows.start}, {rows.stop}) exceed the tree ({len(layers)} rows)")
    local = nn.ModuleList()
    for index in rows:
        local._modules[str(index)] = layers[index]
    model.lm.layers = local
    if not stage_rows.pre:
        model.lm.embed = None
    if not stage_rows.post:
        model.lm.final_norm = None
        model.lm.head = None
        model.mtp = nn.ModuleList()


def _refuse_component_context_parallel(model: nn.Module, placement: Placement) -> None:
    """The CP admission rule of :func:`_refuse_context_parallel_rows`, asked of the tree."""
    if placement.cp.size == 1:
        return
    from ..nn import GDN as NnGDN
    from ..nn import MoE as NnMoE
    from ..nn import Attention as NnAttention

    problems = []
    for ns, block in component_rows(model).items():
        if isinstance(block.mixer, NnGDN):
            problems.append(f"{ns} is GDN (recurrent state and conv halo cross the CP cut)")
        elif not isinstance(block.mixer, NnAttention):
            problems.append(f"{ns} is {type(block.mixer).__name__} (only attention.core.gqa is wrapped)")
        if isinstance(block.mlp, NnMoE):
            problems.append(f"{ns} is MoE (expert dispatch under a CP-cut token set is unqualified)")
    if problems:
        raise ShardError(
            f"context parallelism (cp={placement.cp.size}) is admitted for dense softmax-attention models only: "
            + "; ".join(problems[:4])
            + (f"; and {len(problems) - 4} more" if len(problems) > 4 else "")
        )


def validate_component_placement(model: nn.Module, placement: Placement) -> dict[str, Any]:
    """:func:`validate_placement` for a PLACED component tree: the same facts, read off the slots.

    The leaf half is identical and shared. The expert half cannot be: there is no ``OpTable`` whose
    ``moe.combine`` entry to compare, so the impl is read off each mixture's own resolved slot --
    which is the impl that will actually run -- and judged against the same twin class, whose
    membership IS the claim that a token's k contributions fold the same way at every EP layout.

    The ``row_parallel`` leaf pins have no counterpart here BY CONSTRUCTION rather than by omission:
    ``nn/_seams.py`` builds that binding FROM this placement, so the pin and the ``Placement`` are
    one value and cannot disagree. The incumbent compares them because its table was assembled by a
    host before the placement existed.
    """
    facts, problems = _validate_leaf_plan(placement)
    xp = expert_parallel(placement)
    if xp.ep > 1:
        if placement.ep.group is None:
            problems.append("ep>1 needs Placement.ep.group (shard() never creates groups: host-owned handles)")
        from ..nn import resolved_ops

        members = combine_twin_members()
        for site, slots in resolved_ops(model).items():
            combine = slots.get("combine")
            if combine is None or combine.impl in members:
                continue
            problems.append(
                f"{site}.combine is bound to {combine.impl!r}, which is not a member of twin class "
                f"{COMBINE_TWIN_CLASS!r} (members: {sorted(members)}); EP invariance IS that class's claim -- "
                f"a token's k contributions folded over ascending GLOBAL expert ids in an fp32 accumulator, "
                f"one narrowing at the end -- and an impl outside it may fold a different order at a "
                f"different EP layout"
            )
    if problems:
        raise ShardError(
            "shard() refuses a Placement whose reduction plan disagrees with the composition entry (a host "
            "cannot change reduction order without rotating numerical_policy): " + "; ".join(problems)
        )
    return facts


def shard_component(
    model: nn.Module,
    placement: Placement,
    *,
    device,
    weights: str | Mapping[str, torch.Tensor] | None = None,
    stage_rows: StageRows | None = None,
    weights_module=None,
) -> nn.Module:
    """Plan, place, materialize and load an ``isoexec.nn`` model at ``placement`` -- the component
    tier's :func:`shard`.

    The order is the whole content of this function and every step of it is load-bearing:

    1. the checkpoint vocabulary, off the WHOLE meta tree (see :func:`component_load_vocabulary`);
    2. the pipeline cut, which renames nothing;
    3. the PLAN, over this stage's logical tensors and still including the experts another EP rank
       owns -- those rows are how the loader charges a checkpoint key to its owner;
    4. ``nn.place``: the one resolution walk. It derives activation geometry, installs the seams and
       narrows every mixture to the experts this rank HOLDS -- the rows it places and, through
       ``narrow_held``, the ones it deliberately does not (Qwen3.5's MTP row: loaded, sharded and
       synced, executed by neither host) -- so everything after it sees this rank's tree;
    5. localization to local shapes, for the tensors the plan says this rank holds;
    6. allocation, then the load, then the two host-installed fusions.

    Steps 4 and 5 are in that order because the prune is a placement act and the localization is a
    plan act: a parameter localized first would be re-registered on a module ``place`` then deletes,
    and a tree placed after localization would derive its head counts from shapes that had already
    been divided once.
    """
    from ..nn import inventory, place

    if getattr(model, "placement", None) is not None:
        raise ShardError("the model is already sharded (the shard transform is applied once, to the meta model)")
    _refuse_component_context_parallel(model, placement)
    vocabulary = component_load_vocabulary(model, weights_module=weights_module)
    # The WHOLE model's plan facts, read here for the same reason the vocabulary above is: this is
    # the last moment the tree describes the model rather than this rank's share of it. A weight
    # sync plans a DESTINATION over them (`sync/weights.destination_plan`), and that plan has to
    # cover every stage's tensors -- a pipeline gather slices names this stage never held. The
    # incumbent tier reads the same three facts off its `ModelConfig`, which the cut never touched.
    plan_facts = PlanFacts.of_component(model)
    if stage_rows is not None:
        slice_component_stage(model, stage_rows)
    logical = dict(inventory(model).tensors)
    plan = component_shard_plan(model, placement, logical)

    sites = place(model, placement)
    facts = validate_component_placement(model, placement)

    held = {name: spec for name, spec in plan.items() if spec.ep_local}
    have = {name for name, _ in model.named_parameters()}
    if have != set(held):
        missing, extra = sorted(set(held) - have), sorted(have - set(held))
        raise ShardError(
            "the placed tree's parameters and the shard plan are not the same set (one LocalSpec per "
            f"logical tensor this rank holds). In the plan but not on the tree: {missing[:4]}; on the "
            f"tree but not in the plan: {extra[:4]}" + ("" if stage_rows is None else f" (stage_rows={stage_rows})")
        )
    _localize_parameters(model, held)
    if placement.side == "trainer":
        replicated = sorted(n for n, s in plan.items() if s.policy == "replicate")
        if replicated:
            raise ShardError(
                f"{len(replicated)} parameter(s) planned as below-units REPLICATE on a trainer, e.g. "
                f"{replicated[:3]}: tp // units ranks would hold the same bytes and each compute a "
                "different partial gradient for them, with no reduction over that subgroup anywhere. "
                "Decision 1 splits instead; this is unreachable by construction and is asserted so."
            )
    model.to_empty(device=device)

    report: dict[str, Any] = {
        "placement": {
            "tp": placement.tp.size,
            "ep": placement.ep.size,
            "dp": placement.dp.size,
            "pp": placement.pp.size,
            "cp": placement.cp.size,
            "side": placement.side,
            "sp": bool(getattr(placement, "sp", False)),
            **facts,
        },
        "placed_sites": len(sites),
        "rebound": False,  # the tier has no table to rebind: `place` resolved the placement's seams
    }
    if stage_rows is not None:
        report["stage_rows"] = {
            "rows": [stage_rows.rows.start, stage_rows.rows.stop],
            "pre": stage_rows.pre,
            "post": stage_rows.post,
        }
    model.placement = placement
    model.shard_plan = plan
    # This tier's answer to `PlanFacts`, beside the two other facts a sharded model carries about
    # itself. A `Stack` needs no such attribute: its `cfg` IS a `ModelConfig`.
    model.plan_facts = plan_facts
    model.shard_report = report
    if weights is not None:
        report.update(load_weights(model, plan, weights, vocabulary=vocabulary))
    else:
        report["loaded"] = 0
    # The two host-installed fusions. `load()` attaches them on the incumbent path; without them the
    # component tree reads `packed_proj is None` / no packed experts and takes the unfused route --
    # the same bits, more launches -- which nothing downstream would report.
    report["packed_expert_layers"] = _attach_packed_experts(model)
    report["packed_proj_sites"] = _attach_packed_proj(model)
    return model


def sum_over_tp_grads(model: Stack, *, grad_of: Callable[[Any], Any] | None = None) -> int:
    """Sum gradients over TP for parameters whose declarations require it."""
    import torch.distributed as dist
    from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

    placement = getattr(model, "placement", None)
    plan = getattr(model, "shard_plan", None)
    if placement is None or plan is None:
        raise ShardError("sum_over_tp_grads needs a model that went through shard()")
    if placement.tp.size == 1:
        return 0
    read = (lambda p: p.grad) if grad_of is None else grad_of
    by_kind: dict[tuple[Any, Any], list[torch.Tensor]] = {}
    n = 0
    for name, p in model.named_parameters():
        spec = plan.get(name)
        if spec is None or spec.axis.reduce != "sum_over_tp":
            continue
        g = read(p)
        if g is None:
            continue
        by_kind.setdefault((g.dtype, g.device), []).append(g)
        n += 1
    for grads in by_kind.values():
        if len(grads) == 1:
            dist.all_reduce(grads[0], op=dist.ReduceOp.SUM, group=placement.tp.group)
            continue
        flat = _flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=placement.tp.group)
        for g, synced in zip(grads, _unflatten_dense_tensors(flat, grads)):
            g.copy_(synced)
    return n


def local_state_shape(spec: StateSpec, tp: int, rank: int = 0) -> tuple[int, ...]:
    """``spec.shape`` with its sharded dim divided exactly the way ``shard()`` divides the parameters
    that feed it -- the same ``colwise_ranges`` call and the same below-units policy, so a rank's
    cache and its projections cannot disagree about how many heads it holds."""
    if spec.shard.kind == "replicated" or tp == 1:
        return tuple(spec.shape)
    if spec.shard.kind != "col":
        raise ShardError(f"state {spec.name!r}: a cache shards along its head axis; {spec.shard.kind!r} has no meaning")
    d = spec.shard.dim if spec.shard.dim is not None else 0
    out = list(spec.shape)
    # Replicated parameters retain their full declared shape on both runtimes.
    out[d] = ranges_extent(
        colwise_ranges(
            out[d],
            tp,
            rank,
            stride=spec.shard.stride,
            units=spec.shard.units,
            below_units="replicate",
        )
    )
    return tuple(out)


def sharded_state_shapes(model: Stack) -> dict[str, dict[str, tuple[int, ...]]]:
    """``{layer ns: {state name: LOCAL shape}}`` -- each declared ``StateSpec`` divided per this
    rank's units."""
    from ..common.state import state_specs

    placement = getattr(model, "placement", None)
    if placement is None:
        raise ShardError("model is not sharded")
    tp, rank = placement.tp.size, placement.tp.rank
    return {ns: {s.name: local_state_shape(s, tp, rank) for s in specs} for ns, specs in state_specs(model.cfg).items()}


__all__ = [
    "ShardError",
    "LocalSpec",
    "ExpertParallel",
    "colwise_ranges",
    "below_units_policy",
    "BELOW_UNITS_MODES",
    "BELOW_UNITS_ROW_KINDS",
    "segmented_ranges",
    "expert_range",
    "replica_ranks",
    "units_replicate",
    "slice_ranges",
    "assemble_full",
    "PlanFacts",
    "shard_plan",
    "plan_tensors",
    "row_kinds_of",
    "expert_counts_of",
    "StageRows",
    "stage_names",
    "expert_parallel",
    "placement_spec_of",
    "validate_placement",
    "load_sharded_weights",
    "make_row_parallel",
    "make_row_parallel_partial",
    "make_vocab_parallel_embed",
    "make_expert_reduce",
    "combine_owns_reductions",
    "make_expert_parallel",
    "make_ep_combine",
    "token_shard",
    "make_tree_all_reduce",
    "ep_routing_census",
    "expert_data_parallel_degree",
    "expert_data_parallel_refusal",
    "ep_routing_census_state",
    "sharded_op_table",
    "EP_WIRE_DTYPE",
    "trivial_placement",
    "placement_from_spec",
    "shard",
    "shard_meta",
    "materialize",
    "load",
    "LoadVocabulary",
    "load_weights",
    "config_load_vocabulary",
    "component_load_vocabulary",
    "component_rows",
    "component_row_kinds",
    "component_expert_counts",
    "component_shard_plan",
    "component_weights_module",
    "slice_component_stage",
    "validate_component_placement",
    "shard_component",
    "sum_over_tp_grads",
    "local_state_shape",
    "sharded_state_shapes",
    "HF_DIALECT_NAME",
    "COMBINE",
    "COMBINE_TWIN_CLASS",
    "SEAM_ROW_PARALLEL",
    "SEAM_N_LEAVES",
    "SEAM_GROUP",
    "SEAM_OWNER_GROUP",
]
