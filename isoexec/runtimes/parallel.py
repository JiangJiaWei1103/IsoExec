"""Plan, shard, load, and bind models using a shared placement transform."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence, TypedDict, cast

import torch
import torch.nn as nn

from isoexec.schema import LogicalTensor, sub_tensor_table
from isoexec.models.qwen3_5_35b_a3b.weights import (
    HF_DIALECT_NAME,
    ONES_TO_ZERO_CENTERED,
)
from isoexec.ops.collectives.tp_bytes import make_vocab_parallel_embed
from isoexec.ops.collectives.tp_tree import (
    make_row_parallel,
    make_row_parallel_partial,
    make_tree_all_reduce,
)
from isoexec.ops.moe import expert_parallel as _expert_parallel

# Expert-parallel movement is shared by components and runtime placement.
from isoexec.ops.moe.expert_parallel import (
    EP_WIRE_DTYPE,
    SEAM_N_LEAVES,
    ep_routing_census,
    ep_routing_census_state,
    token_shard,
)
from isoexec.schema import GDN as GdnSpec
from isoexec.schema import (
    Attn,
    Axis,
    DialectMap,
    ModelConfig,
    MLA,
    Mlp,
    PackingRecipe,
    Placement,
    PlacementSpec,
    ShardAxis,
    ShardError,
    StateSpec,
    TensorPlanMetadata,
    TieDecl,
    ties_for,
    col,
    layer_ns,
    n_decoder,
    row,
)
from isoexec.schema.run import LEAF_DTYPES
from isoexec.storage import (
    CheckpointStore as _Store,
    attach_packed_experts as _attach_packed_experts,
    attach_packed_proj as _attach_packed_proj,
    localize_parameters as _localize_parameters,
    parameter_owner as _param_owner,
)

# Keyword-only seams a host binding exposes so shard() can hand it a collective. A binding that
# lacks the seam at TP>1 is refused by name (never silently run at TP=1 numerics).
SEAM_ROW_PARALLEL = "row_parallel"  # moe.shared_expert: the fc2 K-reduction callable
# SEAM_N_LEAVES (moe.expert_mlp: the leaves this rank folds, G // ETP) is imported above: the
# wrapper that binds it lives beside the family now, and one name cannot drift from itself.

#: The EP routing tally the campaign evidence sink reads. It is the ops module's dict, bound here
#: rather than copied, so a reset through either name resets the one counter that exists.
_EP_CENSUS = _expert_parallel._EP_CENSUS
_EP_CENSUS_ENV = _expert_parallel._EP_CENSUS_ENV
SEAM_GROUP = "group"  # logprobs.log_softmax: the vocab-parallel process group
# moe.shared_expert: the fc1 input wire (identity forward, TP sum backward). Only the fc1 -- the
# replicated gate GEMM's dx is already complete.
SEAM_TP_COPY = "tp_copy"
# Pass the expert group to the owner combine for both routed and shared reductions.
SEAM_OWNER_GROUP = "owner_group"

#: The op id whose impl the expert-parallel invariance check judges.
COMBINE = "moe.combine"

# Qualified combine implementations preserve ascending global-expert fp32
# accumulation with one final narrowing. Check registry twin-class membership.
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
    """Do ``tp // units`` ranks hold the same bytes of this dim? Only under the replicate policy."""
    return policy == "replicate" and units is not None and tp > 1 and units < tp


def replica_ranks(tp: int, units: int | None, policy: str = "replicate") -> tuple[int, ...]:
    """One representative rank per distinct shard (all ranks unless units replicate)."""
    if not units_replicate(tp, units, policy):
        return tuple(range(tp))
    assert units is not None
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
    """Rebuild the full logical tensor from per-rank local shards (rank -> tensor). Handles stride,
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
    """How this rank holds one logical tensor: the declared axis, the effective sharded dim and the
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
            return ((0, self.full_shape[0] if self.full_shape else 1),)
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
        """This rank's local tensor out of a full-shape source."""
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


def _rows_by_ns(cfg: ModelConfig) -> dict[str, tuple[Attn | GdnSpec | MLA, Mlp]]:
    """``{layer namespace: (mixer, mlp)}`` -- the row a logical parameter name belongs to."""
    return {layer_ns(cfg, i): layer for i, layer in enumerate(cfg.layers)}


def row_kinds_of(cfg: ModelConfig) -> dict[str, str]:
    """``{layer namespace: "gdn" | "attn"}`` -- the below-units policy's half of a row's identity."""
    return {ns: ("gdn" if isinstance(mixer, GdnSpec) else "attn") for ns, (mixer, _) in _rows_by_ns(cfg).items()}


def expert_counts_of(cfg: ModelConfig) -> dict[str, int]:
    """``{layer namespace: global routed-expert count}`` for every mixture row and no other."""
    return {ns: int(mlp.num_experts) for ns, (_, mlp) in _rows_by_ns(cfg).items() if mlp.is_moe}


def _row_kind(row_kinds: Mapping[str, str], name: str) -> str:
    """Identify the attention, GDN, or other row owning a logical tensor."""
    head, sep, _ = name.partition(".mixer.")
    if not sep:
        return "other"
    return row_kinds.get(head, "attn")


class _LocalSpecBase(TypedDict):
    name: str
    full_shape: tuple[int, ...]
    axis: ShardAxis
    dtype: str
    tp: int


@dataclass(frozen=True)
class PlanFacts:
    """Logical tensor inventory, row kinds and expert counts used to plan a model at source and
    destination placements. Adapters read these facts from schema configuration or a whole
    component tree.
    """

    #: ``{logical FQN: LogicalTensor}`` at global shape. Whether that is the whole model or one
    #: pipeline stage is the caller's statement, and a weight sync needs the whole model: the
    #: destination plan says where any stage's tensor sits at the destination placement.
    table: Mapping[str, LogicalTensor]
    #: ``{layer namespace: "gdn" | "attn"}`` -- the below-units policy's half of a row's identity.
    row_kinds: Mapping[str, str]
    #: ``{layer namespace: GLOBAL routed-expert count}`` for the mixture rows and no other.
    expert_counts: Mapping[str, int]
    tensor_metadata: Mapping[str, TensorPlanMetadata] = field(default_factory=dict)

    @classmethod
    def of_config(cls, cfg: ModelConfig, table: Mapping[str, LogicalTensor] | None = None) -> "PlanFacts":
        """The facts of a ``ModelConfig`` fold -- the incumbent tier's adapter."""
        return cls(sub_tensor_table(cfg) if table is None else table, row_kinds_of(cfg), expert_counts_of(cfg))

    @classmethod
    def of_component(cls, model: nn.Module, table: Mapping[str, LogicalTensor] | None = None) -> "PlanFacts":
        """Read plan facts from an unplaced, uncut model when global shapes are required. Expert
        counts remain global even after placement.
        """
        from isoexec.nn import inventory

        return cls(
            dict(inventory(model).tensors) if table is None else table,
            component_row_kinds(model),
            component_expert_counts(model),
        )

    def plan(self, placement: Placement) -> dict[str, LocalSpec]:
        """``logical FQN -> LocalSpec`` at ``placement``. Pure: no tensors, no groups."""
        return plan_tensors(self.table, placement, row_kinds=self.row_kinds, expert_counts=self.expert_counts,
                            tensor_metadata=self.tensor_metadata)


def shard_plan(
    cfg: ModelConfig, placement: Placement, table: Mapping[str, LogicalTensor] | None = None
) -> dict[str, LocalSpec]:
    """``logical FQN -> LocalSpec`` for this rank. Pure: no tensors, no groups."""
    return PlanFacts.of_config(cfg, table).plan(placement)


def axis_local_spec(
    name: str,
    full_shape: tuple[int, ...],
    axis: ShardAxis,
    dtype: str,
    *,
    tp: int,
    rank: int,
    side: str,
    kind: str,
) -> LocalSpec:
    """Plan one replicated, column, or row tensor of ``full_shape`` for ``rank`` of ``tp``.

    Units below ``tp`` follow ``below_units_policy(side, kind)``. Segmented axes reject a stride
    because ``segmented_ranges`` has no strided form.
    """
    base: _LocalSpecBase = {"name": name, "full_shape": tuple(full_shape), "axis": axis, "dtype": dtype, "tp": tp}
    if axis.kind == "replicated":
        return LocalSpec(dim=None, ranges=((0, full_shape[0] if full_shape else 1),), **base)
    if axis.kind not in ("col", "row"):
        raise ShardError(f"{name}: ShardAxis({axis.kind}) is not a replicated, column, or row axis")
    if axis.dim is None:
        raise ShardError(f"{name}: ShardAxis({axis.kind}) needs a dim")
    if axis.kind == "row" and (axis.units is not None or axis.segments is not None):
        raise ShardError(f"{name}: units / segments are a col (output-row) rule, not a K-dim rule")
    if axis.segments is not None:
        if axis.stride != 1:
            raise ShardError(f"{name}: segmented axes do not support stride={axis.stride}")
        if sum(size for size, _ in axis.segments) != full_shape[axis.dim]:
            raise ShardError(f"{name}: declared segments {axis.segments} do not sum to dim {axis.dim} of {full_shape}")
        # Shard GDN convolution segments by their own head counts; no partial-head gather is available.
        below = any(u is not None and u < tp for _, u in axis.segments)
        seg_pol = below_units_policy(side, kind) if below else None
        return LocalSpec(
            dim=axis.dim,
            ranges=segmented_ranges(axis.segments, tp, rank, below_units=seg_pol or "refuse"),
            segments=axis.segments,
            policy=seg_pol,
            **base,
        )
    # Split attention KV units only when the matching gather exists; reject unsupported GDN splits.
    pol = below_units_policy(side, kind) if (axis.units is not None and axis.units < tp) else None
    return LocalSpec(
        dim=axis.dim,
        ranges=colwise_ranges(full_shape[axis.dim], tp, rank, stride=axis.stride, units=axis.units,
                              below_units=pol or "refuse"),
        stride=axis.stride,
        units=axis.units,
        policy=pol,
        **base,
    )


def plan_tensors(
    table: Mapping[str, LogicalTensor],
    placement: Placement,
    *,
    row_kinds: Mapping[str, str],
    expert_counts: Mapping[str, int],
    tensor_metadata: Mapping[str, TensorPlanMetadata] | None = None,
) -> dict[str, LocalSpec]:
    """Plan local shards from global logical tensors and row facts.

    ``row_kinds`` maps row namespaces to mixer kind, defaulting to attention outside declared
    rows. ``expert_counts`` maps mixture namespaces to global routed-expert counts; an expert
    tensor without a count is rejected. Explicit ``tensor_metadata`` replaces path-based
    inference for each supplied tensor; omitted entries retain the V1 naming rules.
    """
    tp, rank = placement.tp.size, placement.tp.rank
    xp = expert_parallel(placement)
    out: dict[str, LocalSpec] = {}
    for name, t in table.items():
        ax = t.shard
        metadata = None if tensor_metadata is None else tensor_metadata.get(name)
        kind = _row_kind(row_kinds, name) if metadata is None else metadata.kind
        if kind not in BELOW_UNITS_ROW_KINDS:
            raise ShardError(f"{name}: unknown tensor kind {kind!r}")
        base: _LocalSpecBase = {"name": name, "full_shape": tuple(t.shape), "axis": ax, "dtype": t.dtype, "tp": tp}
        if ax.kind in ("replicated", "col", "row"):
            out[name] = axis_local_spec(name, tuple(t.shape), ax, t.dtype, tp=tp, rank=rank,
                                        side=placement.side, kind=kind)
        elif ax.kind == "expert":
            if metadata is None:
                eid = _expert_id(name)
                if eid is None:
                    raise ShardError(f"{name}: ShardAxis('expert') on a tensor without an .experts.{{e}}. segment")
                e, role = eid
                ns = name.split(".mlp.experts.")[0]
                num_experts = expert_counts.get(ns)
                if num_experts is None:
                    raise ShardError(f"{name}: expert tensor outside a mixture row")
                tp_axis = _EXPERT_ROLE_AXIS.get(role)
                if tp_axis is None:
                    raise ShardError(f"{name}: unknown expert role {role!r} (fc1 col / fc2 row are the ETP axes)")
            else:
                e, num_experts, tp_axis = metadata.expert_id, metadata.num_experts, metadata.expert_axis
                if e is None or num_experts is None or tp_axis is None:
                    raise ShardError(f"{name}: expert metadata requires expert_id, num_experts and expert_axis")
                if num_experts < 1 or not 0 <= e < num_experts:
                    raise ShardError(f"{name}: expert id {e} outside {num_experts} experts")
                if (tp_axis.kind not in ("col", "row") or tp_axis.units is not None
                        or tp_axis.segments is not None or tp_axis.stride != 1):
                    raise ShardError(f"{name}: expert_axis must be an unsegmented col or row axis with stride 1")
            if tp_axis.dim is None or not 0 <= tp_axis.dim < len(t.shape):
                raise ShardError(f"{name}: expert_axis needs a dimension within tensor shape {t.shape}")
            lo, hi = expert_range(num_experts, xp.ep, xp.ep_rank)
            ranges = colwise_ranges(t.shape[tp_axis.dim], xp.etp, xp.etp_rank)
            held = lo <= e < hi
            expert_base: _LocalSpecBase = {**base, "tp": xp.etp}
            if not held:
                # Remove unowned expert storage rather than merely skipping its checkpoint load.
                out[name] = LocalSpec(dim=0, ranges=(), expert_id=e, ep_local=False, **expert_base)
            else:
                out[name] = LocalSpec(
                    dim=tp_axis.dim if xp.etp > 1 else None,
                    ranges=ranges if xp.etp > 1 else ((0, t.shape[0]),),
                    expert_id=e,
                    ep_local=True,
                    **expert_base,
                )
        else:
            raise ShardError(f"{name}: unknown ShardAxis.kind {ax.kind!r}")
    return out


# Validate placement against the resolved operator requirements.


def combine_twin_members() -> frozenset[str]:
    """Read members of the qualified combine twin class from the registry. Reject an empty class
    rather than admitting unknown implementations.
    """
    from isoexec.core.registry_build import build_registry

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


def _validate_leaf_plan(placement: Placement, *, fc2_leaves: int | None = None) -> tuple[dict[str, Any], list[str]]:
    """Validate placement-only leaf constraints and return ``(facts, problems)``. Malformed leaf
    counts, dtypes and incompatible TP degrees raise immediately; binding-dependent mismatches
    are collected.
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


# Apply local parameter shapes and module dimensions.


# Read checkpoint slices using the declared packing and shard layout.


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
    which is either flat (same ndim) or stacked 3-D ``[E, block, ...]`` (see the checkpoint mapping)."""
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
    """Checkpoint key meanings, packing and transforms supplied by the model family. The shared
    loader applies this vocabulary to the local shard plan.
    """

    #: The rename table and packing recipes of the checkpoint dialect.
    dialect: DialectMap
    #: ``(hf_key, dialect) -> logical targets``; ``None`` for a known-and-ignored key.
    key_to_logical: Callable[[str, DialectMap], tuple[str, ...] | None]
    #: ``{logical FQN: transform id}`` where the stored value is not the held value.
    transforms: Mapping[str, str]
    #: ``{logical FQN: LogicalTensor}`` at global shape -- the member shapes a recipe splits into.
    table: Mapping[str, LogicalTensor]
    #: ``{recipe physical name: q-head group count}`` for the ``gqa_grouped`` recipes and no others.
    gqa_groups: Mapping[str, int]
    ties: tuple[TieDecl, ...] = ()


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
    from isoexec.models.v1.registry import weight_dialect_for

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
        ties=tuple(ties_for(cfg)),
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
                if any(hf_key.startswith(prefix) for prefix in dialect.ignored_prefixes):
                    ignored.append(hf_key)
                    continue
                targets = key_to_logical(hf_key, dialect)
                if targets is None:
                    ignored.append(hf_key)
                    continue
                name = by_hf[hf_key]
                # A pipeline stage may hold only a declared alias of the
                # checkpoint owner. Resolve that real local storage before
                # stage filtering; do not invent another checkpoint key.
                local_aliases = [alias for tie in vocabulary.ties
                                 if (tie.logical if tie.owner == "first" else tie.owner) == name
                                 for alias in (tie.logical, *tie.aliases) if alias in plan]
                alias = local_aliases[0] if name not in plan and len(local_aliases) == 1 else name
                if alias != name:
                    if name in recipes or len(targets) != 1:
                        raise ShardError(f"{hf_key}: packed cross-stage tied aliases require an explicit load recipe")
                    targets = (alias,)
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
                    spec = plan[alias]
                    if not spec.ep_local:
                        skipped_ep.append(alias)
                        loaded[alias] = hf_key
                        continue
                    pieces = {alias: _read_plain(spec, reader, src_shape)}
                for lname, t in pieces.items():
                    p = params[lname]
                    if tuple(t.shape) != tuple(p.shape):
                        raise ShardError(f"{lname}: HF {hf_key} slice {tuple(t.shape)} != local {tuple(p.shape)}")
                    tr = transforms.get(name if lname == alias else lname)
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
    # A checkpoint shipping no mtp.* tensors (the tiny oracle checkpoints) leaves the MTP row zero-filled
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


def stage_rows_of(model: nn.Module) -> StageRows | None:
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
    """Return the whole model's ordered decoder namespaces. Component models use PlanFacts captured
    before the pipeline cut; MTP rows are excluded and handled by their own prefix.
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

    ``rows`` is the whole model's decoder-row namespaces in row order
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
    from isoexec.schema.kinds import sites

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


# Component transforms share plan and load arithmetic; components own placement
# geometry, communication seams and expert pruning.


def component_rows(model: nn.Module) -> dict[str, nn.Module]:
    """Return every DecoderBlock by module namespace, including held MTP rows. Module traversal
    preserves the logical tensor paths independently of model-folder layout.
    """
    from isoexec.nn import DecoderBlock

    return {path: mod for path, mod in model.named_modules() if isinstance(mod, DecoderBlock)}


def component_row_kinds(model: nn.Module) -> dict[str, str]:
    """``{layer namespace: "gdn" | "attn"}`` read off each row's mixer (cf. :func:`row_kinds_of`)."""
    from isoexec.nn import GDN as NnGDN

    return {ns: ("gdn" if isinstance(block.mixer, NnGDN) else "attn") for ns, block in component_rows(model).items()}


def component_expert_counts(model: nn.Module) -> dict[str, int]:
    """Return global expert counts for every mixture row, including MTP. Counts remain global after
    pruning; build the plan before placement so it also accounts for experts owned by other
    ranks.
    """
    from isoexec.nn import MoE as NnMoE

    return {
        ns: int(block.mlp.num_experts) for ns, block in component_rows(model).items() if isinstance(block.mlp, NnMoE)
    }


def component_shard_plan(
    model: nn.Module, placement: Placement, table: Mapping[str, LogicalTensor] | None = None
) -> dict[str, LocalSpec]:
    """``logical FQN -> LocalSpec`` for this rank, over the tensors the tree registers."""
    return PlanFacts.of_component(model, table).plan(placement)


def component_weights_module(model: nn.Module):
    """Load the checkpoint mapping owned by the component model's family."""
    import importlib

    package = type(model).__module__.rpartition(".")[0]
    try:
        module = importlib.import_module(f"{package}.component_weights")
    except ImportError as exc:
        raise ShardError(
            f"{type(model).__name__} is defined in {type(model).__module__!r} and there is no "
            f"{package}.component_weights beside it: a component model's checkpoint vocabulary is its own "
            f"folder's, and this load has no way to say what an HF key means"
        ) from exc
    missing = [n for n in ("hf_dialect_map", "hf_value_transforms", "hf_key_to_logical") if not hasattr(module, n)]
    if missing:
        raise ShardError(f"{package}.component_weights does not define {missing}; that is the checkpoint-vocabulary surface")
    return module


def component_load_vocabulary(model: nn.Module, *, weights_module=None) -> LoadVocabulary:
    """Build checkpoint vocabulary from the unplaced, unsliced meta tree. Slicing would renumber
    enumerated rows, and EP pruning would omit checkpoint experts.
    """
    from isoexec.nn import Attention as NnAttention
    from isoexec.nn import inventory

    module = component_weights_module(model) if weights_module is None else weights_module
    whole = inventory(model)
    dmap = module.hf_dialect_map(model)
    rows = component_rows(model)

    def heads_at(ns: str) -> int | None:
        mixer = getattr(rows.get(ns), "mixer", None)
        return mixer.heads if isinstance(mixer, NnAttention) else None

    return LoadVocabulary(
        dialect=dmap,
        key_to_logical=module.hf_key_to_logical,
        transforms=module.hf_value_transforms(model),
        table=component_alias_table(model, whole),
        gqa_groups=_gqa_groups_of(dmap, heads_at),
        ties=whole.ties,
    )


def component_alias_table(model: nn.Module, whole) -> dict[str, LogicalTensor]:
    """Include declared alias geometry for independently allocated PP holders."""
    from isoexec.nn.inspect import declared_axes
    axes = declared_axes(model)
    table = dict(whole.tensors)
    for tie in whole.ties:
        owner = table[tie.logical]
        for alias in tie.aliases:
            table[alias] = dataclasses.replace(owner, name=alias, shard=axes[alias])
    return table


def slice_component_stage(model: nn.Module, stage_rows: StageRows) -> None:
    """Keep one pipeline stage while preserving original ModuleList row keys and logical tensor
    names.
    """
    lm = model.get_submodule("lm")
    layers = list(cast(nn.ModuleList, lm.get_submodule("layers")))
    rows = stage_rows.rows
    if rows.step != 1 or rows.start < 0 or rows.stop > len(layers) or rows.start > rows.stop:
        raise ShardError(f"stage rows [{rows.start}, {rows.stop}) exceed the tree ({len(layers)} rows)")
    local = nn.ModuleList()
    for index in rows:
        local._modules[str(index)] = layers[index]
    setattr(lm, "layers", local)
    if not stage_rows.pre:
        setattr(lm, "embed", None)
    if not stage_rows.post:
        setattr(lm, "final_norm", None)
        setattr(lm, "head", None)
        model.mtp = nn.ModuleList()


def _refuse_component_context_parallel(model: nn.Module, placement: Placement) -> None:
    """The CP admission rule of :func:`_refuse_context_parallel_rows`, asked of the tree."""
    if placement.cp.size == 1:
        return
    from isoexec.nn import GDN as NnGDN
    from isoexec.nn import MoE as NnMoE
    from isoexec.nn import Attention as NnAttention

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
    """Validate shared leaf constraints and each mixture's resolved combine against its qualified
    twin class. Component row-parallel pins are constructed directly from placement.
    """
    facts, problems = _validate_leaf_plan(placement)
    xp = expert_parallel(placement)
    if xp.ep > 1:
        if placement.ep.group is None:
            problems.append("ep>1 needs Placement.ep.group (shard() never creates groups: host-owned handles)")
        from isoexec.nn import resolved_ops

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
    op_table=None,
) -> nn.Module:
    """Plan, place, materialize and load a component model.

    Capture checkpoint vocabulary before slicing; preserve original pipeline row keys; plan all
    stage tensors, including remote experts; then place and prune held experts before localizing
    shapes. Allocate and load local storage, then attach packing hooks. This order prevents
    double-localized geometry and partial checkpoint maps.
    """
    from isoexec.nn import inventory, place

    if getattr(model, "placement", None) is not None:
        raise ShardError("the model is already sharded (the shard transform is applied once, to the meta model)")
    _refuse_component_context_parallel(model, placement)
    vocabulary = component_load_vocabulary(model, weights_module=weights_module)
    # Capture global plan facts before pruning or slicing so destination weight-sync
    # plans can cover every stage's tensors.
    plan_facts = PlanFacts.of_component(model)
    if stage_rows is not None:
        slice_component_stage(model, stage_rows)
    logical = dict(inventory(model).tensors)
    plan = component_shard_plan(model, placement, logical)

    from isoexec.ops.table import OpTable

    table = OpTable() if op_table is None else op_table
    sites = place(model, placement, op_table=table)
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
    parameter_aliases = _localize_parameters(model, held)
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
    for alias, owner in parameter_aliases.items():
        owner_module, owner_attr = _param_owner(model, owner)
        alias_module, alias_attr = _param_owner(model, alias)
        alias_module._parameters[alias_attr] = owner_module._parameters[owner_attr]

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
        "rebound": False,  # placement binds component slots directly
    }
    if stage_rows is not None:
        report["stage_rows"] = {
            "rows": [stage_rows.rows.start, stage_rows.rows.stop],
            "pre": stage_rows.pre,
            "post": stage_rows.post,
        }
    setattr(model, "placement", placement)
    setattr(model, "shard_plan", plan)
    # This tier's answer to `PlanFacts`, beside the two other facts a sharded model carries about
    # itself. A `Stack` needs no such attribute: its `cfg` is a `ModelConfig`.
    setattr(model, "plan_facts", plan_facts)
    setattr(model, "shard_report", report)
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


def sum_over_tp_grads(model: nn.Module, *, grad_of: Callable[[Any], Any] | None = None) -> int:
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
    "axis_local_spec",
    "PlanFacts",
    "TensorPlanMetadata",
    "shard_plan",
    "plan_tensors",
    "row_kinds_of",
    "expert_counts_of",
    "StageRows",
    "stage_names",
    "expert_parallel",
    "placement_spec_of",
    "load_sharded_weights",
    "make_row_parallel",
    "make_row_parallel_partial",
    "make_vocab_parallel_embed",
    "token_shard",
    "make_tree_all_reduce",
    "ep_routing_census",
    "expert_data_parallel_degree",
    "expert_data_parallel_refusal",
    "ep_routing_census_state",
    "EP_WIRE_DTYPE",
    "trivial_placement",
    "placement_from_spec",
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
    "HF_DIALECT_NAME",
    "COMBINE",
    "COMBINE_TWIN_CLASS",
    "SEAM_ROW_PARALLEL",
    "SEAM_N_LEAVES",
    "SEAM_GROUP",
    "SEAM_OWNER_GROUP",
]
