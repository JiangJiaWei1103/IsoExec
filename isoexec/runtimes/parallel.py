"""``shard(model, placement)``: META MODEL -> SHARDED, MATERIALIZED, LOADED MODEL (design R1/A2',
04 section 1.1; 03 section 2.3), in three phases a host may also take separately --
``shard_meta`` (layout), ``materialize`` (storage), ``load`` (bytes).

The model is constructed layout-free on the meta device with full LOGICAL shapes. This module is the
ONE transform every host applies afterwards:

  1. ``shard_plan``: for every logical tensor consult its declared ``ShardAxis`` (the kind's
     vocabulary) and compute THIS rank's slice -- ``col``/``row`` with the Megatron strided
     convention, the below-units policy when TP exceeds the declared unit count (kv heads < TP),
     the GDN ``conv_w`` segment-wise split the axis declares, the EP filter to the contiguous
     global-id range ``[lo, hi)`` and, for expert tensors at ETP>1, the fc1-col / fc2-row
     expert-tensor-parallel split;
  2. re-create every parameter on meta at its LOCAL shape (names unchanged: ``named_parameters()``
     stays the logical FQN set) and divide the kind modules' head/dim counts;
  3. ``to_empty(device)`` -- materialize storage;
  4. load weights through ``dialect map o PackingRecipes o ShardAxis slice o EP filter`` reading only
     the needed slices of the HF safetensors (``get_slice``), applying the dialect's value
     transforms in fp32 before the cast to the held dtype;
  5. bind the contracted collectives: ``collectives.row_parallel`` = pik leaf-tree GEMM +
     ``tree_all_reduce`` under the Placement's plan (REFUSED when the plan disagrees with the
     composition entry's pins), the vocab-parallel embedding select, the TP-aware logprob chain, the
     shared-expert fc2 and the expert fc2 K-reduction (``G // ETP`` leaves + tree all-reduce of the
     fp32 expert rows before the k-order combine), and at EP>1 the EXPERT-PARALLEL combine: this rank
     dispatches each ``(token, selected global expert)`` route to the expert's OWNER by all-to-all
     (the dispatch itself sharded across the TP group so a replicated token is computed once), the
     owner runs it through the unchanged single-rank expert binding as a ``k == 1`` pseudo-batch, the
     fp32 rows return by all-to-all and are PLACED -- never added, so no cross-rank float arithmetic
     and no ``0.0 + -0.0`` hazard -- into the requester's ``[T_local*k, H]`` buffer in ascending
     GLOBAL-expert-id slot order, where the CONTRACTED fixed-order fold runs; the folded blocks are
     then gathered back over the TP group. Process groups come from the Placement handles;
     nothing here reads ``torch.distributed`` globals.

At TP=1 (the trivial Placement) steps 1-4 are a whole-tensor read of every logical tensor and step 5
is the identity on the host's OpTable, so the eager host IS ``shard()`` at the trivial placement --
it calls this, rather than carrying its own transcription of the same transform (it did until M4,
and the two were asserted equal by a comment).

Packing recipes stay bind-time views derived from ``param.data`` per forward (A41): this module never
caches a physical view. Importing it has no side effects (A20); pik / torch.distributed are imported
inside the closures that need them.
"""

from __future__ import annotations

import dataclasses
import inspect
import os
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, NamedTuple

import torch
import torch.nn as nn

from ..common import GDN, Attention, MoE, OpBinding, OpTable, Stack
from ..common.bindings import ALL_GATHER, CP_GATHER, TP_COPY
from ..common.linear import ROW_PARALLEL, TREE_ALL_REDUCE
from ..common.moe.layer import ExpertOutputs
from ..common.moe.routing import RoutingResult
from ..common.vocabulary import LogicalTensor, sub_tensor_table
from ..models.qwen3_5_35b_a3b.weights import (
    HF_DIALECT_NAME,
    ONES_TO_ZERO_CENTERED,
    hf_dialect_map,
    hf_key_to_logical,
    hf_value_transforms,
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
    StateSpec,
    col,
    layer_ns,
    n_decoder,
    row,
)
from ..schema.run import LEAF_DTYPES

# Cross-rank expert partials travel fp32 (03 section 2.3 / V5): a bf16 wire needs a discharge.
# The bf16 wire is legal only under the losslessness discharge, which is not issued.
EP_WIRE_DTYPE = "fp32"

# Keyword-only seams a host binding exposes so shard() can hand it a collective. A binding that
# lacks the seam at TP>1 is REFUSED by name (never silently run at TP=1 numerics).
SEAM_ROW_PARALLEL = "row_parallel"  # moe.shared_expert: the fc2 K-reduction callable
SEAM_N_LEAVES = "n_leaves"  # moe.expert_mlp: leaves this rank folds (G // ETP)
SEAM_GROUP = "group"  # logprobs.log_softmax: the vocab-parallel process group
# moe.shared_expert: the fc1 INPUT wire (identity forward, TP SUM backward). Only the fc1 -- the
# replicated gate GEMM's dx is already complete.
SEAM_TP_COPY = "tp_copy"
# moe.combine: the ETP process group whose two fc2 cross-rank trees (routed rows, shared expert) the
# combine executes ITSELF, per owned token -- the owner combine. A combine binding that exposes this
# keyword-only seam is telling shard() to defer both trees to it (see `sharded_op_table`); the eager
# `combine_fixed_order` does not expose it and gets the in-place trees, as before.
SEAM_OWNER_GROUP = "owner_group"

Ranges = tuple[tuple[int, int], ...]


class ShardError(ValueError):
    """A Placement / ShardAxis / checkpoint combination shard() refuses."""


# ======================================================================================================
# slicing math (pure; CPU-testable)
# ======================================================================================================


BELOW_UNITS_MODES = ("refuse", "replicate", "split")


#: Row kinds the below-units policy distinguishes. A SPLIT is only legal where the activation can be
#: put back together, and the only reassembly seam in the model is ``Attention.kv_gather``.
BELOW_UNITS_ROW_KINDS = ("attn", "gdn", "other")


def below_units_policy(side: str, row_kind: str) -> str:
    """DECISION 1: what to do when the TP degree exceeds a parameter's declared ``units``.

    ``"replicate"`` gives each rank a WHOLE unit, shared by ``tp // units`` ranks. That is what an
    ENGINE needs -- its paged KV cache is addressed by whole kv heads -- and it is what every host
    did before M4.

    ``"split"`` cuts the axis into ``tp`` equal contiguous pieces, the ordinary stride-1 grid, so a
    rank holds a FRACTION of a kv head and the head's activation is gathered back over the ranks
    that share it (``Attention.kv_gather``). That is what a TRAINER needs, and the reason is
    gradients, not memory: under ``replicate`` the same weight bytes live on ``tp // units`` ranks,
    each of which computes a DIFFERENT partial gradient for them, and summing those partials is a
    reduction over a rank subgroup that nothing in the trainer performs. Splitting removes the case:
    on a trainer no parameter is replicated over a proper subgroup of the TP group, so every
    parameter gradient is either whole on its rank or reduced by a collective that already exists.

    ``"refuse"`` is the trainer's answer for a GDN row. Its q/k/v/z/beta/alpha/A_log/dt_bias all
    declare a head granule too, but the GDN core consumes the fused channel block whole and there is
    no per-head gather seam on that path -- so a split would hand the recurrence a fraction of a
    head, and a replicate would put a subgroup-replicated parameter back on a trainer. Neither is
    admissible, and no shipped configuration reaches it: the tiny GDN (4 key / 8 value heads) is
    refused at TP=8 by the ATTENTION q heads first (``_set_local_dims``: 4 q heads do not divide 8
    ways), the h8 tiny is 8/16, and the 9B and 35B are 16/32.
    """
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
    """The half-open index ranges along a sharded dim that ``rank`` of ``tp`` owns.

    Megatron strided convention: the dim is cut into ``tp * stride`` equal pieces and rank ``r`` owns
    pieces ``[r, r + tp, r + 2 tp, ...]`` (``stride == 1``: one contiguous block). ``units`` is the
    indivisible granule along the dim (heads); when it is below ``tp`` the caller's ``below_units``
    policy decides: ``"replicate"`` gives rank ``r`` unit ``r // (tp // units)`` whole, ``"split"``
    ignores the granule and returns the ordinary stride-1 grid (so a rank holds a fraction of a
    unit), ``"refuse"`` raises rather than guessing. See :func:`below_units_policy`.
    """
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
    """Ranges for a dim that is the concat of independently sharded segments ``(size, units)`` --
    the GDN ``conv_w`` channel axis (q | k | v). Offsets are in the concatenated dim.

    ``below_units`` is the caller's policy, as for :func:`colwise_ranges`. A trainer passes
    ``"refuse"``: there is no gather seam on the GDN path (the conv reads the fused q|k|v channel
    block, not a per-head activation), so a GDN row with fewer heads than TP ranks has nowhere to
    reassemble them and must be refused rather than silently replicated -- which would put a
    replicated parameter back on a trainer, the exact case decision 1 removes. No shipped
    configuration reaches it: tiny GDN 4/8 is refused at TP=8 by its q heads first, h8 is 8/16, and
    the 9B and 35B are 16/32."""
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
    # Which ranks hold DISTINCT bytes. Under the trainer's ``split`` policy that is every rank
    # even below the granule, which is exactly what makes a trainer shard set assemble by placement
    # with no duplicate writes.
    reps = replica_ranks(tp, spec.units if spec.segments is None else None, spec.policy or "replicate")
    for r in reps:
        piece = shards[r]
        ranges = spec.ranges_for(r, tp)
        off = 0
        for lo, hi in ranges:
            full.narrow(spec.dim, lo, hi - lo).copy_(piece.narrow(spec.dim, off, hi - lo))
            off += hi - lo
    return full


# ======================================================================================================
# the plan: one LocalSpec per logical tensor
# ======================================================================================================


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
    #: The below-units branch this plan took (decision 1), set ONLY when ``units < tp`` -- ``"split"``
    #: on a trainer, ``"replicate"`` on an engine, ``None`` when the question does not arise. It is a
    #: per-tensor field rather than a module constant because one process's plan can be built for
    #: another side (the weight sync's destination plan).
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
        """One representative rank per DISTINCT shard of this tensor at ``self.tp``.

        Below the declared unit count the ``replicate`` policy hands the same unit to
        ``tp // units`` ranks, so a reduction over TP that must count each distinct shard once (a
        kv-projection gradient SUM, a checkpoint gather) keys on this rather than on ``range(tp)``.
        Every rank when nothing replicates -- which on a TRAINER is always, because decision 1 splits
        below-units axes instead."""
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
    """The expert-parallel facts one call site needs, read straight off the Placement's axes.

    Until M4 this was DERIVED from Megatron's identity ``tp * dp == ep * etp``, because Placement
    carried no ETP axis. That identity only holds at expert-DP == 1, so the FSDP2 host had to hand
    ``shard()`` a Placement with ``dp`` forced to 1 to get the right answer out of it
    (``fsdp2/host.model_parallel_view``, now deleted). ``Placement.etp`` states the degree instead,
    and ``Placement.__post_init__`` enforces the same two admitted grids: ETP == TP at EP == 1
    (every rank tensor-shards every expert over the TP group) and ETP == 1 at EP > 1.
    """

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


def _row_kind(rows: Mapping[str, tuple], name: str) -> str:
    """``"attn"`` / ``"gdn"`` / ``"other"`` -- which ROW a logical tensor's granule belongs to.

    The ``ShardAxis`` cannot say it: an attention k and a GDN k declare the same ``col(units=h)``.
    What differs is whether a per-head GATHER SEAM exists below the projection, and that is a
    property of the mixer, so the mixer is what is read."""
    head, sep, _ = name.partition(".mixer.")
    if not sep:
        return "other"
    row = rows.get(head)
    return "gdn" if (row is not None and isinstance(row[0], GdnSpec)) else "attn"


def shard_plan(
    cfg: ModelConfig, placement: Placement, table: Mapping[str, LogicalTensor] | None = None
) -> dict[str, LocalSpec]:
    """``logical FQN -> LocalSpec`` for this rank. Pure: no tensors, no groups."""
    tp, rank = placement.tp.size, placement.tp.rank
    xp = expert_parallel(placement)
    table = sub_tensor_table(cfg) if table is None else table
    rows = _rows_by_ns(cfg)
    out: dict[str, LocalSpec] = {}
    for name, t in table.items():
        ax = t.shard
        # Decision 1, per tensor: only a col axis with a declared granule below TP asks the question,
        # and the answer depends on the ROW -- an attention k/v can be split because ``kv_gather``
        # puts the head back together, a GDN channel cannot.
        pol = (
            below_units_policy(placement.side, _row_kind(rows, name))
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
                # The GDN conv_w channel axis: each segment carries its own granule (q and k count
                # key heads, v counts value heads), and a trainer REFUSES a segment below TP -- no
                # gather seam exists on the GDN path.
                below = any(u is not None and u < tp for _, u in ax.segments)
                seg_pol = below_units_policy(placement.side, _row_kind(rows, name)) if below else None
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
            spec = rows[ns][1]
            if not spec.is_moe:
                raise ShardError(f"{name}: expert tensor outside a mixture row")
            lo, hi = expert_range(spec.num_experts, xp.ep, xp.ep_rank)
            tp_axis = _EXPERT_ROLE_AXIS.get(role)
            if tp_axis is None:
                raise ShardError(f"{name}: unknown expert role {role!r} (fc1 col / fc2 row are the ETP axes)")
            ranges = colwise_ranges(t.shape[tp_axis.dim], xp.etp, xp.etp_rank)
            held = lo <= e < hi
            if not held:
                # EP is a MEMORY partition, not only a load filter. The PLAN still carries a row for
                # every expert -- the weight sync reads it to know what a destination at another EP
                # degree wants -- but the row says ``ep_local=False`` and ``shard_meta`` then
                # UNREGISTERS the module, so this rank's ``named_parameters()`` holds exactly 1/N of
                # the experts and nothing downstream has to ask "held?" about a live parameter.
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


# ======================================================================================================
# placement validation against the composition's pins
# ======================================================================================================


def _binding_pins(table: OpTable, op_id: str) -> Mapping[str, Any]:
    b = table.get(op_id)
    return dict(b.pins) if b is not None and b.pins else {}


def validate_placement(placement: Placement, table: OpTable) -> dict[str, Any]:
    """Refuse a Placement whose leaf plan disagrees with the composition entry's pins (the host's
    ``collectives.row_parallel`` / ``moe.expert_mlp`` bindings carry ``leaves`` / ``leaf_dtype``),
    or whose TP is not expressible under the plan. Returns the resolved plan facts."""
    tp, g = placement.tp.size, int(placement.leaves)
    if g < 1 or (g & (g - 1)) != 0:
        raise ShardError(f"leaves must be a power of two, got {g}")
    if placement.leaf_dtype not in LEAF_DTYPES:
        raise ShardError(f"leaf_dtype must be one of {LEAF_DTYPES}, got {placement.leaf_dtype!r}")
    if tp > g or g % tp != 0:
        raise ShardError(f"tp={tp} must divide leaves={g} (every rank owns whole leaves of the fixed tree)")
    pins = _binding_pins(table, ROW_PARALLEL)
    problems = []
    if "leaves" in pins and int(pins["leaves"]) != g:
        problems.append(f"leaves: composition pins {pins['leaves']}, Placement carries {g}")
    if "leaf_dtype" in pins and str(pins["leaf_dtype"]) != placement.leaf_dtype:
        problems.append(
            f"leaf_dtype: composition pins {pins['leaf_dtype']!r}, Placement carries {placement.leaf_dtype!r}"
        )
    xp = expert_parallel(placement)
    epins = _binding_pins(table, "moe.expert_mlp")
    fc2_leaves = int(epins.get("leaves", g))
    if xp.etp > fc2_leaves or fc2_leaves % xp.etp != 0:
        problems.append(f"expert fc2 leaves {fc2_leaves} not divisible by etp={xp.etp}")
    if xp.ep > 1:
        # The 2-D expert grid refusal (ep>1 together with etp>1) now lives in
        # ``Placement.__post_init__``: a Placement that exists cannot express it.
        if placement.ep.group is None:
            problems.append("ep>1 needs Placement.ep.group (shard() never creates groups: host-owned handles)")
        if "moe.combine" in table:
            cpins = _binding_pins(table, "moe.combine")
            if str(cpins.get("order", "ascending_expert")) != "ascending_expert":
                problems.append(f"moe.combine order {cpins.get('order')!r} is not the EP-invariant global-id order")
            if str(cpins.get("accum", "fp32")) != "fp32":
                problems.append(f"moe.combine accum {cpins.get('accum')!r} is not fp32 (EP invariance needs it)")
    if problems:
        raise ShardError(
            "shard() refuses a Placement whose reduction plan disagrees with the composition entry (a host "
            "cannot change reduction order without rotating numerical_policy): " + "; ".join(problems)
        )
    return {
        "leaves": g,
        "leaf_dtype": placement.leaf_dtype,
        "tp": tp,
        "etp": xp.etp,
        "ep": xp.ep,
        "ep_rank": xp.ep_rank,
        "fc2_leaves": fc2_leaves,
        "combine_wire_dtype": EP_WIRE_DTYPE,
    }


# ======================================================================================================
# localize parameters and dims
# ======================================================================================================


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
    """Divide the kind modules' head/dim counts per their declared units, in place.

    It returns nothing. It used to also return a per-record symbol table, because ``StateSpec``
    shapes were symbolic and something had to resolve them; the specs now carry concrete dims and
    ``local_state_shape`` divides them with the same ``colwise_ranges`` call this does, so the two
    cannot disagree and the second copy of the head counts has no reader."""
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
            # The ACTIVATION count, on BOTH sides, and it is deliberately not the parameter count.
            # An engine replicates the kv head, so its parameter block and its activation are the
            # same whole head. A trainer SPLITS the parameter finer than a head, but the attention
            # core still consumes whole heads -- ``kv_gather`` reassembles one -- so the module's
            # head count is the replicate answer either way (1 when kv heads are below TP).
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
    """Tell every MoE layer the CONTIGUOUS global expert range ``[lo, hi)`` this rank holds.

    ``_prune_unheld_experts`` has already removed the rest, so ``held_experts()`` needs no range to
    find them; the range is what the packing hook watches for a change and what the combine order --
    defined over GLOBAL expert ids -- is stated against. The contiguity is
    the invariant 03 section 2.3 states: it is what makes the combine order -- defined over GLOBAL
    expert ids -- reproducible from any EP degree, and what makes EPLB placement order-neutral."""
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


# ======================================================================================================
# loading: dialect map o recipes o ShardAxis slice o EP filter, reading only the needed slices
# ======================================================================================================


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
    # TP-independent vocab padding (sharp edge 12): the checkpoint holds `vocab_size` rows, the logical
    # tensor `padded_vocab_size`; rows past the checkpoint are zero on every rank that owns them.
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
    cfg: ModelConfig, recipe: PackingRecipe, reader, src_shape: tuple[int, ...], table, plan: Mapping[str, LocalSpec]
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
        ns = recipe.physical.rsplit(".mixer.", 1)[0]
        mixer = _rows_by_ns(cfg)[ns][0]
        if not isinstance(mixer, Attn):
            raise ShardError(f"{recipe.physical}: gqa_grouped recipe on a non-GQA row")
        groups = mixer.num_q_heads
        per = [s[0] // groups for s in shapes]
        if any(s[0] % groups for s in shapes) or sum(per) * groups != src_shape[0]:
            raise ShardError(f"{recipe.physical}: {src_shape} is not {groups} groups of {per} rows")
        for j, m in enumerate(recipe.members):
            out[m] = _read_member_gqa_grouped(reader, plan[m], per, j, groups)
        return out
    raise ShardError(f"unknown interleave {recipe.interleave!r}")


def load_sharded_weights(
    model: nn.Module,
    cfg: ModelConfig,
    plan: Mapping[str, LocalSpec],
    weights: str | Mapping[str, torch.Tensor],
    *,
    dialect: DialectMap | None = None,
    value_transforms: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Load this rank's shards from HF-keyed weights.

    At TP=1/EP=1 every ``LocalSpec`` selects the whole tensor, so this reduces to a plain
    ``dialect map o recipes o (fp32 - 1.0) o cast o copy_`` -- which is what the eager host used to
    transcribe separately (``materialize_and_load``, deleted in M4) and what
    ``runtimes/tests/test_shard_names_cpu._direct_load`` now checks it against."""
    from ..models import weight_dialect_for
    model_dialect = weight_dialect_for(cfg)
    key_to_logical = model_dialect.hf_key_to_logical
    dialect = model_dialect.hf_dialect_map(cfg) if dialect is None else dialect
    transforms = model_dialect.hf_value_transforms(cfg) if value_transforms is None else dict(value_transforms)
    table = sub_tensor_table(cfg)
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
        # Weight READING is host I/O; only the destination shard lives on the device. vLLM builds models
        # under a `torch.device("cuda")` context (gpu_model_runner.load_model), which makes every torch
        # factory call inside the safetensors reader allocate on the GPU -- so a fused expert tensor is
        # materialized WHOLE in HBM just to slice this rank's block out of it. The 9B never showed it
        # (the whole model fits); the 35B-A3B OOMs during load with ~79 GiB resident per rank. Pinning
        # the read side to CPU keeps `p.copy_()` doing the one H2D transfer of exactly the local shard.
        with torch.no_grad(), torch.device("cpu"):
            for hf_key in all_keys:
                targets = key_to_logical(hf_key, dialect)
                if targets is None:
                    ignored.append(hf_key)
                    continue
                name = by_hf[hf_key]
                # PP: the plan covers THIS stage's logical tensors only, so a key whose targets live
                # on another stage is not read at all -- the same filter ``stage_names`` applied to
                # the parameters, applied here to the bytes. All-or-none per key: a packing recipe's
                # members are one row's tensors, and a row belongs to one stage.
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
                    pieces = _read_recipe(cfg, recipes[name], reader, src_shape, table, plan)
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


# ======================================================================================================
# the contracted collectives (installed by shard(), R1)
# ======================================================================================================


def _reduction_plan(placement: Placement):
    from ..ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    from pik import ReductionPlan  # type: ignore

    return ReductionPlan(
        num_leaves=int(placement.leaves),
        leaf_dtype=torch.bfloat16 if placement.leaf_dtype == "bf16" else torch.float32,
    )


def make_row_parallel(placement: Placement) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """``collectives.row_parallel`` at TP>1: pik's leaf-tree GEMM over this rank's K-shard plus
    ``tree_all_reduce`` over ``placement.tp.group`` (the plan's fixed tree; NCCL only moves bytes).
    ``y[T, N] = row_parallel(x[T, K_local], w[N, K_local])`` in ``x.dtype``. Backward reduces over N
    and M only (stock cuBLAS; uncontracted)."""
    tp, rank, group = placement.tp.size, placement.tp.rank, placement.tp.group
    if tp > 1 and group is None:
        raise ShardError("Placement.tp.group is None at tp>1: shard() never creates groups (host-owned handles)")
    plan_box: list = []

    def _plan():
        if not plan_box:
            plan_box.append(_reduction_plan(placement))
        return plan_box[0]

    def _forward(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        from pik.linear import row_parallel_linear  # type: ignore

        k_full = int(w.shape[1]) * tp
        with torch.no_grad():
            return row_parallel_linear(
                x, w, None, plan=_plan(), tp_size=tp, tp_rank=rank, k_full=k_full, group=group, out_dtype=x.dtype
            )

    class _Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(x, w)
            return _forward(x, w)

        @staticmethod
        def backward(ctx, dy):
            x, w = ctx.saved_tensors
            dx = torch.ops.aten.mm.out(
                dy, w, out=torch.empty(dy.shape[0], w.shape[1], dtype=dy.dtype, device=dy.device)
            )
            dw = torch.ops.aten.mm.out(
                dy.t(), x, out=torch.empty(dy.shape[1], x.shape[1], dtype=dy.dtype, device=dy.device)
            )
            return dx, dw

    def row_parallel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if x.requires_grad or w.requires_grad:
            return _Fn.apply(x, w)
        return _forward(x, w)

    row_parallel.__name__ = row_parallel.__qualname__ = f"pik_row_parallel_tp{tp}"
    return row_parallel


def make_row_parallel_rs(placement: Placement) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """``collectives.row_parallel`` under ``Placement.sp``: the same leaf-tree GEMM over this rank's
    K-shard, folded with pik's ``tree_reduce_scatter`` instead of ``tree_all_reduce`` -- the same fixed
    tree, of whose root this rank keeps its equal first-dim chunk. ``y[T/tp, N] = row_parallel(x[T,
    K_local], w[N, K_local])`` equals ``make_row_parallel``'s ``y[T, N]`` sliced to rows
    ``[r*T/tp, (r+1)*T/tp)`` bit for bit (rounding is elementwise, so round-then-slice is
    slice-then-round).

    Backward: the chunk gradients are all-gathered back to ``dy[T, N]`` (bytes only), then ``dx`` and
    ``dw`` are exactly the SP-off backward -- N is not sharded, so no reduction is owed."""
    tp, rank, group = placement.tp.size, placement.tp.rank, placement.tp.group
    if tp < 2 or group is None:
        raise ShardError("make_row_parallel_rs needs tp >= 2 and a live TP group (host-owned handle)")
    plan_box: list = []

    def _plan():
        if not plan_box:
            plan_box.append(_reduction_plan(placement))
        return plan_box[0]

    def _forward(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        from pik.linear import row_parallel_linear_rs  # type: ignore

        k_full = int(w.shape[1]) * tp
        with torch.no_grad():
            return row_parallel_linear_rs(
                x, w, plan=_plan(), tp_size=tp, tp_rank=rank, k_full=k_full, group=group, out_dtype=x.dtype
            )

    class _Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(x, w)
            return _forward(x, w)

        @staticmethod
        def backward(ctx, dy):
            from ..ops.collectives.tp_bytes import _gather_dim0

            x, w = ctx.saved_tensors
            dy = dy.contiguous()
            full = _gather_dim0(dy, tp, group)  # bytes: rank-ordered chunks of dY
            dx = torch.ops.aten.mm.out(
                full, w, out=torch.empty(full.shape[0], w.shape[1], dtype=full.dtype, device=full.device)
            )
            dw = torch.ops.aten.mm.out(
                full.t(), x, out=torch.empty(full.shape[1], x.shape[1], dtype=full.dtype, device=full.device)
            )
            return dx, dw

    def row_parallel_rs(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if x.requires_grad or w.requires_grad:
            return _Fn.apply(x, w)
        return _forward(x, w)

    row_parallel_rs.__name__ = row_parallel_rs.__qualname__ = f"pik_row_parallel_rs_tp{tp}"
    return row_parallel_rs


def make_row_parallel_partial(placement: Placement) -> Callable[..., torch.Tensor]:
    """``make_row_parallel`` with the cross-rank tree DEFERRED: the same pik leaf-tree GEMM over this
    rank's K-shard (``pik.gemm.ti_gemm``, what ``row_parallel_linear`` runs first), handing back the
    rank's subtree partial in the WIRE dtype instead of the reduced root. ``partial.finish(part)`` is
    ``row_parallel_linear``'s own tail -- ``tree_all_reduce`` over ``placement.tp.group``, the bf16
    root round of a bf16-leaf plan, the ``out_dtype`` cast -- so ``finish(partial(x, w))`` equals
    ``make_row_parallel(placement)(x, w)`` bit for bit, and is the reference the owner combine's
    admission compares against. ``out=`` lets the caller hand the GEMM a pre-staged destination (the
    owner combine's symmetric buffer) so the store IS the staging; the dtype must be ``wire_dtype``.

    Forward-only (``no_grad``): only the engine's owner placement asks for it."""
    tp, rank, group = placement.tp.size, placement.tp.rank, placement.tp.group
    if tp > 1 and group is None:
        raise ShardError("Placement.tp.group is None at tp>1: shard() never creates groups (host-owned handles)")
    plan_box: list = []

    def _plan():
        if not plan_box:
            plan_box.append(_reduction_plan(placement))
        return plan_box[0]

    def wire_dtype() -> torch.dtype:
        plan = _plan()
        # row_parallel_linear / ti_gemm: bf16 on the wire only when this rank's partial IS a leaf.
        return torch.bfloat16 if (plan.bf16_leaves and plan.leaves_per_rank(tp) == 1) else torch.float32

    def finish(part: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        from pik.allreduce import tree_all_reduce  # type: ignore

        plan = _plan()
        full = tree_all_reduce(part, group=group)
        if plan.bf16_leaves:
            full = full.to(torch.bfloat16)
        return full.to(out_dtype)

    def partial(x: torch.Tensor, w: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
        from pik.gemm import ti_gemm  # type: ignore

        x = x.contiguous()
        lead, k_local = x.shape[:-1], x.shape[-1]
        k_full = int(w.shape[1]) * tp
        with torch.no_grad():
            part = ti_gemm(x.reshape(-1, k_local), w, plan=_plan(), tp_size=tp, tp_rank=rank, k_full=k_full, out=out)
        return part.reshape(*lead, -1)

    partial.__name__ = partial.__qualname__ = f"pik_row_parallel_partial_tp{tp}"
    partial.partial_only = True  # type: ignore[attr-defined]  -- what a shared-expert binding checks for
    partial.wire_dtype = wire_dtype  # type: ignore[attr-defined]
    partial.finish = finish  # type: ignore[attr-defined]
    partial.group = group  # type: ignore[attr-defined]
    return partial


def make_tree_all_reduce(placement: Placement) -> Callable[..., torch.Tensor]:
    """``collectives.tree_all_reduce`` at TP>1: pik's fixed balanced binary tree over
    ``placement.tp.group``, the reduction ``make_row_parallel``'s leaf-tree GEMM folds its partials
    with (``pik.linear.row_parallel_linear`` calls exactly this).

    shard() BINDS the reduction here, so the region is attestable at install: the plan (G leaves,
    leaf dtype) and the group are both resolved before the first forward. NCCL (or symm-mem P2P)
    only moves bytes -- the transport is a perf knob, the tree is the identity."""
    group = placement.tp.group
    plan_box: list = []

    def _plan():
        if not plan_box:
            plan_box.append(_reduction_plan(placement))
        return plan_box[0]

    def tree_all_reduce(partial: torch.Tensor, out=None, root_dtype=None) -> torch.Tensor:
        from pik.allreduce import tree_all_reduce as _ar  # type: ignore

        _plan()  # the same ReductionPlan row_parallel builds; kept resolved alongside the binding
        return _ar(partial, group=group, out=out, root_dtype=root_dtype)

    tree_all_reduce.__name__ = tree_all_reduce.__qualname__ = f"pik_tree_all_reduce_tp{placement.tp.size}"
    return tree_all_reduce


class _OwnerSelect(torch.autograd.Function):
    """All-gather the per-rank lookups and select each token's OWNER row; backward is a masked local
    select with NO collective.

    Forward is byte-for-byte what ``torch.distributed.nn.functional.all_gather`` + fancy indexing
    produced before: the same ``all_gather_into_tensor`` bytes, the same rows chosen. What changes
    is the ADJOINT. ``dnf.all_gather``'s backward is a SUM-reduce-scatter: every rank's slice of the
    incoming gradient is added across the group. But the forward SELECTED one owner per token, so a
    non-owner's contribution to that token is structurally zero -- and the reduce-scatter summed
    ``tp`` copies of the same incoming gradient into the owner's slot instead of one. The embedding
    weight gradient came out scaled by ``tp`` at the owned rows (R0 section 4.1 measured
    ``norm_ratio`` 2.00 at TP=2 and 3.98 at TP=4).

    The right adjoint is the transpose of a selection: this rank's local lookup receives the
    incoming gradient at the tokens it OWNS and exactly ``0`` at the rest. A mask, no wire. The
    ``F.embedding`` below it then does its own ``index_add`` of that masked gradient, so a token this
    rank does not own contributes an exact ``+0.0`` to the clamped row it was pointed at.
    """

    @staticmethod
    def forward(ctx, local: torch.Tensor, owner: torch.Tensor, rank: int, tp: int, group):  # type: ignore[override]
        import torch.distributed as dist

        T, H = int(local.shape[0]), int(local.shape[1])
        ctx.save_for_backward(owner)
        ctx.rank = rank
        # Flat destination, viewed: gloo refuses an output of a different rank than the input, and
        # the bytes are identical either way (this is the same buffer the differentiable all_gather
        # this replaced produced, which is what keeps the forward bitwise).
        flat = local.new_empty(tp * T, H)
        dist.all_gather_into_tensor(flat, local.contiguous(), group=group)
        return flat.view(tp, T, H)[owner, torch.arange(T, device=local.device)]

    @staticmethod
    def backward(ctx, g: torch.Tensor):  # type: ignore[override]
        (owner,) = ctx.saved_tensors
        return g * (owner == ctx.rank).unsqueeze(1).to(g.dtype), None, None, None, None


def make_vocab_parallel_embed(base_fn, placement: Placement):
    """``embed.lookup`` over a column-sharded (padded) vocab: every rank looks its local rows up with
    the SAME binding (ids outside its range clamped), the per-rank results are all-gathered and each
    token SELECTS its owner's row -- a pure byte selection, so the result is bitwise the TP=1 lookup
    (Megatron's mask + all-reduce adds exact zeros; selection avoids even the -0.0 + 0.0 corner).

    The selection is :class:`_OwnerSelect`, whose backward is a masked local select. See there for
    why the differentiable all-gather it replaced multiplied the embedding gradient by ``tp``."""
    tp, rank, group = placement.tp.size, placement.tp.rank, placement.tp.group

    def f(ids: torch.Tensor, w_local: torch.Tensor) -> torch.Tensor:
        rows = int(w_local.shape[0])
        start = rank * rows
        owner = torch.div(ids, rows, rounding_mode="floor")
        local = base_fn((ids - start).clamp(0, rows - 1), w_local)
        return _OwnerSelect.apply(local, owner, rank, tp, group)

    f.__name__ = f.__qualname__ = f"vocab_parallel_embed_tp{tp}"
    return f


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
    return OpBinding(bound, binding.impl_id, subsumes=binding.subsumes, pins={**binding.pins, "seams": tuple(kw)})


def make_expert_reduce(
    base: OpBinding,
    xp: ExpertParallel,
    fc2_leaves: int,
    *,
    deferred: bool = False,
    tp_copy: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> OpBinding:
    """``moe.expert_mlp`` at ETP>1: the host binding folds ``G // ETP`` leaves of its local fc2 K-shard
    (probs pre-applied, fp32 rows in expert order) and the fp32 partial rows are combined across the
    ETP group with pik's fixed tree BEFORE the k-order combine -- what the production
    ``install_moe_pik_fc2_combine`` does in ``combine_preprocess`` -- so trainer-ETP != engine-ETP
    stays bitwise (03 section 2.3). fp32 wire (``EP_WIRE_DTYPE``); NCCL/P2P is transport.

    ``deferred=True`` (the owner placement, see ``sharded_op_table``) hands the SAME tree to the
    combine instead of running it here: the rows come back ``layout="permuted_partial"`` with
    ``ExpertOutputs.reduce`` = this function's own reduction, so an owner combine can either execute
    the tree per owned token or -- its admission reference, and its fallback -- call ``reduce`` and
    get exactly the rows this binding would have returned. Same registered impl id either way: what
    moved is WHERE the fixed tree is evaluated, which the pins say."""
    n_leaves = fc2_leaves // xp.etp
    inner = _with_seam(base, "moe.expert_mlp", **{SEAM_N_LEAVES: n_leaves}).fn
    # A single rounded leaf is lossless in BF16. The deferred owner widens it
    # before the rank tree; multi-leaf roots must remain FP32.
    compact_root = deferred and n_leaves == 1 and getattr(base.fn, "supports_compact_root", False)
    group = xp.group

    def reduce(rows: torch.Tensor) -> torch.Tensor:
        from ..ops.moe import _PikTreeAllReduce

        rows = rows if rows.dtype == torch.float32 else rows.to(torch.float32)
        return _PikTreeAllReduce.apply(rows, group)

    def f(x, routing, gate_up, down, **kw) -> ExpertOutputs:
        if tp_copy is not None:
            # At ETP>1 the expert fc1 is COLUMN-parallel over the intermediate dim, so this rank's
            # dx through it is a partial -- exactly the dense-MLP case. The routing PROBS multiply
            # the fp32 rows before fc2, so they carry a partial derivative too and take the same
            # wire; the INDICES are integers with no gradient, and ``scores_full`` (when the router
            # asked for it) is the router's own replicated output, complete on every rank.
            x = tp_copy(x)
            routing = RoutingResult(routing.indices, tp_copy(routing.probs), routing.scores_full)
        if compact_root:
            kw["compact_root"] = True
        out: ExpertOutputs = inner(x, routing, gate_up, down, **kw)
        if deferred:
            return ExpertOutputs(
                rows=out.rows,
                layout="permuted_partial",
                routing=out.routing,
                extra=out.extra,
                combine_rows=out.combine_rows,
                reduce=reduce,
            )
        # The two-shot PIK reduction returns a borrowed symmetric output view.
        # MoE.forward computes the shared expert before consuming these rows;
        # its reduction can reuse that pool. Retain owned rows across that call.
        # clone preserves the gradient edge to the contracted reduction.
        return ExpertOutputs(
            rows=reduce(out.rows).clone(),
            layout=out.layout,
            routing=out.routing,
            extra=out.extra,
            combine_rows=out.combine_rows,
        )

    f.__name__ = f.__qualname__ = f"expert_mlp_etp{xp.etp}" + ("|deferred" if deferred else "")
    pins = {**base.pins, "etp": xp.etp, "fc2_leaves_local": n_leaves}
    if tp_copy is not None:
        pins["input_tp_copy"] = "x,probs"
    if deferred:
        pins["cross_rank_tree"] = "owner_combine"
    # The REGISTERED impl id, unchanged, with the placement as PINS -- the same rule
    # `make_ep_combine` states: a synthesized id is unattestable, because the fingerprint compares
    # it by string equality against a manifest that can only ever name a registered impl. What
    # differs at ETP>1 is not the function but where its fixed leaf tree is cut, and `etp` /
    # `fc2_leaves_local` say so in the place the checker actually reads.
    return OpBinding(f, base.impl_id, subsumes=base.subsumes, pins=pins)


class _EPRowExchange(torch.autograd.Function):
    """PLACE-DON'T-ADD exchange of fp32 expert rows over the EP group (03 section 2.3).

    Forward: every rank pads its ``[n, H]`` fp32 rows to the group max, all-gathers the padded blocks
    together with each row's DESTINATION -- ``token * k + (ascending global-expert-id slot)`` -- and
    ``index_copy_``s every row into a ``[T*k, H]`` buffer. ``sum(counts) == T*k`` and each destination
    is written by exactly one rank, so the buffer is fully covered and no slot is written twice.

    Why placement and not an additive all-reduce over disjoint supports: floating-point addition is
    not associative, so a rank-partitioned sum is not the k-order fp32 fold EP=1 performs; and even a
    disjoint-support add carries the signed-zero hazard (``0.0 + -0.0 == +0.0``), which would flip the
    sign bit of a genuinely ``-0.0`` contribution. Nothing here performs a floating-point operation:
    the exchange moves BYTES, and the contracted k-order sum happens afterwards, identically on every
    rank, in ``moe.combine``.

    Backward: every output row was written by exactly one rank, so this rank's gradient is
    ``dout.index_select(0, dest)`` -- a gather, no collective, no reduction, no rounding. It is exact
    provided the incoming gradient is replicated over the EP group, which is the same
    replicated-activation precondition the forward has.
    """

    @staticmethod
    def forward(ctx, rows, dest, counts, nmax, n_slots, group):  # type: ignore[override]
        import torch.distributed as dist

        ep, n, H = len(counts), int(rows.shape[0]), int(rows.shape[1])
        # new_empty, not new_zeros, in all three places below: every one of these memsets is dead,
        # and at the production shape they are (nmax + n_slots) * H fp32 of pure HBM write per MoE
        # layer per forward. The PAD region is never read -- the receive loop reads exactly
        # ``all_*[r * nmax : r * nmax + counts[r]]``, i.e. rank r's real rows and nothing past them.
        # ``out`` is fully covered -- ``sum(counts) == n_slots`` and the destinations partition
        # ``[0, n_slots)``, which is the docstring's own invariant ("the buffer is fully covered and
        # no slot is written twice") and the thing gate_ep's bitwise-vs-EP=1 comparison checks.
        pad_rows = rows.new_empty(nmax, H)
        pad_dest = dest.new_empty(nmax)
        if n:
            pad_rows[:n].copy_(rows)
            pad_dest[:n].copy_(dest)
        all_rows = rows.new_empty(ep * nmax, H)
        all_dest = dest.new_empty(ep * nmax)
        dist.all_gather_into_tensor(all_rows, pad_rows, group=group)
        dist.all_gather_into_tensor(all_dest, pad_dest, group=group)
        out = rows.new_empty(n_slots, H)
        for r, c in enumerate(counts):
            if c:
                out.index_copy_(0, all_dest[r * nmax : r * nmax + c], all_rows[r * nmax : r * nmax + c])
        ctx.save_for_backward(dest)
        return out

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        (dest,) = ctx.saved_tensors
        # No .contiguous(): index_select accepts a non-contiguous source and always returns a fresh
        # contiguous result, so the call was either a no-op (g already contiguous) or a full
        # [n_slots, H] copy for nothing. Same gathered bytes either way.
        return g.index_select(0, dest), None, None, None, None, None


class _EPAllToAll(torch.autograd.Function):
    """Variable-split all-to-all of rows over the EP group -- the DISPATCH and the RETURN.

    Forward routes each row to the rank that owns its expert; backward routes the gradient back with
    the splits swapped. This is a permutation of rows and nothing else: no arithmetic, so no rounding,
    no reassociation, and no signed-zero corner. It is the "uncontracted transport" of 03 section 2.4;
    the ORDER the terms are later folded in is the contract, and it is enforced elsewhere.
    """

    @staticmethod
    def forward(ctx, x, out_splits, in_splits, group):  # type: ignore[override]
        import torch.distributed as dist

        out = x.new_empty((int(sum(out_splits)),) + tuple(x.shape[1:]))
        dist.all_to_all_single(out, x.contiguous(), list(out_splits), list(in_splits), group=group)
        ctx.splits, ctx.group = (list(in_splits), list(out_splits)), group
        return out

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        import torch.distributed as dist

        in_splits, out_splits = ctx.splits
        back = g.new_empty((int(sum(in_splits)),) + tuple(g.shape[1:]))
        dist.all_to_all_single(back, g.contiguous(), in_splits, out_splits, group=ctx.group)
        return back, None, None, None


def _a2a(x, out_splits, in_splits, group):
    """Non-differentiable sibling of :class:`_EPAllToAll` for the integer/index payloads."""
    import torch.distributed as dist

    out = x.new_empty((int(sum(out_splits)),) + tuple(x.shape[1:]))
    dist.all_to_all_single(out, x.contiguous(), list(out_splits), list(in_splits), group=group)
    return out


class _TPShardTokens(torch.autograd.Function):
    """Take this TP rank's disjoint token slice ``[t0, t1)`` of a TP-REPLICATED activation, and put
    the replication back in the backward.

    Why the slice exists: at ETP=1 the TP group holds the SAME tokens, so if all ``tp`` ranks
    dispatched every token to the expert owners, each ``(token, expert)`` pair would be computed
    ``tp`` times. Sharding the dispatch across the TP group -- sequence parallelism, for the MoE
    dispatch only -- makes every pair computed exactly once, which is also what keeps the result
    bitwise: one rank folds each token's k terms, in the contracted order.

    Forward is a pure slice, so it moves no bits. Backward is the reduce half of the SP pair: this
    rank's gradient covers only its slice, so the slices are placed into a full-shape zero buffer and
    SUM-all-reduced over the TP group, leaving every rank with the same complete gradient the
    unsharded path would have produced. The supports are disjoint, so the sum is exact. This is the
    ordinary sequence-parallel gradient rule and it is why the host does not need to add one.
    """

    @staticmethod
    def forward(ctx, x, t0, t1, n_full, group):  # type: ignore[override]
        ctx.slice, ctx.group, ctx.n_full = (t0, t1), group, n_full
        return x.narrow(0, t0, t1 - t0).contiguous()

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        import torch.distributed as dist

        t0, t1 = ctx.slice
        full = g.new_zeros((ctx.n_full,) + tuple(g.shape[1:]))
        full.narrow(0, t0, t1 - t0).copy_(g)
        dist.all_reduce(full, op=dist.ReduceOp.SUM, group=ctx.group)
        return full, None, None, None, None


def expert_data_parallel_degree(tp: int, dp: int, ep: int) -> int:
    """How many replicas of one expert shard a ``TP x dense DP`` mesh holds at expert-parallel degree
    ``ep`` with expert TP 1: ``TP x DP / EP``. 1 is the mesh every EP gate ran on (EP = TP x DP).

    At expert TP 1 every TP rank is an expert OWNER, and the dispatch below cuts a replica's
    TP-replicated tokens over its TP ranks -- so an EP group has to be a union of WHOLE TP groups
    (``ep`` a multiple of ``tp``) and the groups have to tile the mesh (``ep`` divides ``tp * dp``).
    Anything else would put two TP peers, who hold the same tokens, in different EP groups."""
    tp, dp, ep = int(tp), int(dp), int(ep)
    if ep <= 1:
        return 1
    if ep % tp != 0 or (tp * dp) % ep != 0:
        raise ShardError(
            f"expert_model_parallel_size={ep} must be a multiple of the TP degree {tp} that divides TP x DP = "
            f"{tp * dp}: at expert TP 1 every TP rank owns experts, and an EP group is a union of whole TP groups"
        )
    return tp * dp // ep


#: Replicas per expert shard a run has PROVED, with its evidence: campaign case C9 (TP=2 + SP x dense DP=2
#: with EP=2, 256 full-vocabulary rows bitwise equal, negative control refused). Other degrees stay
#: under qualification -- every earlier EP gate ran EP = TP x DP, where the expert-DP reduction is trivial.
EXPERT_DP_PROVEN: dict[int, str] = {
    2: "qualification:psc-bridges2/2026-09-17-parallelism/C9"
}


def expert_data_parallel_refusal(
    expert_dp: int, live_expert_dp: int, ep_group_ranks, tp_group_ranks, *, qualifying: bool
) -> str | None:
    """Why a mesh with ``expert_dp > 1`` replicas per expert shard may not run, or ``None``.

    The host hands in what the LIVE mesh says (mcore's expert-DP world and the two groups' global
    ranks): the degree is arithmetic, the grouping is not, and the dispatch is only right on a mesh
    whose EP group contains this rank's whole TP group."""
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


def token_shard(n_tokens: int, ds: int, ds_rank: int) -> tuple[int, int]:
    """This dispatch-shard rank's half-open token range. Contiguous and remainder-tolerant, so the
    slices concatenate back in token order and every rank can compute every other rank's extent
    analytically (no collective to size the restore all-gather)."""
    return n_tokens * ds_rank // ds, n_tokens * (ds_rank + 1) // ds


_EP_CENSUS: dict[str, Any] = {"calls": 0, "routes_sent": None, "routes_received": None}
_EP_CENSUS_ENV = "ISOEXEC_FULL_DISTRIBUTION_EVIDENCE_DIR"


def ep_routing_census_state() -> dict[str, Any]:
    """Copy of this process's cumulative expert-parallel routing tally (see ``ep_routing_census``)."""
    return {
        "calls": _EP_CENSUS["calls"],
        "routes_sent": list(_EP_CENSUS["routes_sent"] or []),
        "routes_received": list(_EP_CENSUS["routes_received"] or []),
    }


def ep_routing_census(
    send_counts, recv_counts, *, ep_rank: int, ep: int, emit: bool | None = None, group: str | None = None
) -> str | None:
    """Tally one EP dispatch: ``send_counts[r]`` routes this rank sent to owner ``r`` and
    ``recv_counts[r]`` routes it received from requester ``r`` (the two ``all_to_all_single`` split
    vectors). Cumulative per process. When evidence recording is on (``ISOEXEC_FULL_DISTRIBUTION_EVIDENCE_DIR``
    set, or ``emit=True``) one line per call is printed for the campaign harness:

        [ISOEXEC-MOE-EP] CENSUS pid=P ep_rank=R ep=N calls=C routes_sent=[..] routes_received=[..] group=G

    Nonzero entries are the proof that tokens really reach every expert owner; nothing here changes
    routing. ``group`` names the EP group (its first global rank): with expert data parallelism the
    same ``ep_rank`` exists once per group, and an owner starved in one group must not hide behind its
    twin in another. Returns the line (printed or not) so tests can check it."""
    send = [int(v) for v in send_counts]
    recv = [int(v) for v in recv_counts]
    if len(send) != ep or len(recv) != ep:
        raise ShardError(f"EP census: split vectors of length {len(send)}/{len(recv)} for ep={ep}")
    if _EP_CENSUS["routes_sent"] is None or len(_EP_CENSUS["routes_sent"]) != ep:
        _EP_CENSUS["routes_sent"] = [0] * ep
        _EP_CENSUS["routes_received"] = [0] * ep
        _EP_CENSUS["calls"] = 0
    _EP_CENSUS["calls"] += 1
    _EP_CENSUS["routes_sent"] = [a + b for a, b in zip(_EP_CENSUS["routes_sent"], send)]
    _EP_CENSUS["routes_received"] = [a + b for a, b in zip(_EP_CENSUS["routes_received"], recv)]
    line = (
        f"[ISOEXEC-MOE-EP] CENSUS pid={os.getpid()} ep_rank={ep_rank} ep={ep} calls={_EP_CENSUS['calls']} "
        f"routes_sent={_EP_CENSUS['routes_sent']} routes_received={_EP_CENSUS['routes_received']}"
        + (f" group={group}" if group is not None else "")
    )
    if emit is None:
        emit = bool(os.environ.get(_EP_CENSUS_ENV))
    if emit:
        print(line, flush=True)
    return line


def make_expert_parallel(base: OpBinding, xp: ExpertParallel, combine, placement: Placement) -> OpBinding:
    """``moe.expert_mlp`` at EP>1: the TOKEN-OWNER all-to-all.

    Each rank owns a contiguous global-expert range ``[lo, hi)`` and, within its TP group, a disjoint
    slice of the tokens. Per MoE layer:

      1. **shard the dispatch** across the TP group (``_TPShardTokens``) so a ``(token, expert)`` pair
         is requested exactly once, even though the TP group replicates the activation;
      2. **dispatch**: for each of this rank's ``(token, selected global expert)`` routes, the
         destination is the expert's owner. Rows (bf16), local expert ids and probs go out on one
         variable-split ``all_to_all_single`` each (``_EPAllToAll``);
      3. **compute**: the owner runs its experts through the UNCHANGED single-rank binding, driven as
         a ``k == 1`` pseudo-batch -- one received row, one local expert, one prob. This is the whole
         reason EP is bitwise: the batched-expert path is per-row invariant to the row count, the
         expert count and the tile layout, so the bytes produced for ``(t, e)`` are the bytes EP=1
         produces for ``(t, e)`` no matter which rank, which batch or which neighbours it lands with;
      4. **return**: the fp32 rows go back to the requester with the splits swapped;
      5. **place, don't add**: the requester ``index_copy_``s each returned row into its
         ``[T_local*k, H]`` buffer at ``token*k + ascending-global-expert-id slot``. Every slot is
         written exactly once by exactly one row -- no cross-rank floating-point addition anywhere,
         so neither reassociation nor the ``0.0 + -0.0`` hazard can arise;
      6. **fold**: the requester runs the CONTRACTED fixed-order combine over its own tokens' full k
         terms -- the identical single-rank kernel, ascending global expert id, fp32, no round;
      7. **restore replication**: the folded ``[T_local, H]`` fp32 blocks are gathered back over the
         TP group (``_EPRowExchange``: gather + place) into ``[T, H]``, so the layer returns the
         replicated activation the residual stream expects. With SP the residual stream already
         owns the same equal token slices: return ``combined_local`` directly instead. The MoE
         layer scatters the shared branch before the pointwise join, preserving its gather adjoint.

    Unlike the v1 gather transport this has NO replicated-EP-group precondition: the ranks of the EP
    group may hold entirely different token sets (the production ``TP=4 / EP=8 / ETP=1 / DP=2`` shape,
    where the EP group spans both DP replicas). Nothing is broadcast; every row goes only where it is
    needed. The shared expert's computation stays replicated and joins in ``moe.combine``.
    """
    inner = base.fn
    ep, ep_rank, ep_group = xp.ep, xp.ep_rank, xp.ep_group
    ds, ds_rank, ds_group = placement.tp.size, placement.tp.rank, placement.tp.group

    def f(x: torch.Tensor, routing: RoutingResult, gate_up: torch.Tensor, down: torch.Tensor) -> ExpertOutputs:
        import torch.distributed as dist

        # The dispatch addresses a rank by ``global expert id // (E/ep)``, so the EP group's rank
        # ORDER must be the expert-range order shard_plan used. Same for the dispatch shard and the
        # TP group. Both are local lookups; getting this wrong would silently route to the wrong rank.
        if dist.get_rank(ep_group) != ep_rank or (ds > 1 and dist.get_rank(ds_group) != ds_rank):
            raise ShardError(
                f"EP: Placement ranks (ep {ep_rank}, tp {ds_rank}) disagree with the group handles "
                f"(ep {dist.get_rank(ep_group)}, tp {dist.get_rank(ds_group) if ds > 1 else ds_rank}); "
                "the expert ranges and the dispatch destinations are numbered by group rank"
            )
        dev = x.device
        T, k = int(routing.indices.shape[0]), int(routing.indices.shape[1])
        if placement.sp and T % ds:
            raise ShardError(f"SP expert output needs equal TP token slices; got {T} tokens over TP={ds}")
        e_local, H = int(gate_up.shape[0]), int(x.shape[-1])
        t0, t1 = token_shard(T, ds, ds_rank)
        tl = t1 - t0
        # (1) this rank's token slice; the backward puts the TP replication back (SP gradient rule)
        xs = x if ds == 1 else _TPShardTokens.apply(x, t0, t1, T, ds_group)
        ps = routing.probs if ds == 1 else _TPShardTokens.apply(routing.probs, t0, t1, T, ds_group)
        idx = routing.indices[t0:t1].long()  # [tl, k] GLOBAL expert ids
        # the k-slot of each route in ascending GLOBAL expert id order (top-k picks distinct experts,
        # so rank-of-element is a bijection onto 0..k-1 -- argsort of argsort, no ties to break)
        slot = idx.argsort(dim=1).argsort(dim=1).reshape(-1)
        flat = idx.reshape(-1)
        owner = torch.div(flat, e_local, rounding_mode="floor")
        order = torch.argsort(owner, stable=True)  # routes grouped by destination rank
        send = torch.bincount(owner, minlength=ep)
        recv = torch.empty(ep, dtype=torch.int64, device=dev)
        dist.all_to_all_single(recv, send, group=ep_group)
        both = torch.stack([send, recv]).tolist()  # ONE device->host sync for both split vectors
        send_c, recv_c = both[0], both[1]
        n_recv = int(sum(recv_c))
        # Evidence only (printed when the campaign evidence sink is on): which owners this rank's
        # routes went to and whose routes it serves. Both vectors are already on the host.
        ep_routing_census(send_c, recv_c, ep_rank=ep_rank, ep=ep, group=f"g{min(dist.get_process_group_ranks(ep_group))}")
        # (arange(tl*k) // k)[order] == order // k, an exact integer identity: arange(N)[i] == i.
        # Three tl*k int64 buffers and three launches collapse to one.
        tok = torch.div(order, k, rounding_mode="floor")
        # (2) dispatch: rows, local expert ids and probs to the expert owners
        r_rows = _EPAllToAll.apply(xs.index_select(0, tok), recv_c, send_c, ep_group)
        r_exp = _a2a(torch.remainder(flat, e_local).index_select(0, order), recv_c, send_c, ep_group)
        r_prb = _EPAllToAll.apply(ps.reshape(-1, 1).index_select(0, order), recv_c, send_c, ep_group)
        # (3) compute -- the unchanged single-rank binding, as a k == 1 pseudo-batch
        if n_recv:
            got: ExpertOutputs = inner(
                r_rows,
                RoutingResult(r_exp.to(torch.int32).view(n_recv, 1), r_prb.view(n_recv, 1), None),
                gate_up,
                down,
            )
            if got.layout != "permuted" or not isinstance(got.extra, torch.Tensor):
                raise ShardError(
                    "moe.expert_mlp at EP>1 needs the permuted-rows layout with the row permutation in "
                    f"``extra``; got layout {got.layout!r} extra {type(got.extra).__name__}"
                )
            rows = got.rows if got.rows.dtype == torch.float32 else got.rows.to(torch.float32)
            # back to RECEIVE order (index_copy_ of a permutation: byte placement, no arithmetic)
            # new_empty + index_copy_ (in place), not new_zeros + index_copy (out of place):
            # Tensor.index_copy is `self.clone().index_copy_(...)`, so the old line allocated
            # n_recv*H fp32 TWICE, memset one of them and copied the zeros into the other,
            # before overwriting every row. `got.extra` is compact_route_positions'
            # sorted_indices over a k == 1 pseudo-batch: a bijection onto [0, n_recv), so the
            # fill is total and the zeros were never read.
            local = rows.new_empty(n_recv, H).index_copy_(0, got.extra.long(), rows)
        else:
            # Empty owners must still enter the return and both dispatch backward collectives.
            local = r_rows.to(torch.float32) + r_prb.to(torch.float32)
        # (4) return, (5) place-don't-add into this rank's own [tl*k, H] term buffer
        back = _EPAllToAll.apply(local, send_c, recv_c, ep_group)
        # Same out-of-place index_copy defect as (3): two tl*k*H fp32 allocations, a memset and a
        # full clone of the zeros, all discarded by the scatter. dest = tok*k + slot[order] is a
        # bijection onto [0, tl*k) -- `tok` indexes each token exactly k times and `slot` is an
        # argsort-of-argsort, a per-token bijection onto 0..k-1 -- so every row is written.
        buf = back.new_empty(tl * k, H).index_copy_(0, (tok * k + slot.index_select(0, order)), back)
        # (6) the CONTRACTED fold, over this rank's own tokens, by the unchanged combine kernel
        if tl:
            si = torch.arange(tl, device=dev, dtype=torch.int64).repeat_interleave(k)
            combine_rows = torch.arange(tl * k, dtype=torch.int32, device=dev).view(tl, k)
            folded = combine(
                ExpertOutputs(
                    rows=buf,
                    layout="permuted",
                    routing=RoutingResult(idx.to(torch.int32), ps, None),
                    extra=si,
                    combine_rows=combine_rows,
                ),
                None,
            )
        else:
            # An empty token shard must keep the return exchange reachable through TP restoration.
            folded = buf
        # SP owns exactly these token_shard slices. Restoring the full routed stream only to
        # scatter it after the pointwise shared join adds communication without changing bytes.
        if placement.sp:
            return ExpertOutputs(rows=folded, layout="combined_local", routing=routing, extra=None)
        # (7) restore the TP replication the non-SP residual stream expects
        if ds == 1:
            full = folded
        else:
            ext = [token_shard(T, ds, r) for r in range(ds)]
            counts = [b - a for a, b in ext]
            full = _EPRowExchange.apply(folded, torch.arange(t0, t1, device=dev), counts, max(counts), T, ds_group)
        return ExpertOutputs(rows=full, layout="combined", routing=routing, extra=None)

    f.__name__ = f.__qualname__ = f"expert_mlp_ep{ep}_a2a"
    # The selected family declares its expert-provider EP counterpart under this suffix.
    return OpBinding(
        f,
        f"{base.impl_id}_ep_owner_a2a",
        subsumes=base.subsumes,
        pins={
            **base.pins,
            "ep": ep,
            "combine_wire_dtype": EP_WIRE_DTYPE,
            "ep_exchange": "token_owner_alltoall",
            "dispatch_shard": ds,
        },
    )


def make_ep_combine(base: OpBinding, xp: ExpertParallel) -> OpBinding:
    """``moe.combine`` at EP>1. The routed k-order fold has already been performed -- by the SAME
    kernel this entry binds, on the token's OWNER rank, over the token's full k terms in ascending
    GLOBAL expert id order (03 section 2.3: the order is defined over global ids, independent of which
    rank computed each expert). What is left is the declared join site: the shared-expert output is
    added after the routed sum and before the single bf16 round, exactly as at EP=1.

    The ``order`` / ``accum`` pins carry through unchanged -- they still describe the fold that
    happened. ``combined_local`` has the same fold on the SP rank's equal token slice; the caller
    supplies the matching shared slice. Other layouts still delegate to the single-rank binding."""
    inner = base.fn

    def f(routed: ExpertOutputs, shared):
        if routed.layout not in ("combined", "combined_local"):
            return inner(routed, shared)
        if (
            routed.layout == "combined_local"
            and shared is not None
            and (not isinstance(shared, torch.Tensor) or shared.shape != routed.rows.shape)
        ):
            raise ShardError("combined_local needs a shared Tensor with the same local row shape")
        return routed.rows if shared is None else routed.rows + shared

    f.__name__ = f.__qualname__ = f"combine_ep{xp.ep}_owner_fold"
    # The REGISTERED impl id, not a synthesized one: `models/build_contract.py` selects
    # `pik_leaf_tree_ep_owner_fold` whenever placement.ep > 1, and the attestation compares what the
    # host bound against what the contract names. A synthesized id would be unattestable.
    return OpBinding(f, "pik_leaf_tree_ep_owner_fold", subsumes=base.subsumes, pins={**base.pins, "ep": xp.ep})


def combine_owns_reductions(table: OpTable, xp: ExpertParallel) -> bool:
    """Does this table's ``moe.combine`` execute the two fc2 cross-rank trees itself (the owner
    combine) at this placement? True iff the binding exposes the ``owner_group`` seam, the placement
    is ETP>1 at EP=1 (every rank holds every expert's K-shard and the full batch -- the engine), and
    the expert region is present. A binding without the seam -- the eager ``combine_fixed_order`` --
    keeps the in-place trees; nothing here reads a flag."""
    return (
        xp.ep == 1
        and xp.etp > 1
        and "moe.combine" in table
        and "moe.expert_mlp" in table
        and _accepts_kw(table["moe.combine"].fn, SEAM_OWNER_GROUP)
    )


def sharded_op_table(table: OpTable, placement: Placement, facts: Mapping[str, Any]) -> OpTable:
    """The host's OpTable with the contracted collectives installed for this Placement. Identity at
    TP=1 / ETP=1 (the eager host's table IS the trivial-placement table).

    THE OWNER PLACEMENT. When ``combine_owns_reductions`` holds, the two MoE fc2 cross-rank trees are
    not installed in place: ``moe.expert_mlp`` returns its rank partial (``permuted_partial``, tree
    deferred), ``moe.shared_expert`` is handed ``make_row_parallel_partial`` for its ``row_parallel``
    seam (fc2 leaf GEMM, tree deferred), and ``moe.combine`` is handed the group. The combine then
    evaluates the contract's own trees -- same leaves, same fixed tree, same k-order fp32 fold, same
    single bf16 round -- with each rank reducing only its own tokens' rows, read from its peers
    (``ops/moe/moe_sm90/moe_pik_combine_owner.py``). Every impl id is unchanged; the pins record the move."""
    tp = placement.tp.size
    cp = placement.cp.size
    xp = expert_parallel(placement)
    if tp == 1 and xp.etp == 1 and xp.ep == 1 and cp == 1:
        return table
    extra: dict[str, OpBinding] = {}
    if cp > 1:
        # CONTEXT PARALLELISM is a layout of the token stream, not a change of any op: every per-token
        # op runs on this rank's tokens unchanged, and attention -- the one op that reads other
        # tokens -- keeps its binding (same impl id, same pins, same digest) around a wrapper that
        # gathers q/k/v into the global packed order, calls the UNCHANGED core on the batch a CP=1
        # trainer would call it on, and keeps this rank's rows. ``bind()`` resolves ``core`` from the
        # table, so the wrapper is installed HERE, where a later ``bind()`` cannot lose it.
        from ..ops.collectives.cp_gather import make_cp_attention_core, make_cp_gather

        if "attention.core.gqa" not in table:
            raise ShardError("cp>1 needs an attention.core.gqa entry: context parallelism wraps that core")
        core = table["attention.core.gqa"]
        extra["attention.core.gqa"] = OpBinding(
            make_cp_attention_core(core.fn, placement), core.impl_id, subsumes=core.subsumes, pins=dict(core.pins)
        )
        extra[CP_GATHER] = OpBinding(
            make_cp_gather(placement),
            "all_gather_unzigzag_fwd_sum_rs_bwd",
            pins={"cp": cp, "layout": "gather_full_keep_owned", "backward_reduction": "sum_two_contributors"},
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

        # The two TRAINER-side TP wires. They are installed as ordinary table entries, so a module
        # picks them up in ``bind()`` and ``describe()`` reports them. An SP engine uses the same
        # input gather, but keeps its engine-side below-unit parameter replication policy.
        #
        # ``tp_copy_fn`` stays the SP-OFF wire even under sequence parallelism: it is what the MoE
        # seams are handed, and a MoE block runs on the GATHERED replicated stream (see
        # ``_install_sp_block_seams``). Only the TABLE entry -- what Attention / MLP / GDN / the head
        # resolve by name -- becomes the sequence all-gather.
        tp_copy_fn = make_tp_copy(placement) if trainer else None
        if sp:
            extra[TP_COPY] = OpBinding(
                make_seq_all_gather(placement),
                "seq_all_gather_fwd_tree_rs_bwd",
                pins={
                    "tp": tp,
                    "backward_reduction": "collectives.tree_reduce_scatter",
                    "leaves": facts["leaves"],
                    "leaf_dtype": facts["leaf_dtype"],
                },
            )
        else:
            extra[TP_COPY] = OpBinding(
                tp_copy_fn,
                "identity_fwd_tree_sum_bwd",
                pins={
                    "tp": tp,
                    "backward_reduction": TREE_ALL_REDUCE,
                    "leaves": facts["leaves"],
                    "leaf_dtype": facts["leaf_dtype"],
                },
            )
        if trainer:
            extra[ALL_GATHER] = OpBinding(
                make_all_gather(placement),
                "nccl_bytes_tree_rs_bwd",
                pins={
                    "tp": tp,
                    "nccl_role": "byte_movement_only",
                    "backward": "collectives.tree_reduce_scatter",
                    "concat": "rank_order_last_dim",
                },
            )
    if tp > 1:
        rp = make_row_parallel(placement)
        # Under sequence parallelism the TABLE's row-parallel is the reduce-scatter fold, its own
        # registered impl (the callable returns this rank's chunk, not the whole root) in the same
        # twin class as ``pik_tree`` -- same leaves, same tree, a slice of the same root -- so the
        # digest a non-SP engine compares is unchanged. ``rp`` (the all-reduce fold) is still what
        # the MoE seams below are handed.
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
        # Registered id + placement pins, not a decorated string: `ops/embed/_register.py` documents
        # the vocab-parallel path AS the `eager` impl ("the result equals the TP=1 gather bitwise"),
        # so it is the same function at a different placement, and `eager|vocab_parallel_select`
        # could never match a manifest that can only name `eager`. The distinction someone wanted
        # kept survives as a PIN, which is what the fingerprint comparator reads.
        # ``embed.lookup`` keeps its own contract (replicated ``[T, H]``) under sequence parallelism
        # too: the scatter to this rank's chunk is placement movement at the HOST's first-stage input
        # boundary (``megatron/host.IsoExecModel.forward``), where a full-length ``decoder_input``
        # takes the same path.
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
                # The shared expert's fc1 only. Its GATE GEMM reads the RAW x and keeps it: the gate
                # weight is replicated, so dx through it is already complete and a second wrap would
                # double-count that term (see ``shared_expert_megatron``).
                seams[SEAM_TP_COPY] = tp_copy_fn
            se = _with_seam(table["moe.shared_expert"], "moe.shared_expert", **seams)
            if owner:
                se = OpBinding(se.fn, se.impl_id, subsumes=se.subsumes, pins={**se.pins, "fc2_tree": "owner_combine"})
            extra["moe.shared_expert"] = se
    if owner:
        c = _with_seam(table["moe.combine"], "moe.combine", **{SEAM_OWNER_GROUP: xp.group})
        extra["moe.combine"] = OpBinding(
            c.fn, c.impl_id, subsumes=c.subsumes, pins={**c.pins, "etp": xp.etp, "tree_site": "owner_combine"}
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


# ======================================================================================================
# the transform
# ======================================================================================================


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
    """The host builds the live Placement (with group handles) from the serializable half.

    The axes are passed WHOLE -- size, rank and group together -- rather than as a rank/group pair
    per axis: the sizes are the spec's and the ranks are the host's, and a call site that could
    supply a rank without the matching size is a call site that can silently disagree with the
    spec. Any disagreement refuses here."""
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
    """Which of the model's rows and stack ends ONE pipeline stage holds.

    ``rows`` is the half-open range of decoder-layer indices; ``pre`` says the stage owns the
    embedding, ``post`` the final norm, the head and the MTP rows. It is exactly the split
    :func:`slice_stage` performs on the module tree, stated as data so
    ``shard_meta`` can filter the logical table by the same rule instead of re-deriving it."""

    rows: range
    pre: bool
    post: bool


def slice_stage(model: Stack, stage_rows: StageRows) -> None:
    """Reduce the META model's module tree to ONE pipeline stage, in place (before ``shard``).

    Host-neutral: the Megatron stage and the vLLM engine stage are the same cut of the same
    ``Stack``. The decoder rows keep their GLOBAL index as the module key, so parameter names stay
    the logical FQNs (``lm.layers.<global>.*`` -- the checkpoint / loader / sync keys) and every
    per-layer namespace a host binds against (paged attention prefixes, state pools) is already the
    global one. ``pre`` keeps the embedding; ``post`` keeps the final norm, the head and the MTP
    rows (A29: they colocate with the head)."""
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
    """The logical parameter names a stage described by ``stage_rows`` holds.

    It is the ONE statement of the PP filter: ``load_sharded_weights`` skips a checkpoint key whose
    logical targets are not in this stage's plan, so the same rule decides which parameters exist and
    which bytes are read."""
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


def other_stage_prefixes(cfg: ModelConfig, stage_rows: StageRows) -> tuple[str, ...]:
    """The name prefixes that place a tensor on a DIFFERENT pipeline stage than ``stage_rows``.

    The complement of the :func:`stage_names` rule, spelled over prefixes instead of the logical
    table so it also covers what rides a weight sync without being a logical parameter (the
    declared synced buffers, e.g. a router's fp32 ``expert_bias``). A whole-model stream reaches every
    engine stage; a stage applies what it holds and must be able to tell "another stage's tensor"
    from "a name no stage has", which stays a refusal."""
    n_rows = n_decoder(cfg)  # decoder rows only: ``cfg.layers`` also carries the MTP rows
    prefixes = [f"{layer_ns(cfg, i)}." for i in range(n_rows) if i not in stage_rows.rows]
    if not stage_rows.pre:
        prefixes.append("lm.embed.")
    if not stage_rows.post:
        prefixes.extend(("lm.final_norm.", "lm.head.", "mtp."))
    return tuple(prefixes)


#: Census sites that run where the head is (``schema/kinds.STACK_SITES`` names them ``lm.<stage>``).
_HEAD_STAGE_SITES = ("lm.final_norm", "lm.head", "lm.log_softmax", "lm.lm_head_slice")


def stage_reached_ops(cfg: ModelConfig, stage_rows: StageRows) -> frozenset[str]:
    """The op ids whose census SITES one pipeline stage holds: its decoder rows, the embedding on
    the first stage, and the final norm / head / logprob sites (and the MTP rows) on the last.

    What check 6 (engagement) may ask of a stage: a bound kernel owes evidence that it ran only
    where a site of its op exists."""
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
    """UNREGISTER every expert this rank does not own; returns how many were removed.

    EP is a memory partition, and until M4 it was expressed as a zero-extent parameter that kept its
    logical FQN in ``named_parameters()``. That made every consumer -- the sync, the DDP buckets, the
    checkpoint -- carry a "held?" question, and it is what forced ``overlap_grad_reduce=False`` at
    EP>1 (audit B5: a ``requires_grad`` parameter that never produces a gradient never registers
    grad-ready, so mcore's bucket dispatch condition can never be satisfied). The module keys stay
    the GLOBAL expert ids, so nothing renames; the plan keeps the ``ep_local=False`` rows, so the
    sync still knows what exists elsewhere."""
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
    """Install ``Attention.kv_gather`` on every TRAINER row whose kv heads are below the TP degree.

    This is an ATTRIBUTE, not a table entry, and it is assigned here rather than in ``bind()`` for
    one reason: it is GEOMETRY-bearing. Which rank slots a row gathers depends on that row's kv-head
    count, so one table entry cannot serve two rows with different counts -- while ``tp_copy``, which
    depends on nothing but the group, is a table entry that every module resolves by name. The
    underlying callable is the same registered ``collectives.all_gather`` binding, partially applied
    to this row's slot range (``ops/collectives/tp_bytes.make_kv_gather``).
    """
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
    """Sequence parallelism, the blocks the table cannot serve by name.

    Attention, the dense MLP, GDN and the head gather through ``collectives.tp_copy`` and fold with
    ``collectives.row_parallel``, which ``sharded_op_table`` rebinds. A MoE block is different in
    kind: its router and shared-expert gate read the raw input against REPLICATED weights and its
    expert wires (ETP reduce, EP all-to-all) sum internally, so every ``dx`` it produces is complete.
    It therefore runs on the gathered replicated stream behind a gather whose backward is a SLICE,
    and hands this rank's chunk back through ``seq_scatter``. MLA rows are refused: nobody has
    classified their consumers into partial and complete."""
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
    """Context parallelism is admitted for the rows whose ONLY cross-token op is softmax attention.

    Judged on the MODEL's rows, not on the table: the trainer's table carries GDN and MoE bindings
    for every model, so table membership would refuse a dense attention-only model too.

    * GDN reads a recurrent state and a conv halo that live on the previous chunk's rank: a CP cut
      needs a state carry between ranks that this host does not have.
    * MLA's absorbed attention is a different core (``attention.core.mla``) that the wrapper does not cover.
    * MoE rows are per-token and would be correct, but their EP all-to-all under a CP-cut token set has
      not been exercised by any gate; refused until one has."""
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
    """META MODEL -> SHARDED META MODEL: the plan, the local shapes, the placement's collectives.

    Everything ``shard()`` does that needs no storage. Split out because the three phases have three
    different owners: the LAYOUT is a pure function of (cfg, placement, stage), MATERIALIZE is the
    device allocation, and LOAD is the checkpoint read -- and a host that wants only the first (a PP
    stage's plan, a sync destination's layout, a dry-run refusal) had to allocate a whole model to
    get it.

    ``stage_rows`` restricts the plan to ONE pipeline stage's parameters. The stage module has
    already been sliced (:func:`slice_stage`), so the model's
    ``named_parameters()`` IS the stage's; the plan is filtered by the same rule and the bijection
    between the two is asserted rather than assumed. Without it the model must carry every logical
    tensor -- which is the assertion that used to be spelled "parameters without a ShardAxis".

    Non-owned experts are UNREGISTERED here (``_prune_unheld_experts``), not held at zero extent.
    """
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
        # Decision 1's whole point, asserted rather than trusted: on a trainer no parameter is held
        # by a PROPER SUBGROUP of the TP group. If one were, its gradient would need a SUM over that
        # subgroup -- a reduction nothing in the trainer performs and no gate covers.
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
    """Load this rank's shards into a MATERIALIZED model; returns the report and folds it into
    ``model.shard_report``.

    The expert-weight packing hook is attached here, when every expert parameter is at its final
    storage and before any DDP wrap takes views of it (R2): a mixture layer without it falls back to
    ``torch.stack`` per forward -- same bits, 2E+2 launches. The packer refuses a parameter whose
    storage belongs to someone else, so attaching here cannot sever a later owner's aliasing.

    The projection packing hook (``ops/mm/packed_proj``) is attached at the same point and for the
    same reasons: the GDN in_proj, the attention q|k|v|gate and the dense fc1 are each several
    parameters that one GEMM wants as one operand, and this is the moment their storage is final."""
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
    """META MODEL -> SHARDED, MATERIALIZED, LOADED MODEL: ``shard_meta`` -> ``materialize`` -> ``load``.

    ``weights`` is the HF safetensors path/dir or an HF-keyed mapping; ``None`` materializes
    uninitialized storage (tests) and still attaches the packing hook. Attaches ``model.placement``,
    ``model.shard_plan`` (logical FQN -> LocalSpec) and ``model.shard_report``."""
    shard_meta(model, placement, stage_rows=stage_rows)
    materialize(model, device, pack_experts_at_allocation=pack_experts_at_allocation)
    if weights is not None:
        load(model, weights, dialect=dialect, value_transforms=value_transforms)
    else:
        model.shard_report["loaded"] = 0
        model.shard_report["packed_expert_layers"] = _attach_packed_experts(model)
        model.shard_report["packed_proj_sites"] = _attach_packed_proj(model)
    return model


def sum_over_tp_grads(model: Stack, *, grad_of: Callable[[Any], Any] | None = None) -> int:
    """SUM over the TP group the gradients of every parameter whose axis declares ``sum_over_tp``.

    A tensor that is REPLICATED over the TP group but applied PER SHARDED UNIT -- a per-head q/k
    norm gamma, the GDN gated out-norm over value heads -- has a PARTIAL weight gradient on every
    rank: rank ``r`` sees only its own heads. mcore does exactly this for its own
    ``qk_layernorm``/``sequence_parallel`` classes (``finalize_model_grads.py``); the declaration
    (``ShardAxis.reduce``) states which of ours are in that class, and this is the one place that
    performs it. Identity at TP=1.

    ``grad_of`` reads the gradient buffer off a parameter; the default is ``p.grad``. The FSDP2 host
    passes a reader that unwraps a ``DTensor``, and the Megatron host does not use this at all --
    it reduces ``main_grad`` (the DDP buffer view) under mcore's own coalescing, in the finalize hook
    where mcore puts its own.

    ``torch.distributed.all_reduce``, not the pik tree: this is a BACKWARD-tier reduction over a few
    hundred bytes of gamma, every rank issues the identical call on the identical bytes, and an NCCL
    SUM over identical inputs is identical on every rank whatever the channel count. Coalesced per
    (dtype, device) into one collective, then copied BACK into the original buffers -- never
    rebound, because a caller's buffer may be a view into a larger one.
    """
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
    # Literally "replicate", on BOTH sides. A state cache holds whole units: the engine's paged KV
    # cache is addressed by whole kv heads, and on a trainer this is the ACTIVATION count that
    # ``_set_local_dims`` computes the same way -- the split lives in the PARAMETER plan and is
    # undone by ``kv_gather`` before anything is cached.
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
    "shard_plan",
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
    "sum_over_tp_grads",
    "local_state_shape",
    "sharded_state_shapes",
    "HF_DIALECT_NAME",
    "SEAM_ROW_PARALLEL",
    "SEAM_N_LEAVES",
    "SEAM_GROUP",
    "SEAM_OWNER_GROUP",
]
