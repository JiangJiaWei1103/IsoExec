"""Derive Megatron parameter attributes and checkpoint layouts from tensor declarations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Mapping, Any, cast

from isoexec.schema import LogicalTensor
from isoexec.schema import ShardAxis, TieDecl

if TYPE_CHECKING:  # ``runtimes.parallel`` imports torch at module scope; this module does not (A20)
    import torch
    from isoexec.runtimes.parallel import LocalSpec

TP_KINDS = ("col", "row")
# Clip trained MTP parameters in their separate gradient-norm group.
MTP_GRAD_NORM_GROUP = "mtp"
MTP_PARAM_PREFIX = "mtp."
# Recognize Megatron's suffix for opaque module checkpoint state.
EXTRA_STATE_SUFFIX = "_extra_state"


@dataclass(frozen=True)
class HostTopology:
    """The ranks the host needs for attribute stamping and checkpoint metadata."""

    tp_rank: int = 0
    tp_size: int = 1
    pp_rank: int = 0
    pp_size: int = 1
    dp_rank: int = 0
    dp_size: int = 1
    ep_rank: int = 0
    ep_size: int = 1
    etp_rank: int = 0
    etp_size: int = 1
    expt_dp_rank: int = 0
    #: Use TP as expert TP at EP=1, and whole experts at EP>1.
    expt_tp_rank: int = 0
    expt_tp_size: int = 1
    #: Sequence-sharded norm weights need a TP sum of their partial gradients.
    sp: bool = False
    #: Context-parallel ranks are checkpoint replicas of the same parameters.
    cp_rank: int = 0
    cp_size: int = 1

    @property
    def replica_rank(self) -> int:
        """The index of this rank among the ranks that hold the same parameter bytes through data
        movement alone: dense DP x CP, DP-major (``dp_rank`` itself at cp == 1)."""
        return self.dp_rank * self.cp_size + self.cp_rank

    def __post_init__(self) -> None:
        for axis in ("tp", "pp", "dp", "ep", "etp", "expt_tp", "cp"):
            size, rank = getattr(self, f"{axis}_size"), getattr(self, f"{axis}_rank")
            if size < 1 or not (0 <= rank < size):
                raise ValueError(f"HostTopology: {axis}_rank={rank} out of range for {axis}_size={size}")

    @classmethod
    def from_placement(cls, placement, *, expt_dp_rank: int | None = None) -> "HostTopology":
        """From a `schema.Placement`: every axis but `etp` and `expt_dp_rank` is read off it."""
        return cls(
            sp=bool(getattr(placement, "sp", False)),
            tp_rank=placement.tp.rank,
            tp_size=placement.tp.size,
            pp_rank=placement.pp.rank,
            pp_size=placement.pp.size,
            dp_rank=placement.dp.rank,
            dp_size=placement.dp.size,
            ep_rank=placement.ep.rank,
            ep_size=placement.ep.size,
            expt_dp_rank=(
                (placement.dp.rank if placement.ep.size == 1 else 0) if expt_dp_rank is None else int(expt_dp_rank)
            ),
            expt_tp_rank=placement.etp.rank,
            expt_tp_size=placement.etp.size,
            cp_rank=placement.cp.rank,
            cp_size=placement.cp.size,
        )




def tie_roles(ties: Iterable[TieDecl]) -> dict[str, str]:
    """logical name -> ``"owner"`` | ``"replica"`` for every tensor named by a TieDecl (the single
    emitting owner is ``TieDecl.logical`` when ``owner == "first"``, else the named alias)."""
    roles: dict[str, str] = {}
    for t in ties:
        names = (t.logical,) + tuple(t.aliases)
        owner = t.logical if t.owner == "first" else t.owner
        if owner not in names:
            raise ValueError(f"TieDecl {t.logical!r}: owner {owner!r} is neither the logical name nor an alias")
        for n in names:
            role = "owner" if n == owner else "replica"
            if roles.get(n, role) != role:
                raise ValueError(f"tied tensor {n!r} declared with two roles")
            roles[n] = role
    return roles


def replica_roles(ties: Iterable[TieDecl], extra_replicas: Iterable[str] = ()) -> dict[str, str]:
    """Include declared ties and host-required replicas, including the MTP embedding copy."""
    roles = tie_roles(ties)
    for name in extra_replicas:
        if roles.get(name, "replica") != "replica":
            raise ValueError(f"{name!r} is a tie OWNER; it cannot also be declared a replica")
        roles[name] = "replica"
    return roles




_SEQUENCE_STREAM_NORM_SUFFIXES = (".pre_attn_norm.weight", ".pre_mlp_norm.weight")


def is_sequence_stream_norm(name: str) -> bool:
    """A replicated norm weight applied on the residual stream BETWEEN the TP seams: under sequence
    parallelism its input is this rank's token chunk."""
    return name == "lm.final_norm.weight" or name.endswith(_SEQUENCE_STREAM_NORM_SUFFIXES)


def param_attributes(
    lt: LogicalTensor,
    topo: HostTopology,
    *,
    tie_role: str | None = None,
    is_embedding_or_output: bool = False,
    is_trained_mtp: bool = False,
) -> dict[str, object]:
    """The mcore attributes to stamp on the parameter holding logical tensor ``lt``."""
    axis = lt.shard
    tp_kind = axis.kind in TP_KINDS
    if tp_kind and axis.dim is None:
        raise ValueError(f"{lt.name}: {axis.kind} ShardAxis needs a dim")
    attrs: dict[str, object] = {
        "tensor_model_parallel": tp_kind,
        "partition_dim": int(axis.dim) if tp_kind and axis.dim is not None else -1,
        "partition_stride": int(axis.stride) if tp_kind else 1,
        "allreduce": not (axis.kind == "expert" and topo.ep_size > 1),
        "shared": tie_role == "replica",
        "is_embedding_or_output_parameter": bool(is_embedding_or_output),
        # Sum declared per-unit and sequence-sharded norm gradients over TP.
        "reduce_grad_over_tp": axis.reduce == "sum_over_tp" or (topo.sp and is_sequence_stream_norm(lt.name)),
        # Track identical TP replicas separately from Megatron's shard and expert-reduction attributes.
        "isoexec_tp_replicated": axis.kind not in TP_KINDS and axis.kind != "expert",
    }
    if tie_role is not None and topo.pp_size > 1:
        # Mark pipeline embedding sharing only where a separate optimizer bucket is required.
        attrs["shared_embedding"] = True
    if is_trained_mtp:
        # Assign separate MTP gradient norms only to trainable rows.
        attrs["grad_norm_group"] = MTP_GRAD_NORM_GROUP
    return attrs


def stamp_param_attributes(
    named_params: Mapping[str, Any],
    table: Mapping[str, LogicalTensor],
    topo: HostTopology,
    *,
    ties: Iterable[TieDecl] = (),
    embedding_or_output_names: Iterable[str] = ("lm.embed.weight", "lm.head.weight"),
    extra_replicas: Iterable[str] = (),
) -> dict[str, dict[str, object]]:
    """Stamp every parameter; returns `{name: attrs}` for the report."""
    roles = replica_roles(ties, extra_replicas)
    eo = set(embedding_or_output_names)
    out: dict[str, dict[str, object]] = {}
    for name, p in named_params.items():
        lt = table.get(name)
        if lt is None:
            raise KeyError(f"parameter {name!r} is not in the declared sub-tensor table")
        attrs = param_attributes(
            lt,
            topo,
            tie_role=roles.get(name),
            is_embedding_or_output=name in eo,
            is_trained_mtp=name.startswith(MTP_PARAM_PREFIX) and p.requires_grad,
        )
        for k, v in attrs.items():
            setattr(p, k, v)
        out[name] = attrs
    return out




def expert_checkpoint_key(name: str) -> tuple[str, int] | None:
    """Separate an expert's global index from its logical checkpoint key."""
    parts = name.split(".")
    for i, part in enumerate(parts):
        if part == "experts" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return ".".join(parts[: i + 1] + parts[i + 2 :]), int(parts[i + 1])
    return None


def expert_counts(table: Mapping[str, LogicalTensor]) -> dict[str, int]:
    """Return each checkpoint key's declared global expert count."""
    out: dict[str, int] = {}
    for name, lt in table.items():
        if lt.shard.kind != "expert":
            continue
        parsed = expert_checkpoint_key(name)
        if parsed is None:
            raise ValueError(f"{name}: ShardAxis('expert') on a name with no .experts.<id>. segment")
        key, eid = parsed
        out[key] = max(out.get(key, 0), eid + 1)
    return out


def replica_id(
    axis: ShardAxis,
    topo: HostTopology,
    *,
    tie_role: str | None = None,
    expert_tp_split: bool = False,
) -> tuple[int, int, int]:
    """Derive Megatron checkpoint replica identifiers from each parameter's placement."""
    if tie_role == "replica":
        return (1, 0, topo.replica_rank)
    if axis.kind in TP_KINDS:
        return (0, 0, topo.replica_rank)
    if axis.kind == "expert":
        return (0, 0, topo.replica_rank if expert_tp_split else topo.expt_dp_rank)
    return (0, topo.tp_rank, topo.replica_rank)


def tp_rank_offsets(
    axis: ShardAxis,
    topo: HostTopology,
    *,
    prepend_axis_num: int = 0,
    policy: str | None = None,
) -> tuple[tuple[int, int, int], ...]:
    """Return checkpoint offsets for a tensor-parallel shard."""
    if axis.kind not in TP_KINDS:
        return ()
    if axis.dim is None:
        raise ValueError("A tensor-parallel checkpoint axis must declare its dimension")
    if axis.units is not None and topo.tp_size > axis.units and policy != "split":
        raise NotImplementedError(
            f"units={axis.units} < tp_size={topo.tp_size} under below-units policy {policy!r}: a replicated "
            "shard has no rank-offset spelling (tp // units ranks hold the same bytes). Only the trainer "
            "'split' policy is a regular grid."
        )
    if axis.stride != 1:
        raise NotImplementedError("interleaved partition_stride > 1 checkpoint offsets are not implemented")
    return ((int(axis.dim) + prepend_axis_num, topo.tp_rank, topo.tp_size),)


def expert_rank_offsets(
    name: str,
    topo: HostTopology,
    *,
    num_global_experts: int,
    prepend_axis_num: int,
    spec: "LocalSpec | None" = None,
) -> tuple[str, tuple[tuple[int, int, int], ...], int, bool]:
    """Return checkpoint naming and offsets for one expert tensor."""
    parsed = expert_checkpoint_key(name)
    if parsed is None:
        raise ValueError(f"{name}: ShardAxis('expert') on a name with no .experts.<id>. segment")
    key, eid = parsed
    if not 0 <= eid < num_global_experts:
        raise ValueError(f"{name}: expert id {eid} outside the declared {num_global_experts} experts")
    offsets: tuple[tuple[int, int, int], ...] = ((prepend_axis_num, eid, num_global_experts),)
    split = topo.expt_tp_size > 1
    if split:
        dim = None if spec is None else spec.dim
        if dim is None:
            raise NotImplementedError(
                f"{name}: expert-TP degree {topo.expt_tp_size} > 1 but the shard plan carries no split dim "
                "for this tensor -- sharded_state_dict cannot invent the role's axis"
            )
        offsets += ((int(dim) + prepend_axis_num + 1, topo.expt_tp_rank, topo.expt_tp_size),)
    return key, offsets, prepend_axis_num + 1, split


def segment_sharded_factory(
    key: str,
    param: torch.Tensor,
    axis: ShardAxis,
    topo: HostTopology,
    *,
    policy: str | None = None,
    sharded_offsets: tuple[tuple[int, int, int], ...] = (),
    replica: tuple[int, int, int] = (0, 0, 0),
):
    """Build a checkpoint factory for independently sharded segments of a packed tensor."""
    from megatron.core.dist_checkpointing.mapping import (
        ShardedTensor,
        ShardedTensorFactory,
    )
    from megatron.core.transformer.utils import cat_with_oom_fallback

    if axis.dim != 0:
        raise NotImplementedError(f"{key}: segment-wise sharding is only spelled for dim 0, got {axis.dim!r}")
    if axis.segments is None:
        raise ValueError(f"{key}: segment_sharded_factory on an axis with no segments")
    prepend = len(sharded_offsets)
    tp, tp_rank = topo.tp_size, topo.tp_rank
    # Per-segment local extents, from ``shard()``'s own range arithmetic -- never recomputed here.
    from isoexec.runtimes.parallel import colwise_ranges, ranges_extent

    below = policy or "refuse"
    locals_ = [
        ranges_extent(colwise_ranges(size, tp, tp_rank, units=units, below_units=below))
        for size, units in axis.segments
    ]
    sizes = tuple(size for size, _ in axis.segments)

    def build_fn(k: str, t, replica_id, flattened_range):
        if flattened_range is not None:
            raise NotImplementedError(f"{k}: a flattened segment factory is not spelled (optimizer shard)")
        out = []
        off = 0
        for i, (extent, size) in enumerate(zip(locals_, sizes)):
            if size % extent != 0:
                raise NotImplementedError(
                    f"{k}: segment {i} of {size} does not split into equal {extent}-row pieces at tp={tp}"
                )
            out.append(
                ShardedTensor.from_rank_offsets(
                    f"{k}_seg{i}",
                    t.narrow(0, off, extent),
                    *sharded_offsets,
                    (prepend, tp_rank, size // extent),
                    replica_id=replica_id,
                    prepend_axis_num=prepend,
                )
            )
            off += extent
        if off != t.shape[0]:
            raise ValueError(f"{k}: segments cover {off} of {t.shape[0]} rows")
        return out

    # The pinned factory implementation accepts nested lists; its public
    # FactoryBuildFn annotation describes only dictionaries.
    return cast(Any, ShardedTensorFactory)(key, param, build_fn, cat_with_oom_fallback, replica)


def plan_needs(axis: ShardAxis, topo: HostTopology) -> str | None:
    """Identify parameters whose checkpoint layout requires the resolved shard plan."""
    if axis.kind == "expert":
        return "the expert-TP split dim" if topo.expt_tp_size > 1 else None
    if axis.segments is not None:
        below = [u for _, u in axis.segments if u is not None and u < topo.tp_size]
        return "the below-units branch of a segment" if below else None
    if axis.kind in TP_KINDS and axis.units is not None and axis.units < topo.tp_size:
        return "the below-units branch (decision 1: split on a trainer, replicate on an engine)"
    return None


def plan_entry(
    name: str, axis: ShardAxis, topo: HostTopology, shard_plan: "Mapping[str, LocalSpec] | None"
) -> "LocalSpec | None":
    """This name's row of the shard plan, refusing when the shape needs one and there is none."""
    spec = None if shard_plan is None else shard_plan.get(name)
    if spec is not None:
        return spec
    need = plan_needs(axis, topo)
    if need is not None:
        raise ValueError(
            f"{name}: sharded_state_dict needs this tensor's LocalSpec for {need}, and the shard plan "
            f"{'was not supplied' if shard_plan is None else 'has no row for it'}"
        )
    return None


def build_sharded_state_dict(
    named_params: Mapping[str, torch.Tensor],
    table: Mapping[str, LogicalTensor],
    topo: HostTopology,
    *,
    ties: Iterable[TieDecl] = (),
    extra_replicas: Iterable[str] = (),
    prefix: str = "",
    sharded_offsets: tuple[tuple[int, int, int], ...] = (),
    shard_plan: "Mapping[str, LocalSpec] | None" = None,
) -> dict:
    """Build sharded checkpoint entries that reference the live local parameters."""
    from megatron.core.dist_checkpointing.mapping import ShardedTensor

    declared_ties = tuple(ties)
    roles = replica_roles(declared_ties, extra_replicas)
    keys = {}
    for tie in declared_ties:
        owner = tie.logical if tie.owner == "first" else tie.owner
        keys.update({name: owner for name in (tie.logical, *tie.aliases)})
    prepend = len(sharded_offsets)
    counts = expert_counts(table)
    out: dict = {}
    for name, p in named_params.items():
        lt = table.get(name)
        if lt is None:
            raise KeyError(f"parameter {name!r} is not in the declared sub-tensor table")
        if name.endswith(EXTRA_STATE_SUFFIX):
            raise ValueError(f"{name!r}: the unified model emits no {EXTRA_STATE_SUFFIX} entries")
        role = roles.get(name)
        spec = plan_entry(name, lt.shard, topo, shard_plan)
        dict_key = f"{prefix}{name}"
        storage_key = f"{prefix}{keys.get(name, name)}"
        if lt.shard.kind == "expert":
            parsed = expert_checkpoint_key(name)
            assert parsed is not None  # expert_counts already refused a nameless expert
            suffix, offsets, ep_prepend, split = expert_rank_offsets(
                name,
                topo,
                num_global_experts=counts[parsed[0]],
                prepend_axis_num=prepend,
                spec=spec,
            )
            out[dict_key] = ShardedTensor.from_rank_offsets(
                f"{prefix}{suffix}",
                p,
                *sharded_offsets,
                *offsets,
                replica_id=replica_id(lt.shard, topo, tie_role=role, expert_tp_split=split),
                prepend_axis_num=ep_prepend,
            )
        elif lt.shard.segments is not None:
            out[dict_key] = segment_sharded_factory(
                storage_key,
                p,
                lt.shard,
                topo,
                policy=None if spec is None else spec.policy,
                sharded_offsets=tuple(sharded_offsets),
                replica=replica_id(lt.shard, topo, tie_role=role),
            )
        else:
            offsets = tuple(sharded_offsets) + tp_rank_offsets(
                lt.shard,
                topo,
                prepend_axis_num=prepend,
                policy=None if spec is None else spec.policy,
            )
            out[dict_key] = ShardedTensor.from_rank_offsets(
                storage_key,
                p,
                *offsets,
                replica_id=replica_id(lt.shard, topo, tie_role=role),
                prepend_axis_num=prepend,
            )
        if out[dict_key].data is not p:
            raise RuntimeError(f"{dict_key}: ShardedTensor.data lost keep_vars identity")
    return out


def check_keep_vars_identity(
    sharded: Mapping[str, object], named_params: Mapping[str, object], prefix: str = ""
) -> int:
    """Conformance row: every sharded entry's ``.data`` is the parameter object it names. Returns the
    number of entries checked; raises on the first violation."""
    n = 0
    for name, p in named_params.items():
        st = sharded[f"{prefix}{name}"]
        if getattr(st, "data", None) is not p:
            raise AssertionError(f"{prefix}{name}: sharded .data is not the live parameter")
        n += 1
    return n


__all__ = [
    "TP_KINDS",
    "MTP_GRAD_NORM_GROUP",
    "MTP_PARAM_PREFIX",
    "EXTRA_STATE_SUFFIX",
    "HostTopology",
    "tie_roles",
    "replica_roles",
    "param_attributes",
    "stamp_param_attributes",
    "replica_id",
    "tp_rank_offsets",
    "expert_checkpoint_key",
    "expert_counts",
    "expert_rank_offsets",
    "plan_needs",
    "plan_entry",
    "segment_sharded_factory",
    "build_sharded_state_dict",
    "check_keep_vars_identity",
]
