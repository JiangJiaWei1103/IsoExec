"""``sharded_state_dict`` and the mcore parameter-attribute protocol FROM DECLARATIONS (design 04
section 3 item 1, rulings A4 / A40; ``schema.ShardAxis`` + ``TieDecl`` are the only inputs).

Three load-bearing conventions, each verified against megatron-core 0.19.0 source:

* keep_vars identity -- every ``ShardedTensor.data`` IS the live ``nn.Parameter`` object
  (``transformer/utils.py::sharded_state_dict_default`` passes ``keep_vars=True``; the distributed
  optimizer matches its shards to model params by tensor identity in ``sharded_state_dict``).
  Wrapping / cloning breaks optimizer-state checkpointing silently.
* replica_id 3-tuples as mcore emits them (``utils.py::make_tp_sharded_tensor_for_checkpoint`` ->
  ``(0, 0, dp)`` for a TP-sharded axis with rank offsets ``(dim, tp_rank, tp_size)`` REGARDLESS of
  tp_size; ``make_sharded_tensor_for_checkpoint`` -> ``(0, tp_rank, dp)`` for replicated tensors;
  ``language_module.py`` marks a tied non-owner copy ``shared=True`` and emits it as a replica ->
  ``(1, 0, dp)``; ``moe/experts.py`` uses the EXPERT data-parallel rank in the third slot for expert
  parameters).
* the attribute protocol read by DDP (``allreduce``), the optimizer / clip_grads
  (``tensor_model_parallel``, ``partition_dim``, ``partition_stride``, ``shared``,
  ``is_embedding_or_output_parameter``, ``shared_embedding``) -- stamped from ``ShardAxis`` exactly
  as mcore's own layers stamp them (``tensor_parallel/layers.py::set_tensor_model_parallel_attributes``
  stamps ``tensor_model_parallel=True`` on every column/row-parallel weight even at TP=1;
  ``allreduce=False`` only for expert weights under EP>1, which is what routes them to DDP's
  expert-parallel buffers and to the separate expert optimizer).

Version differences affect two of these attributes:

* ``grad_norm_group`` -- the audit reads it at ``optimizer.py:99-130,218-258,300-355`` and
  ``multi_token_prediction.py:1689``. Those line numbers are the Megatron-LM SOURCE CHECKOUT
  (Megatron-LM commit ``1bece780d``), which calls itself 0.19.0. The INSTALLED
  wheel also calls itself 0.19.0 and does **not** contain the attribute at all: no
  ``GRAD_NORM_GROUP_ATTR``, no ``SEPARATE_GRAD_NORM_GROUPS``, no ``get_grads_for_grad_norm``
  filter, and ``multi_token_prediction.py`` never stamps it. The stamp below is therefore INERT
  against the pinned wheel and load-bearing against the source tree; it is written to the source
  tree's contract (only ``'mtp'`` is a registered group) so a wheel bump cannot make it wrong
  quietly. ``test_grad_norm_group_*`` asserts whichever of the two is installed.
* ``shared_embedding`` -- see ``param_attributes``; mcore stamps it only at PP>1.

Pure functions; torch is only touched by the two entry points that take live parameters. mcore is
imported lazily inside ``build_sharded_state_dict`` (A20).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Mapping

from ...common.vocabulary import LogicalTensor
from ...schema import ShardAxis, TieDecl

if TYPE_CHECKING:  # ``runtimes.parallel`` imports torch at module scope; this module does not (A20)
    from ..parallel import LocalSpec

TP_KINDS = ("col", "row")
# The one grad-norm group Megatron registers in ``SEPARATE_GRAD_NORM_GROUPS`` (optimizer.py); a
# parameter carrying it is EXCLUDED from the main clip-grad norm and clipped under its own norm
# instead. ``_validate_grad_norm_group`` raises on any other string, so the value is not free.
MTP_GRAD_NORM_GROUP = "mtp"
MTP_PARAM_PREFIX = "mtp."
# mcore serializes TE's opaque per-module state under this suffix as a ``ShardedObject``
# (``transformer/utils.py::make_sharded_tensors_for_checkpoint``'s ``extra_state_suffix``).
# Our layers have none, and ``build_sharded_state_dict`` asserts it rather than assuming it.
EXTRA_STATE_SUFFIX = "_extra_state"


@dataclass(frozen=True)
class HostTopology:
    """The ranks the host needs for attribute stamping and checkpoint metadata.

    ``etp_*`` is MCORE's expert-tensor-parallel axis (pinned to 1 by ``make_transformer_config``),
    NOT ``Placement.etp``, which is the unified degree ``shard()`` plans experts with. Two different
    quantities with the same name; ``from_placement`` does not conflate them."""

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
    #: The UNIFIED expert-TP axis (``Placement.etp``): ``tp`` at EP=1, 1 at EP>1. This is the axis
    #: an expert PARAMETER is actually split along, so it is what the checkpoint offsets and the
    #: replica id have to read. ``etp_*`` above is MCORE's expert-tensor-parallel degree, pinned to
    #: 1 by ``make_transformer_config``; the two coincide only at TP=1. (M4 R11: reading ``etp_*``
    #: here is what made every TP rank write the same expert key with different bytes at EP=1/TP>1.)
    expt_tp_rank: int = 0
    expt_tp_size: int = 1
    #: ``Placement.sp``: the residual stream is sequence-sharded over the TP group, so a replicated
    #: parameter consumed ON that stream (the row norms, the final norm) sees only this rank's
    #: tokens and its gradient is a per-rank partial -- see ``param_attributes``.
    sp: bool = False
    #: ``Placement.cp``: context parallelism replicates every parameter over the CP group (each CP
    #: rank sees a different token slice), so for checkpoint purposes a CP rank is one more REPLICA.
    cp_rank: int = 0
    cp_size: int = 1

    @property
    def replica_rank(self) -> int:
        """The index of this rank among the ranks that hold the SAME parameter bytes through data
        movement alone: dense DP x CP, DP-major (``dp_rank`` itself at cp == 1)."""
        return self.dp_rank * self.cp_size + self.cp_rank

    def __post_init__(self) -> None:
        for axis in ("tp", "pp", "dp", "ep", "etp", "expt_tp", "cp"):
            size, rank = getattr(self, f"{axis}_size"), getattr(self, f"{axis}_rank")
            if size < 1 or not (0 <= rank < size):
                raise ValueError(f"HostTopology: {axis}_rank={rank} out of range for {axis}_size={size}")

    @classmethod
    def from_placement(cls, placement, *, expt_dp_rank: int | None = None) -> "HostTopology":
        """From a ``schema.Placement``: every axis but ``etp`` and ``expt_dp_rank`` is read off it.

        ``etp_size`` stays 1 -- this field is MCORE's expert-tensor-parallel degree
        (``TransformerConfig.expert_tensor_parallel_size``), which the host pins to 1, and it is a
        different quantity from ``Placement.etp``, the UNIFIED expert-TP degree ``shard()`` plans
        with (``tp`` at EP=1, 1 at EP>1). They coincide only at TP=1.

        ``expt_dp_rank`` is mcore's ``get_expert_data_parallel_rank()`` and is not derivable from a
        Placement: at EP>1 the expert-DP grid is a different factorization of the same world. The
        worker passes it; the default is the DP rank at EP=1 (where the two grids coincide) and 0
        at EP>1, which is what the caller-less paths (tests, single-process gates) mean."""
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


# ---- ties (A29 / A40) --------------------------------------------------------------------------------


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
    """:func:`tie_roles` plus the names a HOST declares to be replicas for a reason the ``TieDecl``s
    cannot state -- today exactly one: the zero-initialized word-embedding copy the MTP/head stage
    carries at PP>1 (M7-M-8).

    That copy is a replica by POSITION, not by declaration. mcore allocates it whenever
    ``mtp_num_layers > 0``, tied or not (``language_module.py:242-244`` -- the early return is
    skipped for ``share_embeddings_and_output_weights`` OR ``mtp_num_layers``), because the MTP
    rows embed their shifted tokens with the word embedding and they live on the last stage. A
    model with no ``TieDecl`` at all therefore still needs a replica, so the role cannot come from
    ``tie_roles``. Everything downstream (``shared=True``, ``shared_embedding`` at PP>1,
    ``replica_id=(1, 0, dp)`` -- i.e. NOT a main replica, so it is never the writer) is the tie
    machinery unchanged, which is the point of routing it through the same role."""
    roles = tie_roles(ties)
    for name in extra_replicas:
        if roles.get(name, "replica") != "replica":
            raise ValueError(f"{name!r} is a tie OWNER; it cannot also be declared a replica")
        roles[name] = "replica"
    return roles


# ---- attribute protocol (A4 + the optimizer long tail) ---------------------------------------------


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
        "partition_dim": int(axis.dim) if tp_kind else -1,
        "partition_stride": int(axis.stride) if tp_kind else 1,
        "allreduce": not (axis.kind == "expert" and topo.ep_size > 1),
        "shared": tie_role == "replica",
        "is_embedding_or_output_parameter": bool(is_embedding_or_output),
        # A replicated tensor applied PER SHARDED UNIT (a per-head q/k norm, the GDN gated out-norm
        # over value heads) has a PARTIAL weight gradient on every TP rank, so the grads carry a SUM
        # all-reduce over the TP group in finalize -- exactly what mcore does for
        # ``q_layernorm``/``k_layernorm`` under ``config.qk_layernorm``. The PARAMETER states it
        # (``ShardAxis.reduce``); the host used to derive it from a suffix table.
        #
        # Sequence parallelism adds a second class: a replicated norm weight applied ON the
        # sequence-sharded residual stream (``pre_attn_norm``, ``pre_mlp_norm``, ``lm.final_norm``)
        # sees only this rank's token chunk, so its gradient is the partial sum over those tokens
        # and the same TP SUM completes it -- mcore's ``sequence_parallel`` branch of
        # finalize_model_grads, which the pin table switches off. The q/k norms and the GDN out-norm
        # run after the gather and see every token; they keep their own ``sum_over_tp`` reason.
        "reduce_grad_over_tp": axis.reduce == "sum_over_tp" or (topo.sp and is_sequence_stream_norm(lt.name)),
        # NOT an mcore attribute, and it exists because mcore has NO VOCABULARY for this question.
        # "Do all ranks of the TP group hold the same bytes for this tensor?" is what
        # `megatron_worker._isoexec_sync_replicated_params` needs before it broadcasts TP-rank-0's
        # copy TP-wide, and mcore answers it with two bits that are each about something else:
        # `tensor_model_parallel` is "sharded on the TP axis" and `allreduce` is `is_expert_parallel`
        # (param_and_grad_buffer.py:860 -- `not getattr(param, 'allreduce', True)`), i.e. "owned by
        # exactly one EP rank". An `expert` tensor at EP=1 is neither, so it read as replicated and
        # was overwritten -- while `Placement.etp` is the TP axis at EP=1, so the ranks of
        # one TP group hold DIFFERENT expert shards and rank 0's copy is the wrong answer for all
        # of them. An expert tensor is never TP-replicated at any placement: at ETP>1 it is split
        # along the expert-tensor axis, at EP>1 it is owned by disjoint EP ranks, and ETP*EP=TP*DP
        # leaves no third case. So the kind decides, and the kind is stated rather than inferred.
        "isoexec_tp_replicated": axis.kind not in TP_KINDS and axis.kind != "expert",
    }
    if tie_role is not None and topo.pp_size > 1:
        # NARROWED (M7-M-2, audit A3). ``shared_embedding`` is not "this tensor is tied"; it is
        # "give this tensor its OWN distributed-optimizer bucket". mcore reads it at
        # ``distrib_optimizer.py:508`` (``_does_param_require_new_bucket``), at
        # ``optimizer/__init__.py:205`` (MuP embedding-class grouping) and at
        # ``layer_wise_optimizer.py:248-255`` (``_emit_bucket(shared_embedding=True)``), and mcore
        # itself stamps it in exactly two places, BOTH under PP>1
        # (``language_module.py:255-273``):
        #   * the OWNER on the pp-FIRST stage (``pre_process and not post_process``), :259;
        #   * the zero-initialized REPLICA on the head / MTP stage (``not pre_process``), :273,
        #     which is also the only place ``shared = True`` is set.
        # At ``pipeline_model_parallel_size == 1`` mcore RETURNS EARLY (:246-250) having set only
        # ``zero_out_wgrad``; it stamps ``shared_embedding`` on nothing. We used to stamp it on
        # every tensor named by a TieDecl at every PP size, which at PP=1 split a bucket mcore
        # would not have split -- and the DistOpt bucket layout IS the optimizer checkpoint
        # layout (``param_and_grad_buffer.py:1166`` builds buffers in reverse,
        # ``distrib_optimizer.py:532`` aligns to 64 elements), so it was a gratuitous
        # incompatibility with a stock-mcore checkpoint of the same model.
        # At PP>1 exactly one of {owner, replica} is local to a stage, so ``tie_role is not None``
        # selects precisely mcore's set. (The PP>1 tied build is refused today --
        # ``host.IsoExecModel.__init__`` A40 -- and M-8 is what allocates the replica;
        # this stamp is already correct for it.)
        attrs["shared_embedding"] = True
    if is_trained_mtp:
        # Megatron tags MTP-row parameters so the optimizer clips their gradients under a SEPARATE
        # norm (``get_grads_for_grad_norm(None)`` excludes them). Only trained rows: a frozen row
        # (``freeze_mtp=True``, the host's default) has no gradient to clip, and tagging it would
        # advertise a group the optimizer then finds empty.
        attrs["grad_norm_group"] = MTP_GRAD_NORM_GROUP
    return attrs


def stamp_param_attributes(
    named_params: Mapping[str, object],
    table: Mapping[str, LogicalTensor],
    topo: HostTopology,
    *,
    ties: Iterable[TieDecl] = (),
    embedding_or_output_names: Iterable[str] = ("lm.embed.weight", "lm.head.weight"),
    extra_replicas: Iterable[str] = (),
) -> dict[str, dict[str, object]]:
    """Stamp every parameter; returns ``{name: attrs}`` for the report. Refuses a parameter the
    declarations do not know (a name drift would otherwise silently get mcore's defaults).

    ``named_params`` holds live ``nn.Parameter`` objects (it is ``dict(model.named_parameters())``
    at every call site); ``requires_grad`` is read off them directly, not with a default -- a
    mapping of anything else is a caller error and should say so."""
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


# ---- checkpoint metadata --------------------------------------------------------------------------------


def expert_checkpoint_key(name: str) -> tuple[str, int] | None:
    """``("lm.layers.0.mlp.experts.gate", 3)`` for ``"lm.layers.0.mlp.experts.3.gate"``.

    mcore's own expert idiom (``moe/experts.py::SequentialMLP.sharded_state_dict``): the CHECKPOINT
    key carries no expert index -- the index becomes a PREPENDED rank offset
    ``(len(sharded_offsets), global_expert_id, num_global_experts)`` so every EP degree writes the
    same global tensor and a checkpoint written at EP=2 loads at EP=1. Returns ``None`` for a name
    with no ``.experts.<digits>.`` segment."""
    parts = name.split(".")
    for i, part in enumerate(parts):
        if part == "experts" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return ".".join(parts[: i + 1] + parts[i + 2 :]), int(parts[i + 1])
    return None


def expert_counts(table: Mapping[str, LogicalTensor]) -> dict[str, int]:
    """``checkpoint key -> number of GLOBAL experts`` declared for it.

    Read off the DECLARATIONS (the full ``sub_tensor_table``, which names every expert whether or
    not this rank owns it), never off ``named_parameters()`` -- at EP>1 this rank holds 1/EP of them
    and the global expert count is exactly the fragmentation the offset needs."""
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
    """mcore's ``(PP, TP, DP)`` replica-id convention, per kind.

    A slot is 0 when the tensor's OFFSETS already distinguish this rank's bytes, and carries the
    rank when they do not (the rank is then a replica index). ``is_main_replica`` is "all three
    zero" (``dist_checkpointing/core.py``), and ``_validate_sharding_for_key`` requires exactly one
    main replica per chunk (``validation.py:441-448``) -- so a wrong slot is either a lost write or
    a duplicate-write error, never silence.

    * tied non-owner -> ``(1, 0, dp)``: mcore's own marker for a copy that must not be written;
    * ``col``/``row`` -> ``(0, 0, dp)``: the TP offsets carry the split;
    * ``expert`` -> ``(0, 0, dp | expt_dp)``. The TP slot is always 0: two TP peers never hold the
      same expert bytes. At EP=1 the unified expert-TP offset separates them; at EP>1 mcore's own
      grid varies ``ep`` ACROSS the TP group (order ``tp-cp-ep-dp-pp`` with
      ``expert_tensor_parallel_size`` pinned to 1, so ``ep`` is the fast expert axis) and the
      expert-id offset separates them. What is left is the REPLICA axis, and it is a different
      group in the two cases:

      - EP>1, ETP=1: mcore's EXPERT data-parallel rank (``moe/experts.py:1298``);
      - EP=1, ETP=TP: the plain DP rank, and it is READ HERE rather than taken from
        ``topo.expt_dp_rank`` precisely so a caller cannot get it wrong. mcore's expert-DP grid
        counts OUR TP ranks as expert-DP replicas (mcore's own expert-TP degree is pinned to 1
        while ``Placement.etp`` is ``tp``), so a worker that fills ``HostTopology`` from the live
        mesh -- the obvious thing to do -- hands the two expert-TP shards different replica ids and
        leaves one of them with no main replica at all. Measured while building the EP lane:
        ``gate_megatron --tp 2`` with ``expt_dp_rank=mpu.get_expert_data_parallel_rank()``
        raised ``Invalid access pattern for ... 'lm.layers.0.mlp.experts.gate' ...
        axis_fragmentations=(8, 2, 1)`` with every ``[e][1]`` chunk written zero times.

      Reading mcore's pinned-to-1 ``etp_rank`` for the TP slot AND emitting no expert-TP offset is
      M4 R11's gap: at EP=1/TP>1 it gave every TP rank ``(0, 0, dp)`` on a key with no offset, i.e.
      TP-many main replicas of one chunk holding different bytes.
    * replicated -> ``(0, tp, dp)``: every TP rank holds the same bytes.
    """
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
    """The ``(axis, rank, fragments)`` triple(s) for a TP-sharded logical tensor (none otherwise).

    Every triple describes a REGULAR grid: ``from_rank_offsets`` sets
    ``global_offset[axis] = rank * local_shape[axis]`` (``mapping.py:228-231``), so
    ``global_offset % local_shape == 0`` -- the invariant ``local_chunk_offset_in_global``
    (``mapping.py:168``) asserts and the whole save path rests on -- holds by construction as long
    as every rank's local shape along the axis is the same. Both remaining branches raise rather
    than emit an irregular grid.

    ``policy`` is ``LocalSpec.policy`` -- what ``shard()`` did when the TP degree exceeded the
    tensor's declared unit count (``None`` when it did not). ``"split"`` (the trainer branch of
    decision 1) cuts the dim into ``tp`` equal contiguous pieces, i.e. the ORDINARY stride-1 grid,
    so the offsets are the ordinary ones and the kv projections below TP need no special case at
    all. ``"replicate"`` gives ``tp // units`` ranks the same bytes and has no ``from_rank_offsets``
    spelling; it is an ENGINE plan, and engine plans never reach ``sharded_state_dict``.

    ``expert`` axes are NOT handled here -- their offsets are two-dimensional (expert id x expert-TP
    shard) and the split dim is role-dependent, so ``expert_rank_offsets`` owns them.
    """
    if axis.kind not in TP_KINDS:
        return ()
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
    """``(checkpoint_key_suffix, offsets, prepend_axis_num, expert_tp_split)`` for one expert tensor.

    The expert id is a PREPENDED axis (mcore ``moe/experts.py:1274-1279``), so the global tensor is
    ``[E, *local_shape]`` and every rank writes its own experts into it. At EP=1 the unified plan
    also splits each expert along ``Placement.etp == tp`` (``parallel.shard_plan``'s
    ``_EXPERT_ROLE_AXIS``: fc1-like roles on dim 0, fc2-like on dim 1), which needs a SECOND offset
    -- the one M4 R11 records as missing.

    ``spec`` is this tensor's row of ``model.unified.shard_plan``, i.e. a
    ``runtimes.parallel.LocalSpec``, and its ``dim`` is READ, not sniffed: ``shard_plan`` is the one
    thing that knows which axis a given expert ROLE is split along, and a name whose row is missing
    at ETP>1 is refused below rather than silently emitted with no expert-TP offset.
    """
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
    param: object,
    axis: ShardAxis,
    topo: HostTopology,
    *,
    policy: str | None = None,
    sharded_offsets: tuple[tuple[int, int, int], ...] = (),
    replica: tuple[int, int, int] = (0, 0, 0),
):
    """One ``ShardedTensorFactory`` for a tensor whose sharded dim is a CONCAT of independently
    sharded segments -- the GDN ``conv_w`` channel axis (q | k | v, and q/k count key heads while v
    counts value heads, so the three do not share a granule).

    Such a tensor is not one regular grid: rank r holds ``[q_r | k_r | v_r]``, whose global offset
    is not ``r * local_shape``. It is THREE regular grids, and mcore's own idiom for exactly that
    shape is ``transformer/mlp.py::apply_swiglu_sharded_factory`` (read in the INSTALLED wheel,
    ``:406-470``): a ``ShardedTensorFactory`` that ``chunk``s on save and ``cat``s on load, with one
    ``ShardedTensor`` per piece. The swiglu case has two equal halves and can therefore reuse one
    key with a doubled fragmentation; our segments have different sizes, so each gets its own key --
    which is what the factory's ``singleton_local_shards`` branch (``:430-435``) does too.

    The merge is mcore's own ``cat_with_oom_fallback`` (``transformer/utils.py:80``), i.e.
    ``torch.cat`` over the returned list along dim 0, which is the inverse of the split as long as
    the sharded dim IS dim 0 -- refused otherwise rather than silently transposed.

    ``policy`` is ``LocalSpec.policy`` for this tensor (``None`` when no segment is below TP, which
    is every shipped configuration). The caller reads it off the plan; ``"refuse"`` is the default
    here because a below-units GDN segment has no gather seam and must not be guessed at.
    """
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
    # Per-segment LOCAL extents, from ``shard()``'s own range arithmetic -- never recomputed here.
    from ..parallel import colwise_ranges, ranges_extent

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

    return ShardedTensorFactory(key, param, build_fn, cat_with_oom_fallback, replica)


def plan_needs(axis: ShardAxis, topo: HostTopology) -> str | None:
    """What this tensor's ``LocalSpec`` is REQUIRED for at ``topo``, or ``None`` when the shape is
    describable from the declaration alone.

    Three shapes need the plan and nothing else does: an ``expert`` axis when the unified expert-TP
    degree is above 1 (only ``shard_plan`` knows which axis the ROLE is split along), a ``col``/
    ``row`` axis with fewer declared units than TP ranks (only the plan knows whether decision 1
    split or replicated it), and a ``segments`` axis with a segment below TP (same question, per
    segment)."""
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
    """This name's row of the shard plan, refusing when the shape needs one and there is none.

    ``None`` is a legitimate answer for the tensors :func:`plan_needs` clears: a caller with no plan
    at all (the meta-model tests, a host that never sharded) still gets the ordinary grid. What is
    NOT legitimate is emitting a tensor whose offsets depend on a branch nobody recorded, which is
    what a ``getattr(spec, ..., None)`` default would have done silently."""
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
    named_params: Mapping[str, object],
    table: Mapping[str, LogicalTensor],
    topo: HostTopology,
    *,
    ties: Iterable[TieDecl] = (),
    extra_replicas: Iterable[str] = (),
    prefix: str = "",
    sharded_offsets: tuple[tuple[int, int, int], ...] = (),
    shard_plan: "Mapping[str, LocalSpec] | None" = None,
) -> dict:
    """``{prefix + logical_name: ShardedTensor | ShardedTensorFactory}`` with ``.data`` being the
    live parameter (keep_vars identity). ``sharded_offsets`` (PP-related prepends a super-module
    already applied) are passed through exactly as mcore's own modules do.

    Three shapes, one per parameter kind, and every one of them a REGULAR grid:

    * ``col``/``row``/``replicated`` -- one ``ShardedTensor`` on the ordinary stride-1 TP grid.
      Below-units kv projections are contiguous sub-head slices on a trainer (M4 decision 1), which
      IS that grid; the refusal survives only for ``policy == "replicate"``, which trainers no
      longer produce.
    * ``col`` with ``segments`` (GDN ``conv_w``) -- a ``ShardedTensorFactory``, one regular grid per
      segment (:func:`segment_sharded_factory`).
    * ``expert`` -- one ``ShardedTensor`` per LOCAL expert, keyed WITHOUT the expert index and
      carrying the global expert id as a prepended offset (:func:`expert_rank_offsets`). The DICT
      key keeps the index (it is the ``named_parameters()`` FQN ``load_state_dict`` needs); only the
      ShardedTensor's ``key`` drops it -- mcore does the same at ``moe/experts.py:1288-1296``.

    Non-owned experts are not here at all: M4's ``shard_meta`` unregisters them, so
    ``named_parameters()`` is exactly this rank's own set. A zero-extent expert shard would be
    rejected outright (``dist_checkpointing/validation.py``).

    No ``_extra_state`` is emitted: the loop is over PARAMETERS, and our layers keep no
    TE-style opaque per-module state to serialize. Asserted, so a future non-parameter entry
    cannot slip in silently.

    ``shard_plan`` is ``model.unified.shard_plan`` -- ``{logical name: runtimes.parallel.LocalSpec}``.
    Its ``LocalSpec`` is what tells this function the below-units branch (``policy``) and the
    expert-TP split dim (``dim``); both are read as ATTRIBUTES of our own dataclass, not sniffed
    with ``getattr`` defaults, so a field rename is an AttributeError here rather than a silently
    unsharded tensor. ``plan_entry`` refuses up front for any name whose SHAPE needs a row and does
    not have one.
    """
    from megatron.core.dist_checkpointing.mapping import ShardedTensor

    roles = replica_roles(ties, extra_replicas)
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
                dict_key,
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
                dict_key,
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
    """Conformance row: every sharded entry's ``.data`` IS the parameter object it names. Returns the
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
