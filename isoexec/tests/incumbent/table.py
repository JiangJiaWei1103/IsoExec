"""Independent incumbent table placement for resolution and seam parity tests. Derive bindings from
ModelConfig and Placement without reading component trees.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Mapping

import torch

from isoexec.tests.incumbent.bindings import ALL_GATHER, CP_GATHER, ROW_PARALLEL, TP_COPY, TREE_ALL_REDUCE
from isoexec.tests.incumbent.bindings import OpBinding, OpTable
from isoexec.ops.collectives.tp_bytes import make_vocab_parallel_embed
from isoexec.ops.collectives.tp_tree import (
    make_row_parallel,
    make_row_parallel_partial,
    make_row_parallel_rs,
    make_tree_all_reduce,
)
from isoexec.ops.moe.expert_parallel import (
    EP_WIRE_DTYPE,
    SEAM_N_LEAVES,
    ep_combine,
    expert_dispatch,
    expert_reduce,
)
from isoexec.runtimes.parallel import (
    SEAM_GROUP,
    SEAM_TP_COPY,
    SEAM_OWNER_GROUP,
    SEAM_ROW_PARALLEL,
    ExpertParallel,
    ShardError,
    expert_parallel,
)
from isoexec.schema import Placement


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
    """Add shared outputs to folded expert rows, matching local slices. Preserve the base
    implementation ID; EP movement pins are not digested unless declared as implementation
    inputs.
    """
    from isoexec.nn.moe import EP_FOLD  # ONE spelling of the movement, shared by the two tiers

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
        from isoexec.ops.collectives.cp_gather import make_cp_attention_core, make_cp_gather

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
        from isoexec.ops.collectives.tp_bytes import make_all_gather, make_seq_all_gather, make_tp_copy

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
