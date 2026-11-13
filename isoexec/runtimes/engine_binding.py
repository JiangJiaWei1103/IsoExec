"""Bind engine-side component operations shared by the native vLLM and SGLang models.

Cache-bearing cores (attention, GDN state) stay unbound here; each host binds them to its own
native cache in its runtime package.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import distributed as dist
from torch import fx

from isoexec.core.bindings import BoundOp
from isoexec.nn import GDN, MLP, Attention, Embedding, LMHead, MoE, RMSNorm
from isoexec.nn._seams import _identity
from isoexec.nn.component import Component
from isoexec.nn.inspect import executed_modules
from isoexec.ops.collectives.tp_bytes import bind_vocab_parallel_embed
from isoexec.ops.collectives.tp_tree import bind_row_parallel
from isoexec.ops.table import OpResolutionError, OpTable
from isoexec.runtimes.engine_ops import SLICE_IMPL, engine_resolution, lm_head_slice_sampled_rows
from isoexec.runtimes.parallel import validate_component_placement
from isoexec.schema import Axis, Placement


def placement_from_groups(*, tp_group: dist.ProcessGroup, pp_group: dist.ProcessGroup,
                          ep_group: dist.ProcessGroup | None = None) -> Placement:
    """Return the engine Placement that MoE components bind with.

    Without ``ep_group`` (or at EP=1) ETP equals TP and uses the TP group. With EP>1 each rank holds whole
    experts (ETP=1) and the TP axis is the dispatch shard: TP ranks hold the same tokens and each
    dispatches its slice, exactly as the trainer's EP inside TP. Leaves and leaf dtype match
    ``bind_row_parallel``.
    """
    from isoexec.ops.collectives.pik_tp_invariant import _leaf_dtype, _num_leaves

    tp, one = Axis(tp_group.size(), tp_group.rank(), tp_group), Axis(1, 0, None)
    ep, etp = one, tp
    if ep_group is not None and ep_group.size() > 1:
        ep, etp = Axis(ep_group.size(), ep_group.rank(), ep_group), one
    return Placement(tp=tp, ep=ep, dp=one, pp=Axis(pp_group.size(), pp_group.rank(), pp_group), etp=etp, cp=one,
                     side="engine", leaves=_num_leaves(),
                     leaf_dtype="bf16" if _leaf_dtype() == torch.bfloat16 else "fp32")


def bind_body_ops(body: fx.GraphModule, *, tp_group: dist.ProcessGroup, placement: Placement | None = None,
                  byte_p2p: bool = False) -> None:
    """Bind body operations using the supplied native TP group.

    The graph and registered tensors remain unchanged. Row-parallel callables
    retain the native TP group. MoE components bind through
    ``apply_placement`` with ``placement``. Attention/GDN cores and GDN
    convolution remain required and unbound until native cache binding
    determines their ownership. Binding failure may leave the body partially
    bound; the caller must discard it.
    """
    table = OpTable()
    for site, module in executed_modules(body, prefix="body"):
        if isinstance(module, MoE):
            if placement is None:
                raise OpResolutionError(f"{site}: MoE engine binding requires a placement")
            module.apply_placement(placement, site=site, op_table=table)
        elif isinstance(module, (Embedding, RMSNorm, MLP, Attention, GDN)):
            _bind_component(module, site, table, tp_group=tp_group, byte_p2p=byte_p2p)
    if placement is not None:
        # Construction check of the MoE leaf plan.
        validate_component_placement(body, placement)


def _bind_component(module: Component, site: str, table: OpTable, *, tp_group: dist.ProcessGroup,
                    byte_p2p: bool = False) -> None:
    """Bind one component's operations, leaving native cache bindings pending."""
    module.site = module.slots.site = site
    tp = tp_group.size()

    def bind(slot: str, **kwargs) -> BoundOp:
        bound = table.bind(module.slots.op_of(slot), site=f"{site}.{slot}", **kwargs)
        setattr(module.slots, slot, bound)
        return bound

    if isinstance(module, RMSNorm):
        bind("norm", inputs={"eps": module.eps}, convention=module.convention, facts={"width": module.hidden})
    elif isinstance(module, Embedding):
        module.slots.lookup = bind_vocab_parallel_embed(bind("lookup", inputs={"tp": tp}), tp_group=tp_group,
                                                        byte_p2p=byte_p2p)
    elif isinstance(module, MLP):
        bind("mm")
        bind("act", facts={"activation": module.activation})
    elif isinstance(module, Attention):
        bind("mm")
        _bind_qk_rope(module, bind)
        if module.out_gate is None:
            module.slots.declare_unbound("gate", "This attention has no output gate", required=False)
        else:
            bind("gate", inputs={"gate": module.out_gate}, facts={"gate": module.out_gate})
        module.slots.kv_gather = _identity("collectives.all_gather", tp=tp, side="engine", kv_heads=module.kv_heads)
        module.slots.cp_gather = _identity("collectives.cp_gather", cp=1)
        module.slots.declare_unbound("core", "Native engine cache binding supplies this core")
    elif isinstance(module, GDN):
        bind("mm")
        bind("out_norm", inputs={"eps": module.eps}, convention=module.out_norm_convention,
             facts={"width": module.value_head_dim, "activation": module.output_activation})
        module.slots.declare_unbound("core", "Native engine cache binding supplies this core")
        module.slots.declare_unbound("conv", "Native engine core binding determines convolution ownership")

    if isinstance(module, (MLP, Attention, GDN)):
        module.slots.tp_copy = _identity("collectives.tp_copy", tp=tp, side="engine", sp=False)
        module.slots.row_parallel = bind_row_parallel(tp_group=tp_group, site=f"{site}.row_parallel")


def _bind_qk_rope(module: Attention, bind: Callable[..., BoundOp]) -> None:
    """Bind separate or fused q/k normalization and rotation from ownership metadata."""
    norm = None
    if module.qk_norm is None:
        module.slots.declare_unbound("qk_norm", "This attention has no q/k norm", required=False)
    else:
        norm = bind("qk_norm", inputs={"eps": module.eps}, convention=module.qk_norm)

    rotary = module._rotary
    if norm is not None and "rope.apply" in norm.owns:
        fused, spec = norm.fn, module.spec

        def stage(q, k, wq, wk, eps, seq):
            return fused(q, k, wq, wk, eps, seq=seq, rotary=rotary, spec=spec)

        module.slots.declare_unbound("qk_norm", f"The {norm.impl} qk_rope binding owns norms.qk", required=False)
        module.slots.qk_rope = BoundOp(norm.op, norm.impl, norm.version, norm.provider, norm.inputs,
                                      stage, owns=norm.owns)
        return

    rope = bind("qk_rope",
                inputs={"style": rotary.style, "rotary_dim": rotary.rotary_dim, "theta": rotary.theta},
                facts={"style": rotary.style, "rotary_dim": rotary.rotary_dim, "theta": rotary.theta,
                       "mrope_section": module.mrope_section, "mrope_interleaved": module.mrope_interleaved,
                       "qk_norm": module.qk_norm})
    norm_fn, rope_fn = None if norm is None else norm.fn, rope.fn

    def stage(q, k, wq, wk, eps, seq):
        if norm_fn is not None:
            q = norm_fn(q, wq, eps)
            k = norm_fn(k, wk, eps)
        return rope_fn(q, k, None, style=rotary.style, rotary_dim=rotary.rotary_dim, seq=seq, rotary=rotary)

    owns = {"rope.apply": rope.impl}
    if norm is not None:
        owns["norms.qk"] = norm.impl
    module.slots.qk_rope = BoundOp(rope.op, rope.impl, rope.version, rope.provider, rope.inputs, stage, owns=owns)


def bind_head_ops(head: LMHead, *, tp_group: dist.ProcessGroup, provider: str) -> None:
    """Bind head operations for rows already selected by the native runner.

    Registered parameters remain unchanged. Log-softmax is outside this call path.
    """
    table = OpTable()
    tp = tp_group.size()
    head.tp_group = tp_group
    head.site = head.slots.site = "head"
    head.slots.head = table.bind("logprobs.head", site="head.head",
                                 inputs={"tp": tp, "boundary_out_dtype": "fp32"})
    head.slots.lm_head_slice = engine_resolution("logprobs.lm_head_slice", SLICE_IMPL,
                                               lm_head_slice_sampled_rows, provider=provider)
    head.slots.tp_copy = _identity("collectives.tp_copy", tp=tp, side="engine", sp=False)
