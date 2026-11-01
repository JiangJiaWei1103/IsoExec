"""Bind trainer operations without placing or materializing registered tensors.

``Component.apply_placement`` combines operation binding, local activation
geometry, and collective construction. Independent binding lets native
constructors select operations without applying those placement changes.
Existing callers retain their current API during migration; the duplicated
binding rules must be removed after their replacements are complete.
"""

# TODO(jiangjiawei1103): Complete migration to independent binding:
# - Move common binding rules into helpers shared by Megatron and vLLM, keeping
#   native core, cache, and process-group bindings in their respective adapters.
# - Replace TP1 constants and corresponding refusal cases when parallel support lands.
# - Retire duplicate binding in Component._place and obsolete placement helpers
#   after migrating their callers; preserve local geometry logic still needed.

from __future__ import annotations

from collections.abc import Callable

from torch import distributed as dist
from torch import fx

from isoexec.core.bindings import BoundOp
from isoexec.nn import GDN, MLP, Attention, Embedding, LMHead, RMSNorm
from isoexec.nn._seams import _identity
from isoexec.nn.component import Component
from isoexec.nn.gdn import CORE_FUSED_OPS
from isoexec.nn.inspect import executed_modules
from isoexec.ops.collectives.tp_tree import bind_row_parallel
from isoexec.ops.table import OpResolutionError, OpTable


def bind_trainer_ops(
    graph_module: fx.GraphModule, *, tp_group: dist.ProcessGroup, op_table: OpTable | None = None,
) -> None:
    """Bind all required TP1 trainer slots, leaving placement and tensor storage unchanged.

    The caller supplies an independently owned graph module and a single-rank TP
    group. Row-parallel callables retain this group; their factory owns reduction
    settings. Binding failure may leave the target partially modified; the caller
    must discard it rather than publish it for execution.
    """
    if tp_group.size() != 1:
        raise OpResolutionError("Trainer operation binding currently requires TP1")
    table = OpTable() if op_table is None else op_table
    for site, module in executed_modules(graph_module):
        if isinstance(module, Component):
            _bind_component(module, site, table, tp_group=tp_group)


def _bind_component(module: Component, site: str, table: OpTable, *, tp_group: dist.ProcessGroup) -> None:
    """Bind one component's trainer operations from its declared configuration."""
    module.site = module.slots.site = site

    def bind(slot: str, **kwargs) -> BoundOp:
        bound = table.bind(module.slots.op_of(slot), site=f"{site}.{slot}", **kwargs)
        setattr(module.slots, slot, bound)
        return bound

    if isinstance(module, RMSNorm):
        bind("norm", inputs={"eps": module.eps}, convention=module.convention, facts={"width": module.hidden})
    elif isinstance(module, Embedding):
        bind("lookup", inputs={"tp": 1})
    elif isinstance(module, MLP):
        bind("mm")
        bind("act", facts={"activation": module.activation})
    elif isinstance(module, LMHead):
        bind("head", inputs={"tp": 1, "boundary_out_dtype": "fp32"})
        bind("lm_head_slice")
        bind("log_softmax")
    elif isinstance(module, Attention):
        bind("mm")
        _bind_qk_rope(module, bind)
        bind("core", inputs={"scale": module.scale, "head_dim": module.head_dim})
        if module.out_gate is None:
            module.slots.declare_unbound("gate", "This attention has no output gate", required=False)
        else:
            bind("gate", inputs={"gate": module.out_gate}, facts={"gate": module.out_gate})
    elif isinstance(module, GDN):
        bind("mm")
        bind("out_norm", inputs={"eps": module.eps}, convention=module.out_norm_convention,
             facts={"width": module.value_head_dim, "activation": module.output_activation})
        core = bind("core")
        missing = [op for op in CORE_FUSED_OPS if op not in core.owns]
        if missing:
            raise OpResolutionError(f"{site}.core: {core.impl!r} does not own required operations {missing}")
        if "conv.short" in core.owns:
            module.slots.declare_unbound("conv", f"The {core.impl} core owns conv.short", required=False)
        else:
            bind("conv")
    else:
        raise OpResolutionError(f"{site}: trainer binding does not support {type(module).__name__}")

    if "tp_copy" in module.slots:
        module.slots.tp_copy = _identity("collectives.tp_copy", tp=1, side="trainer", sp=False)
    if "row_parallel" in module.slots:
        module.slots.row_parallel = bind_row_parallel(tp_group=tp_group, site=f"{site}.row_parallel")
    if isinstance(module, Attention):
        module.slots.kv_gather = _identity("collectives.all_gather", tp=1, side="trainer", kv_heads=module.kv_heads)
        module.slots.cp_gather = _identity("collectives.cp_gather", cp=1)

    missing = [slot for slot, value in module.slots.unfilled().items() if value.required]
    if missing:
        raise OpResolutionError(f"{site}: required trainer operation slots remain unbound: {missing}")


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
