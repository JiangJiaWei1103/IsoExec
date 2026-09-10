"""A synthetic registry and op table for the check tests.

Deliberately synthetic: the shipped registry still declares its rounding schedule as its pin set
(the M6.4 shrink turns that into the host-set keys), so a test that hashed the real tables would be
testing the registry's authoring rather than the digest's rules. The op ids are real, because
``OpTable`` refuses a key outside ``REGION_IDS``.
"""

from __future__ import annotations

from isoexec.common.bindings import OpBinding, OpTable
from isoexec.core.registry import (
    ImplSpec,
    OneOf,
    OpSpec,
    Registry,
)
from isoexec.models.precision import (
    ActQuant,
    ForwardPrecision,
    WeightStore,
)

SM90 = frozenset({"sm90"})


def impl(impl_id: str, pins: dict | None = None, *, twin_class: str = "", subsumes=()) -> ImplSpec:
    return ImplSpec(
        impl_id=impl_id,
        version=1,
        supported_archs=SM90,
        pins=dict(pins or {}),
        subsumes=tuple(subsumes),
        twin_class=twin_class,
    )


def registry(*, gdn_twin: str = "gdn.cpr") -> Registry:
    """Four ops: ``mm`` (a class of one), and the three-member ``gdn.cpr`` twin class."""
    reg = Registry()
    reg.register_op(OpSpec("mm").add_impl(impl("triton_batch_invariant", {"provider": OneOf("bi", "x")})))
    reg.register_op(
        OpSpec("gdn.core").add_impl(
            impl("native_fused_sigmoid", {"kernel": OneOf("cpr")}, twin_class=gdn_twin, subsumes=("gdn.l2norm",))
        )
    )
    reg.register_op(OpSpec("conv.short").add_impl(impl("causal_conv1d_fn", twin_class=gdn_twin)))
    reg.register_op(OpSpec("gdn.l2norm").add_impl(impl("l2norm_fwd", twin_class=gdn_twin)))
    return reg


def _fn(x, *args, **kwargs):
    return x


def trainer_table() -> OpTable:
    """``conv.short`` bound standalone; ``gdn.core`` subsumes only the l2norm."""
    return OpTable(
        {
            "mm": OpBinding(_fn, "triton_batch_invariant", pins={"provider": "bi"}),
            "gdn.core": OpBinding(_fn, "native_fused_sigmoid", subsumes=("gdn.l2norm",), pins={"kernel": "cpr"}),
            "conv.short": OpBinding(_fn, "causal_conv1d_fn"),
        }
    )


def engine_table() -> OpTable:
    """``gdn.core`` subsumes the conv too, and every binding carries host-added report material."""
    return OpTable(
        {
            "mm": OpBinding(_fn, "triton_batch_invariant", pins={"provider": "bi", "tp": 4}),
            "gdn.core": OpBinding(
                _fn,
                "native_fused_sigmoid",
                subsumes=("conv.short", "gdn.l2norm"),
                pins={"kernel": "cpr", "state": "cpr_pool", "chunk_size": 64},
            ),
        }
    )


def precision() -> dict:
    return {
        "mm": ForwardPrecision(WeightStore("bf16"), ActQuant.NONE, "triton_batch_invariant", "bf16"),
        "gdn.core": ForwardPrecision(WeightStore("bf16"), ActQuant.NONE, "triton_batch_invariant", "bf16"),
    }
