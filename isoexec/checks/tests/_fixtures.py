"""A synthetic registry and op table for the check tests.

Deliberately synthetic: a test that hashed the real tables would be testing the registry's authoring
rather than the digest's rules. The op ids are real, because ``OpTable`` once refused a key outside
``REGION_IDS``.

The shape mirrors the shipped one: the fused core is declared on EVERY op it computes, under its own
impl id, and a binding says per site which of them it folds in.
"""

from __future__ import annotations

from isoexec.tests.incumbent.bindings import OpBinding, OpTable
from isoexec.core.registry import (
    ImplSpec,
    OneOf,
    Registry,
)
from isoexec.models.precision import (
    ActQuant,
    ForwardPrecision,
    WeightStore,
)

SM90 = frozenset({"sm90"})


def impl(impl_id: str, inputs: dict | None = None, *, op: str, twin_class: str = "") -> ImplSpec:
    return ImplSpec(
        impl_id=impl_id,
        version=1,
        supported_archs=SM90,
        inputs=dict(inputs or {}),
        op=op,
        twin_class=twin_class,
    )


def registry(*, conv_twin: str = "gdn.cpr") -> Registry:
    """Four ops. ``mm`` is a class of one; ``native_fused_sigmoid`` is declared on both the ops its
    one kernel computes; the two conv forms share the ``gdn.cpr`` twin class."""
    return Registry.from_impls(
        [
            impl("triton_batch_invariant", {"provider": OneOf("bi", "x")}, op="mm"),
            impl("native_fused_sigmoid", {"kernel": OneOf("cpr")}, op="gdn.core"),
            impl("native_fused_sigmoid", op="gdn.l2norm"),
            impl("causal_conv1d_fn", op="conv.short", twin_class=conv_twin),
            impl("causal_conv1d_update", op="conv.short", twin_class=conv_twin),
        ]
    )


def _fn(x, *args, **kwargs):
    return x


def trainer_table() -> OpTable:
    """``conv.short`` bound standalone; ``gdn.core`` owns only the l2norm."""
    return OpTable(
        {
            "mm": OpBinding(_fn, "triton_batch_invariant", pins={"provider": "bi"}),
            "gdn.core": OpBinding(
                _fn, "native_fused_sigmoid", owns={"gdn.l2norm": "native_fused_sigmoid"}, pins={"kernel": "cpr"}
            ),
            "conv.short": OpBinding(_fn, "causal_conv1d_fn"),
        }
    )


def engine_table() -> OpTable:
    """``gdn.core`` owns the conv too, naming the DECODE form its state machine computes rather than
    the varlen form the trainer binds standalone -- which is the asymmetry ``gdn.cpr`` exists to see
    through. Every binding also carries host-added report material."""
    return OpTable(
        {
            "mm": OpBinding(_fn, "triton_batch_invariant", pins={"provider": "bi", "tp": 4}),
            "gdn.core": OpBinding(
                _fn,
                "native_fused_sigmoid",
                owns={"conv.short": "causal_conv1d_update", "gdn.l2norm": "native_fused_sigmoid"},
                pins={"kernel": "cpr", "state": "cpr_pool", "chunk_size": 64},
            ),
        }
    )


def precision() -> dict:
    return {
        "mm": ForwardPrecision(WeightStore("bf16"), ActQuant.NONE, "triton_batch_invariant", "bf16"),
        "gdn.core": ForwardPrecision(WeightStore("bf16"), ActQuant.NONE, "triton_batch_invariant", "bf16"),
    }
