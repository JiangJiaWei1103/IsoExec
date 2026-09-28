"""Historical declarations used only by the independent table parity oracle."""

from dataclasses import replace

from isoexec.core.registry import ANY, ImplSpec, OneOf, Registry
from isoexec.core.registry_build import build_registry

_SM90 = frozenset({"sm90"})
_EXPERT_CLASS = "moe.expert_mlp.sm90_wgmma_v1"

IMPLS = (
    ImplSpec(
        op="collectives.tree_all_reduce", impl_id="pik_tree", version=1,
        supported_archs=_SM90, inputs={"leaves": ANY, "leaf_dtype": OneOf("bf16", "fp32")},
    ),
    ImplSpec(
        op="moe.expert_mlp", impl_id="cuda_wgmma_v1_ep_owner_a2a", version=1,
        supported_archs=_SM90,
        inputs={"leaves": ANY, "leaf_dtype": OneOf("bf16", "fp32"), "act": ANY},
        twin_class=_EXPERT_CLASS,
    ),
    *(
        ImplSpec(op="conv.short", impl_id=impl, version=1, supported_archs=_SM90, twin_class="gdn.cpr")
        for impl in ("causal_conv1d_fn", "causal_conv1d_update")
    ),
    *(
        ImplSpec(op=op, impl_id="native_fused_sigmoid", version=1, supported_archs=_SM90)
        for op in ("gdn.core", "gdn.gating", "gdn.l2norm")
    ),
    *(
        ImplSpec(
            op=op, impl_id="eager_zero_centered", version=1, supported_archs=_SM90,
            inputs={"convention": OneOf("rms_zero_centered")},
        )
        for op in ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final", "norms.qk")
    ),
    *(
        ImplSpec(op=op, impl_id="eager_torch_rms", version=1, supported_archs=_SM90)
        for op in ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final")
    ),
    ImplSpec(
        op="norms.mla", impl_id="eager_torch_rms", version=1, supported_archs=_SM90,
        inputs={"convention": OneOf("rms")},
    ),
    ImplSpec(
        op="norms.gated_out", impl_id="eager", version=1, supported_archs=_SM90,
        inputs={"convention": OneOf("gated_rms_zero_centered")},
    ),
    ImplSpec(op="rope.apply", impl_id="eager", version=1, supported_archs=_SM90),
    ImplSpec(op="logprobs.log_softmax", impl_id="aten_reference", version=1, supported_archs=_SM90),
)


def oracle_registry() -> Registry:
    """Extend production declarations with the historical table's proof counterparts.

    Both sides of an oracle comparison must use this registry: the historical EP wrapper and
    the current expert kernel share the archived WGMMA proof class only in these tests.
    """
    current = build_registry()
    declarations = (
        replace(impl, twin_class=_EXPERT_CLASS)
        if (op.name, impl.impl_id) == ("moe.expert_mlp", "cuda_wgmma_v1") else impl
        for op in current.ops.values() for impl in op.impls.values()
    )
    registry = Registry.from_impls(declarations).add(*IMPLS)
    assert not registry.lint()
    return registry
