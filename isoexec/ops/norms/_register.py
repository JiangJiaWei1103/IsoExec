"""Registry entries for the norm family; no behavior lives here.

The stage-level ``norms.rms.{pre_attn,pre_mlp,final}`` ops (the RMSNorm the no-TE local spec
installs in both runtimes), ``norms.qk`` and ``norms.gated_out`` (the GDN gated output norm) -- each
with an eager reference twin and a bitwise-equal fused engine kernel. The fused impls are
engine-only and installed per instance on the engine's model, never on the class the trainer builds.

One pin per impl: which gamma CONVENTION the host bound (zero-centred or plain). That is the whole
of what a host decides here. The reduction tile, ``enable_fp_fusion=False``, the rsqrt-approx.f32
rstd and the down-cast chain are properties of the kernels -- documented in
``ops/norms/fused_add_rmsnorm.py`` / ``fused_outnorm.py`` / ``zero_centered_norm.py`` and proved by
their batteries, which is what makes eager and fused one twin class.
"""

from __future__ import annotations

from ...core.registry import ImplSpec, OpSpec

_SM90 = frozenset({"sm90"})
RMS_STAGES = ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final")
_ZC = {"convention": "rms_zero_centered"}
_GATED = {"convention": "gated_rms_zero_centered"}


def register(reg) -> None:
    for stage in RMS_STAGES:
        reg.register_op(
            OpSpec(name=stage)
            .add_impl(
                ImplSpec(
                    impl_id="eager_zero_centered",
                    version=1,
                    supported_archs=_SM90,
                    pins=dict(_ZC),
                    twin_class="norms.rms_zero_centered",
                )
            )
            .add_impl(
                ImplSpec(
                    impl_id="fused",
                    version=1,
                    supported_archs=_SM90,
                    pins=dict(_ZC),
                    twin_class="norms.rms_zero_centered",
                )
            )
            # The plain-gamma form. A DIFFERENT function from the zero-centred one, so a class of
            # one: nothing is proved bitwise-equal to it and nothing may be substituted for it.
            .add_impl(ImplSpec(impl_id="eager_torch_rms", version=1, supported_archs=_SM90))
        )
    reg.register_op(
        OpSpec(name="norms.qk").add_impl(
            ImplSpec(impl_id="eager_zero_centered", version=1, supported_archs=_SM90, pins=dict(_ZC))
        )
    )
    reg.register_op(
        OpSpec(name="norms.gated_out")
        .add_impl(
            ImplSpec(
                impl_id="eager",
                version=1,
                supported_archs=_SM90,
                pins=dict(_GATED),
                twin_class="norms.gated_rms_zero_centered",
            )
        )
        .add_impl(
            ImplSpec(
                impl_id="fused",
                version=1,
                supported_archs=_SM90,
                pins=dict(_GATED),
                twin_class="norms.gated_rms_zero_centered",
            )
        )
    )
