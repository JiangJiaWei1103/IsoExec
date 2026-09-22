"""Registry declarations for RMS, q/k, gated and standalone SM90 norms.

This module owns the RMS-stage, q/k and gated-out ops and their eager references.
It adds ``sm90_rms_v1`` to the RMS stages and ``norms.mla`` (declared by attention),
and ``sm90_gated_v1`` to gated-out. These SM90 recipes have no twin classes: they
claim no bitwise equality with the eager references. The q/k eager declaration is
extended separately by ``rope_sm90``'s fused norm/rope implementation.

RMS recipe v1 folds each row's fp32 sum of squares through lane chains and a
butterfly (lane count and chain length fixed by width), then correctly rounded
div/add/rsqrt and ``rnd_bf16((x * rstd) * g)``, with fp32 ``g = w`` or ``1 + w``.
Gated RMS multiplies by fp32 ``silu(z) = z / (1 + expf(-z))`` before one RN narrowing.
``norms_sm90.add_rms`` declares standalone residual add plus RMS:
``h = rnd_bf16(x + r)`` followed by the same row recipe.

Gamma convention is the host pin. Execution-plan choices are not pins; the tests
cover their invariance. Changing ``csrc/plan.h::fwd_lanes`` or the rounding schedule
in ``csrc/fwd.cuh`` requires a recipe version bump.
"""


from __future__ import annotations

from ....core.registry import ImplSpec, OneOf, OpSpec

VERSION = 1
RMS_IMPL = "sm90_rms_v1"
GATED_IMPL = "sm90_gated_v1"
_SM90 = frozenset({"sm90"})

# Hazards the battery EXERCISES (tests/README.md maps each to its test and witness).
HAZARDS = (
    "null_lane",
    "signed_zero",
    "subnormal",
    "non_contiguous_views",
    "misaligned_storage",
    "tp_head_slicing",
    "phase_parity",
    "graph_replay",
)


def _op(reg, name):
    return reg.get_op(name) if reg.has_op(name) else reg.register_op(OpSpec(name=name))
RMS_STAGES = ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final")
_ZC = {"convention": "rms_zero_centered"}
_GATED = {"convention": "gated_rms_zero_centered"}


def register(reg) -> None:
    for stage in RMS_STAGES:
        reg.register_op(
            OpSpec(name=stage)
            .add_impl(
                ImplSpec(impl_id="eager_zero_centered", version=1, supported_archs=_SM90, pins=dict(_ZC))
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
        OpSpec(name="norms.gated_out").add_impl(
            ImplSpec(impl_id="eager", version=1, supported_archs=_SM90, pins=dict(_GATED))
        )
    )
    for stage in ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final"):
        _op(reg, stage).add_impl(
            ImplSpec(
                impl_id=RMS_IMPL,
                version=VERSION,
                supported_archs=_SM90,
                pins={"convention": OneOf("rms", "rms_zero_centered")},
            )
        )
    _op(reg, "norms.mla").add_impl(
        ImplSpec(impl_id=RMS_IMPL, version=VERSION, supported_archs=_SM90, pins={"convention": "rms"})
    )
    _op(reg, "norms.gated_out").add_impl(
        ImplSpec(
            impl_id=GATED_IMPL,
            version=VERSION,
            supported_archs=_SM90,
            pins={"convention": "gated_rms_zero_centered"},
        )
    )
    reg.register_op(
        OpSpec(name="norms_sm90.add_rms").add_impl(
            ImplSpec(
                impl_id="cuda_v1",
                version=VERSION,
                supported_archs=_SM90,
                pins={"convention": OneOf("rms", "rms_zero_centered")},
            )
        )
    )
