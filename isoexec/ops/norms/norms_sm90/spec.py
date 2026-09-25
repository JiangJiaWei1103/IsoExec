"""Registry declarations for RMS, q/k, gated and standalone SM90 norms.

This module owns the RMS-stage, q/k, MLA and gated-out ops and their eager references.
It adds ``sm90_rms_v1`` to the RMS stages and to ``norms.mla``, and ``sm90_gated_v1``
to gated-out. These SM90 recipes have no twin classes: they claim no bitwise equality
with the eager references. The q/k eager declaration is extended separately by
``rope_sm90``'s fused norm/rope implementation, which attention declares.

``norms.mla`` is ``norms.rms`` at latent width: its facts are eps and the gamma
convention, which are a norm's, so both its impls are declared here. Attention binds
it and owns none of it -- declaring it there was the mirror image of declaring the
conv in a family of its own.

RMS recipe v1 folds each row's fp32 sum of squares through lane chains and a
butterfly (lane count and chain length fixed by width), then correctly rounded
div/add/rsqrt and ``rnd_bf16((x * rstd) * g)``, with fp32 ``g = w`` or ``1 + w``.
Gated RMS multiplies by fp32 ``silu(z) = z / (1 + expf(-z))`` before one RN narrowing.
The standalone residual-add-plus-RMS kernel (``h = rnd_bf16(x + r)`` followed by the
same row recipe) is declared nowhere: no host binds it, so it reaches no digest, and
an impl id with no execution behind it is a claim about nothing.

Gamma convention is the one input: the caller says which of the two the row runs,
and each declaration states the domain it admits -- one value for a reference that
serves one convention, both for the SM90 recipe that serves either. Execution-plan
choices are not inputs; the tests cover their invariance. Changing
``csrc/plan.h::fwd_lanes`` or the rounding schedule in ``csrc/fwd.cuh`` requires a
recipe version bump.

Declarations are flat: each impl names its op and ``Registry.add`` groups them. ``norms.qk``,
which ``rope_sm90``'s fused kernel also serves, is therefore extended by naming it, with no
get-or-create step and no dependence on who declared first. Nothing here imports a kernel.
"""


from __future__ import annotations

from ....core.registry import ImplSpec, OneOf

#: The recipe's identity. ``ops.py`` imports it rather than restating it: the version is the only
#: declared signal that a kernel's rounding schedule changed, and a second copy of that signal is
#: the one drift a reader cannot see.
RECIPE_VERSION = 1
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

RMS_STAGES = ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final")
_ZC = {"convention": OneOf("rms_zero_centered")}
_GATED = {"convention": OneOf("gated_rms_zero_centered")}

IMPLS: tuple[ImplSpec, ...] = (
    # One declaration for all three RMS stages: they are the same function at three points in the
    # layer, and a stage whose declaration drifted from its siblings would be a second rounding
    # schedule hiding behind one recipe version.
    *(
        impl
        for stage in RMS_STAGES
        for impl in (
            ImplSpec(op=stage, impl_id="eager_zero_centered", version=1, supported_archs=_SM90, inputs=dict(_ZC)),
            # The plain-gamma form. A DIFFERENT function from the zero-centred one, so a class of
            # one: nothing is proved bitwise-equal to it and nothing may be substituted for it.
            ImplSpec(op=stage, impl_id="eager_torch_rms", version=1, supported_archs=_SM90),
            # The SM90 recipe serves either gamma convention; the caller supplies which one runs.
            ImplSpec(
                op=stage,
                impl_id=RMS_IMPL,
                version=RECIPE_VERSION,
                supported_archs=_SM90,
                inputs={"convention": OneOf("rms", "rms_zero_centered")},
            ),
        )
    ),
    # The q/k eager reference. `rope_sm90` contributes the fused norm+rope impl to this same op.
    ImplSpec(op="norms.qk", impl_id="eager_zero_centered", version=1, supported_archs=_SM90, inputs=dict(_ZC)),
    ImplSpec(op="norms.gated_out", impl_id="eager", version=1, supported_archs=_SM90, inputs=dict(_GATED)),
    ImplSpec(
        op="norms.gated_out",
        impl_id=GATED_IMPL,
        version=RECIPE_VERSION,
        supported_archs=_SM90,
        inputs=dict(_GATED),
    ),
    # The MLA latent norm: the eager reference the trainer binds, then the SM90 recipe, which runs
    # it at the plain-gamma convention only.
    ImplSpec(
        op="norms.mla",
        impl_id="eager_torch_rms",
        version=1,
        supported_archs=_SM90,
        inputs={"convention": OneOf("rms")},
    ),
    ImplSpec(
        op="norms.mla",
        impl_id=RMS_IMPL,
        version=RECIPE_VERSION,
        supported_archs=_SM90,
        inputs={"convention": OneOf("rms")},
    ),
)
