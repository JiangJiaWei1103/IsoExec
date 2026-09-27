"""Import-light norm declarations; SM90 recipes have no eager bitwise twin claim and q/k fusion is declared by attention.
RMS v1 uses width-fixed fp32 lane chains/butterfly, rounded div/add/rsqrt and bf16((x*rstd)*g),
with g=w or 1+w; gated RMS multiplies fp32 z/(1+expf(-z)) before narrowing.
Gamma convention is caller-supplied; changing lane plans or rounding requires a version bump."""


from __future__ import annotations

from isoexec.core.registry import ImplSpec, OneOf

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
