"""Registry declarations for norms_sm90 (declarations only; no behaviour).

Adds impls to EXISTING ops, so it registers after the ``attention`` (``norms.mla``) and ``norms``
families (``core/registry_build._FAMILIES``):

* ``norms.rms.{pre_attn,pre_mlp,final}:sm90_rms_v1`` and ``norms.mla:sm90_rms_v1`` -- recipe v1
  (README.md): per-row fp32 sum of squares folded as L lane chains + butterfly (L, K fixed by N),
  correctly rounded ``div``/``add``/``rsqrt``, ``y = rnd_bf16((x * rstd) * g)`` with ``g = w`` or
  ``1 + w`` formed in fp32. A class of one: no twin claim against the eager / fused (quack / Triton)
  impls, whose bits it does not reproduce.
* ``norms.gated_out:sm90_gated_v1`` -- the same row recipe times ``silu(z) = z / (1 + expf(-z))`` in
  fp32, one RN narrowing. A class of one.
* ``norms_sm90.add_rms`` -- standalone fused residual add + norm (``h = rnd_bf16(x + r)``, then
  ``sm90_rms_v1`` on ``h``); no table seam uses it yet.

Pins: only the norm ``convention``. Execution-plan choices (rows per CTA, threads per CTA, grid, graph
shape; everything in the backward) are proved free by the battery and are not pins. Changing the row
recipe (``csrc/plan.h::fwd_lanes`` or ``csrc/fwd.cuh``) requires a version bump.
"""

from __future__ import annotations

from ...core.registry import ImplSpec, OneOf, OpSpec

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


def register(reg) -> None:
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
