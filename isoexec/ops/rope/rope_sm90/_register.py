"""Registry declarations for rotary embedding and fused SM90 q/k norm/rope.

This module owns ``rope.apply``. Its eager reference uses the vendored
``rope_reference.py`` implementation, with pins for fp32 cos/sin computation and
the bf16 three-round multiply/add chain. ``sm90_table_v1`` instead builds a
device-double cos/sin table rounded once to fp32, performs position lookup (1-D or
MRoPE) and fp32 RN rotation, then narrows once. These recipes have no twin claim;
``tests/test_forward_gpu.py`` includes their numerical distinction.

The module runs after ``norms_sm90`` and adds ``sm90_qk_norm_rope_v1`` to
``norms.qk``, subsuming ``rope.apply``. Its recipe uses a per-head fp32 balanced-tree
sum of squares, ``1 / sqrt``, ``(x * inv) * (1 + w)``, fp32 rotation and one RN
narrowing. It has no twin class and pins the zero-centred gamma convention.

Grid, rows per block, units per thread, in-place versus out-of-place execution and
table capacity are execution choices covered by the battery, not numerical pins.
Changing either SM90 rounding schedule requires a version bump; the README maps
hazards to their tests and witnesses.
"""


from __future__ import annotations

from ....core.registry import ImplSpec, OneOf, OpSpec

VERSION = 1
ROPE_IMPL = "sm90_table_v1"
QK_IMPL = "sm90_qk_norm_rope_v1"
_SM90 = frozenset({"sm90"})

HAZARDS = (
    "null_lane",
    "signed_zero",
    "subnormal",
    "overflow",
    "non_contiguous_views",
    "misaligned_storage",
    "position_table_bounds",
    "tp_head_slicing",
    "phase_parity",
)
_PINS = {"cos_sin_compute_dtype": OneOf("fp32"), "mul_add_opmath": OneOf("bf16_three_rounds")}


def register(reg) -> None:
    reg.register_op(
        OpSpec(name="rope.apply")
        .add_impl(ImplSpec(impl_id="eager", version=1, supported_archs=_SM90, pins=dict(_PINS)))
    )
    rope = reg.get_op("rope.apply") if reg.has_op("rope.apply") else reg.register_op(OpSpec(name="rope.apply"))
    rope.add_impl(ImplSpec(impl_id=ROPE_IMPL, version=VERSION, supported_archs=_SM90))
    qk = reg.get_op("norms.qk") if reg.has_op("norms.qk") else reg.register_op(OpSpec(name="norms.qk"))
    qk.add_impl(
        ImplSpec(
            impl_id=QK_IMPL,
            version=VERSION,
            supported_archs=_SM90,
            pins={"convention": "rms_zero_centered"},
            subsumes=("rope.apply",),
        )
    )
