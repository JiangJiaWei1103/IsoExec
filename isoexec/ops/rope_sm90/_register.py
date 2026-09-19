"""Registry declarations for rope_sm90 (declarations only; no behaviour).

Adds impls to EXISTING ops, so it registers after the ``rope`` and ``norms`` families
(``core/registry_build._FAMILIES``):

* ``rope.apply:sm90_table_v1`` -- rope_sm90 recipe v1 (README.md): device-double cos/sin table rounded
  once to fp32, in-kernel position lookup (1-D or MRoPE), fp32 RN rotation, one RN narrowing. A class
  of one: no twin claim against ``eager`` / ``fused`` (bf16 three-round chain), whose bits it does not
  reproduce (``tests/test_forward_gpu.py::test_recipe_is_not_the_old_recipe``).
* ``norms.qk:sm90_qk_norm_rope_v1`` -- fused per-head zero-centred RMSNorm + partial rope, SUBSUMES
  ``rope.apply``. fp32 balanced-tree sum of squares over the head, ``1 / sqrt``, ``(x*inv)*(1+w)``,
  fp32 rotation, one RN narrowing. A class of one.

Pins: only the norm ``convention`` (the host's gamma convention changes bits). Execution-plan choices
(grid, rows per block, units per thread, in-place vs out-of-place, table capacity) are proved free by
the battery and are not pins. Changing either rounding schedule requires a version bump.

Hazards the battery EXERCISES (``tests/README.md`` maps each to its test and witness).
"""

from __future__ import annotations

from ...core.registry import ImplSpec, OpSpec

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


def register(reg) -> None:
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
