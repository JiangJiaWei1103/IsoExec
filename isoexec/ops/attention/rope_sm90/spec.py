"""Registry declarations for rotary embedding and fused SM90 q/k norm/rope.

This module owns ``rope.apply``. Its eager reference uses the vendored
``rope_reference.py`` implementation; its fp32 cos/sin computation and bf16
three-round multiply/add chain are that implementation's, not a caller's, so it takes
no inputs. ``sm90_table_v1`` instead builds a device-double cos/sin table rounded once
to fp32, performs position lookup (1-D or MRoPE) and fp32 RN rotation, then narrows
once. These recipes have no twin claim; ``tests/test_forward_gpu.py`` includes their
numerical distinction.

The module contributes ``sm90_qk_norm_rope_v1`` to BOTH ``norms.qk`` (an op
``norms_sm90`` also declares) and ``rope.apply``, because the one kernel computes both
ops' bits. Which of them a given binding computes in-kernel is that binding's ``owns``.
Its recipe uses a per-head fp32 balanced-tree sum of squares, ``1 / sqrt``,
``(x * inv) * (1 + w)``, fp32 rotation and one RN narrowing. It has no twin class and
takes the zero-centred gamma convention as its one input.

Grid, rows per block, units per thread, in-place versus out-of-place execution and
table capacity are execution choices covered by the battery, not inputs.
Changing either SM90 rounding schedule requires a version bump; the README maps
hazards to their tests and witnesses.

Declarations are flat: each impl names its op and ``Registry.add`` groups them, so joining
``norms.qk`` is an ordinary declaration rather than a get-or-create against a registry
``norms_sm90`` must have reached first. ``registry_build._FAMILIES`` orders norms ahead of rope,
which fixes only the order the two impls appear in on that op. Nothing here imports a kernel.
"""


from __future__ import annotations

from ....core.registry import ImplSpec, OneOf

#: The recipe's identity. ``ops.py`` imports it rather than restating it: the version is the only
#: declared signal that a kernel's rounding schedule changed, and a second copy of that signal is
#: the one drift a reader cannot see.
RECIPE_VERSION = 1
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

IMPLS: tuple[ImplSpec, ...] = (
    ImplSpec(op="rope.apply", impl_id="eager", version=1, supported_archs=_SM90),
    # The table recipe takes nothing: its cos/sin source and rotation order are the recipe itself,
    # identified by the version, not a schedule the host may choose between.
    ImplSpec(op="rope.apply", impl_id=ROPE_IMPL, version=RECIPE_VERSION, supported_archs=_SM90),
    # The fused kernel spans the q/k norm AND the rotation, so it is declared on both ops under its
    # own impl id. A binding that runs it names the other op in `owns`.
    ImplSpec(
        op="norms.qk",
        impl_id=QK_IMPL,
        version=RECIPE_VERSION,
        supported_archs=_SM90,
        inputs={"convention": OneOf("rms_zero_centered")},
    ),
    ImplSpec(
        op="rope.apply",
        impl_id=QK_IMPL,
        version=RECIPE_VERSION,
        supported_archs=_SM90,
    ),
)
