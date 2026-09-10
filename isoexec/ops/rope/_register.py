"""Registry entries for the RoPE family; no behavior lives here.

``rope.apply`` is the rotate-half rotary position embedding on query/key, with two impls: ``eager``
(megatron's stock ``_apply_rotary_pos_emb_bshd``, the reference twin both runtimes take on the
local-spec path) and ``fused`` (the hoisted-cos/sin kernel, engine-only). They are one twin class,
proved bitwise by ``ops/rope/tests/rope_fused_gpu.py``.

Two pins carry the bitwise contract, and both are the HOST's choice: cos/sin are evaluated in fp32
and only then rounded to the input dtype, and the multiply-add is a bf16 three-round chain rather
than one fp32 round -- staying in fp32 across the add is more accurate and a different function.
"""

from __future__ import annotations

from ...core.registry import ImplSpec, OneOf, OpSpec

_SM90 = frozenset({"sm90"})
_TWIN = "rope.neox_partial_fp32"
_PINS = {"cos_sin_compute_dtype": OneOf("fp32"), "mul_add_opmath": OneOf("bf16_three_rounds")}


def register(reg) -> None:
    reg.register_op(
        OpSpec(name="rope.apply")
        .add_impl(ImplSpec(impl_id="eager", version=1, supported_archs=_SM90, pins=dict(_PINS), twin_class=_TWIN))
        .add_impl(
            ImplSpec(
                impl_id="fused",
                version=1,
                supported_archs=_SM90,
                pins=dict(_PINS),
                twin_class=_TWIN,
            )
        )
    )
