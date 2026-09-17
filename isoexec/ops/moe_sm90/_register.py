"""Standalone primitive declarations.

The unified expert-region declarations live in moe/_register.py alongside the
other implementations of that region; integration.py supplies its host callable.

Each implementation is a class of one: no claim of matching the old Triton/cuBLAS
rounding schedule. Version 1's arithmetic is documented in ops.py and csrc/.
"""

from ...core.registry import ImplSpec, OneOf, OpSpec


def register(reg):
    for name, pins in (
        ("fc1", {"dtype": OneOf("bf16", "fp16")}),
        ("fc1_glu", {"dtype": OneOf("bf16", "fp16"), "act": OneOf("silu")}),
        ("fc2", {"leaf_dtype": OneOf("bf16", "fp16"), "leaves": OneOf(1, 2, 4, 8)}),
        ("route", {}),
        ("dispatch", {"dtype": OneOf("bf16", "fp16")}),
        ("combine", {"order": OneOf("ascending_expert_then_slot"), "accum": OneOf("fp32")}),
    ):
        reg.register_op(
            OpSpec(name=f"moe_sm90.{name}").add_impl(
                ImplSpec(
                    impl_id="cuda_wgmma_v1" if name.startswith("fc") else "cuda_v1",
                    version=1,
                    supported_archs=frozenset({"sm90"}),
                    pins=pins,
                )
            )
        )
