"""Registry declarations for the logprob head, row selection and SM90 log-softmax.

``logprobs.log_softmax`` registers the variant ``aten_reference`` and its pinned
alternative ``sm90_online_leaf8_v1``. The same SM90 implementation is declared for
``logprobs_sm90.log_softmax``. It has no twin class: trainer and engine must both
bind this recipe, which does not claim bitwise equality with ATen. Its full-row,
sampled and TP-shard paths use the same leaf states and merge, covered by
``tests/test_logprobs_sm90_gpu.py``.

The recipe pins ``leaves``, ``strip``, ``lanes`` and accumulation because they affect
rounding. Rows per CTA, grid and graph shape are execution choices; changing the
row recipe requires a version bump.

``logprobs.head:eager`` pins the bf16 GEMM and fp32 output boundary.
``logprobs.lm_head_slice`` groups ``identity`` and ``sampled_rows`` in
``logprobs.row_select``: the runtime selects rows before calling the output head,
and the gate compares the shared rows produced by the same subsequent chain.
"""


from ....core.registry import ImplSpec, OneOf, OpSpec

VERSION = 1
IMPL = "sm90_online_leaf8_v1"
_SM90 = frozenset({"sm90"})
_PINS = {"leaves": OneOf(8), "strip": OneOf(8), "lanes": OneOf(256), "accum": OneOf("fp32")}


def _impl() -> ImplSpec:
    return ImplSpec(impl_id=IMPL, version=VERSION, supported_archs=_SM90, pins=dict(_PINS))


def _op(reg, name):
    return reg.get_op(name) if reg.has_op(name) else reg.register_op(OpSpec(name=name))


def register(reg) -> None:
    reg.register_op(
        OpSpec(name="logprobs.log_softmax")
        .add_impl(
            ImplSpec(
                impl_id="aten_reference",
                version=1,
                supported_archs=_SM90,
                invariance="variant",
                pinned_alternative=IMPL,
            )
        )
    )
    reg.register_op(
        OpSpec(name="logprobs.head").add_impl(
            ImplSpec(
                impl_id="eager",
                version=1,
                supported_archs=_SM90,
                pins={
                    "boundary_out_dtype": OneOf("fp32"),
                    "gemm_dtype": OneOf("bf16"),
                    "gemm_region": OneOf("mm"),
                },
            )
        )
    )
    reg.register_op(
        OpSpec(name="logprobs.lm_head_slice")
        .add_impl(ImplSpec(impl_id="identity", version=1, supported_archs=_SM90, twin_class="logprobs.row_select"))
        .add_impl(
            ImplSpec(
                impl_id="sampled_rows",
                version=1,
                supported_archs=_SM90,
                twin_class="logprobs.row_select",
            )
        )
    )
    reg.register_op(OpSpec(name="logprobs_sm90.log_softmax").add_impl(_impl()))
    # Add the selected recipe to the table seam both hosts bind.
    _op(reg, "logprobs.log_softmax").add_impl(_impl())
