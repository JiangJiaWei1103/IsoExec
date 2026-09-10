"""Declarative registry entries for the logprobs family.

``logprobs.log_softmax`` is the manual fp32 log-softmax and gather. ``rowinv_leaftree`` is the
row-invariant leaf-tree reduction both sides run; ``aten_reference`` is the framework's own
``aten::_log_softmax``, which is NOT row-invariant on its own and therefore declares
``invariance="variant"`` naming the leaf tree as the twin a host binds instead. That is the one
surviving use of the pinned-alternative mechanism.

``logprobs.lm_head_slice`` NAMES which rows reached the output layer -- the sampled rows only
(engine) or every row (trainer). Both impls are the identity on the hidden states, because the
selection belongs to whoever calls ``compute_logits``: vLLM slices with its own ``logits_indices``
and SGLang's ``LogitsProcessor`` prunes, both before the call. The rows both sides return come out of
the same chain, which is what ``gate_vllm_engine.py`` compares, so the two are one twin class.
"""

from __future__ import annotations

from ...core.registry import PER_MODEL, ImplSpec, OneOf, OpSpec

_SM90 = frozenset({"sm90"})


def register(reg) -> None:
    reg.register_op(
        OpSpec(name="logprobs.log_softmax")
        .add_impl(
            ImplSpec(
                impl_id="rowinv_leaftree",
                version=1,
                supported_archs=_SM90,
                # The leaf-tree plan: how many leaves the row is split into, the block width, and
                # the accumulation. All three are the host's, all three change bits.
                pins={"leaves": PER_MODEL, "block": PER_MODEL, "accum": OneOf("kahan_fp32")},
            )
        )
        .add_impl(
            ImplSpec(
                impl_id="aten_reference",
                version=1,
                supported_archs=_SM90,
                invariance="variant",
                pinned_alternative="rowinv_leaftree",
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
