"""Registry entries for the MoE op family. Declarative metadata only; no kernels are imported.

MoE is the main case of legitimate host asymmetry. Expert weights are fused ENGINE-ONLY -- the
rollout runs the padding-free fused MoE GEMM while the trainer runs the padded batched ``bmm``,
because fusing both sides loses on the backward -- and under EP the trainer binds owner-exchange
forms of both the expert GEMM and the combine. Four impls of ``moe.expert_mlp`` and two of
``moe.combine`` therefore live in two twin classes, ``moe.expert_mlp.leaftree`` and
``moe.combine.korder_fp32``: they evaluate the same fc2 leaf tree in the same order and the same
k-order fp32 sum over global expert ids, which ``moe_fused_vs_bmm_gpu.py`` and ``gate_ep.py`` prove.
Without those classes a trainer at EP=8 and an engine at EP=1 could not digest the same table, which
is exactly the asymmetry check 2 has to see through.

The routing side is one more class, ``moe.route.sorted_topk``: the fused O2 router, the dense sorted
top-k and the chunked sort-gather all produce the same selection under the (score desc, index asc)
tie rule. ``sigmoid_noaux_bias_select`` is a DIFFERENT selection function and stays a class of one.

Pins are the host's leaf-tree plan and the activation the expert MLP calls, nothing else: the block
tuples, the permutation strategy and the index-build details are properties of the kernels,
documented in their own modules and proved by their batteries.
"""

from __future__ import annotations

from ...core.registry import PER_MODEL, ImplSpec, OneOf, OpSpec

_SM90 = frozenset({"sm90"})
LEAFTREE = "moe.expert_mlp.leaftree"
KORDER = "moe.combine.korder_fp32"
SORTED_TOPK = "moe.route.sorted_topk"

#: The fc2 leaf-tree plan plus the activation the expert MLP calls (`mlp.act` owns its arithmetic).
_EXPERT_PINS = {"leaves": PER_MODEL, "leaf_dtype": OneOf("bf16", "fp32"), "act": PER_MODEL}
#: The combine's summation order and accumulator. Both decide bits; neither is a kernel detail.
_COMBINE_PINS = {"order": OneOf("ascending_expert"), "accum": OneOf("fp32")}
#: The router GEMM is never quantized (design 00 section 2.7, frozen regions).
_ROUTE_SCORE_PINS = {"router_dtype": OneOf("fp32"), "boundary_out_dtype": OneOf("fp32")}


def register(reg) -> None:
    reg.register_op(
        OpSpec(name="moe.route_score")
        .add_impl(
            ImplSpec(impl_id="deterministic_fp32_gemm", version=1, supported_archs=_SM90, pins=dict(_ROUTE_SCORE_PINS))
        )
        .add_impl(ImplSpec(impl_id="sigmoid_fp32_gemm", version=1, supported_archs=_SM90, pins=dict(_ROUTE_SCORE_PINS)))
    )
    reg.register_op(
        OpSpec(name="moe.route_mechanics")
        .add_impl(
            ImplSpec(impl_id="deterministic_sorted_topk", version=1, supported_archs=_SM90, twin_class=SORTED_TOPK)
        )
        .add_impl(
            ImplSpec(
                impl_id="fused_o2",
                version=1,
                supported_archs=_SM90,
                twin_class=SORTED_TOPK,
            )
        )
        .add_impl(
            ImplSpec(
                impl_id="chunk_sort_gather",
                version=1,
                supported_archs=_SM90,
                twin_class=SORTED_TOPK,
            )
        )
        # Sigmoid scores with a no-aux expert bias and group top-k: a different selection function,
        # not a different implementation of the same one.
        .add_impl(ImplSpec(impl_id="sigmoid_noaux_bias_select", version=1, supported_archs=_SM90))
    )
    reg.register_op(
        OpSpec(name="moe.expert_mlp")
        .add_impl(ImplSpec(
            impl_id="cuda_wgmma_v1", version=1, supported_archs=_SM90,
            pins=dict(_EXPERT_PINS), twin_class="moe.expert_mlp.sm90_wgmma_v1",
        ))
        .add_impl(ImplSpec(
            impl_id="cuda_wgmma_v1_ep_owner_a2a", version=1, supported_archs=_SM90,
            pins=dict(_EXPERT_PINS), twin_class="moe.expert_mlp.sm90_wgmma_v1",
        ))
        .add_impl(
            ImplSpec(
                impl_id="batched_bmm", version=1, supported_archs=_SM90, pins=dict(_EXPERT_PINS), twin_class=LEAFTREE
            )
        )
        .add_impl(
            ImplSpec(
                impl_id="batched_bmm_ep_owner_a2a",
                version=1,
                supported_archs=_SM90,
                pins=dict(_EXPERT_PINS),
                twin_class=LEAFTREE,
            )
        )
        .add_impl(
            ImplSpec(
                impl_id="fused",
                version=1,
                supported_archs=_SM90,
                pins=dict(_EXPERT_PINS),
                twin_class=LEAFTREE,
            )
        )
        # Grouped cuBLASLt. NOT in the leaftree class: the claim has no colocated battery, and a
        # twin class with no proof is the thing this design deleted the contract to stop declaring.
        .add_impl(
            ImplSpec(
                impl_id="grouped_cublaslt",
                version=1,
                supported_archs=_SM90,
            )
        )
    )
    reg.register_op(
        OpSpec(name="moe.combine")
        .add_impl(
            ImplSpec(
                impl_id="pik_leaf_tree", version=1, supported_archs=_SM90, pins=dict(_COMBINE_PINS), twin_class=KORDER
            )
        )
        .add_impl(
            ImplSpec(
                impl_id="pik_leaf_tree_ep_owner_fold",
                version=1,
                supported_archs=_SM90,
                pins=dict(_COMBINE_PINS),
                twin_class=KORDER,
            )
        )
    )
    reg.register_op(
        OpSpec(name="moe.shared_expert").add_impl(ImplSpec(impl_id="eager", version=1, supported_archs=_SM90))
    )
