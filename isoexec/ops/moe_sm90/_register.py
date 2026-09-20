"""Registry declarations for unified MoE regions and standalone SM90 primitives.

Expert MLPs have two distinct twin classes: ``moe.expert_mlp.sm90_wgmma_v1`` pairs
CUDA WGMMA with its EP owner-exchange form; ``moe.expert_mlp.leaftree`` pairs batched
BMM with its EP owner-exchange form. Neither class claims equality with the other.
Grouped cuBLASLt has no twin claim. The registry's ``TWIN_PROOFS`` names the evidence
for each class; version 1 SM90 arithmetic is documented in ``ops.py`` and ``csrc/``.

``moe.route.sorted_topk`` pairs dense sorted top-k and the fused O2 router under the
(score descending, index ascending) tie rule. Sigmoid/no-aux selection is separate.
``moe.combine.korder_fp32`` pairs the leaf-tree combine and its EP owner fold with
ascending-expert fp32 accumulation. The shared expert retains its eager declaration.

Expert-region pins describe leaf count, leaf dtype and activation; route-score pins
preserve fp32 router weights and output. Standalone ``moe_sm90`` fc1, fc1_glu, fc2,
route, dispatch and combine primitives declare their own dtype/activation/leaf or
ordering pins and have no twin classes. Execution details remain kernel properties.
"""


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
