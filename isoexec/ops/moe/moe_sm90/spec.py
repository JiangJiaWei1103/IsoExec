"""Registry declarations for the unified MoE regions this package's kernels serve.

``moe.expert_mlp.sm90_wgmma_v1`` pairs CUDA WGMMA with its EP owner-exchange form.
The registry's ``TWIN_PROOFS`` names its evidence; version 1 SM90
arithmetic is documented in ``ops.py`` and ``csrc/``.

``moe.route.sorted_topk`` pairs dense sorted top-k and the fused O2 router under the
(score descending, index ascending) tie rule. Sigmoid/no-aux selection is separate.
``moe.combine.korder_fp32`` pairs the leaf-tree combine and its EP owner fold with
ascending-expert fp32 accumulation. The shared expert retains its eager declaration.

Expert-region inputs are leaf count, leaf dtype and activation: the caller supplies
all three, so they are ``ANY``/``OneOf`` here. The combine's order and accumulator
and the route-score dtypes are the family's arithmetic, fixed by the kernels in
``ops/moe/spec.py``, and are declared nowhere -- nobody chooses them. The combine's
slot-level summation order, finer than the family's because this kernel sees route
slots, is :data:`SM90_COMBINE_ORDER` below, beside the kernel.

No op id here names an architecture. An ``moe_sm90.*`` id would restate a kernel the
family ids already declare, and nothing binds one, so it would reach no digest and
claim nothing a host could be held to. The fc1/fc1_glu/fc2 GEMMs the expert region
folds in are covered by ``moe.expert_mlp``, whose ``inputs`` carry the leaf plan,
leaf dtype and activation the callers actually supply.

Declarations are flat: each impl names its op, and ``Registry.add`` groups them. Nothing here
imports a kernel: reading op metadata must not build or load the extension.
"""


from ....core.registry import ANY, ImplSpec, OneOf

#: The FC1 GLU epilogue's activation. The arithmetic is the CUDA sources' -- ``csrc/chunk_fc1.cuh``,
#: ``csrc/gathered_fc1.cuh``, ``csrc/wide_fc1.cuh`` and ``csrc/small_gemm.cuh`` each spell
#: ``x / (1 + expf(-x))`` inline -- and ``mlp.act`` owns the reference function this names.
FC1_GLU_ACT = "silu"

#: The standalone combine's summation order: ascending expert id, then route slot within it.
#: ``csrc/compact_combine.cuh`` walks the rows in exactly that order. Finer than the family's
#: ``COMBINE_ORDER`` because this kernel sees route slots and the contracted op does not, so it is
#: named apart rather than shadowing it.
SM90_COMBINE_ORDER = "ascending_expert_then_slot"

_SM90 = frozenset({"sm90"})
KORDER = "moe.combine.korder_fp32"
SORTED_TOPK = "moe.route.sorted_topk"
#: The fc2 leaf-tree plan the caller supplies, plus the activation the expert MLP calls (`mlp.act`
#: owns its arithmetic).
_EXPERT_INPUTS = {"leaves": ANY, "leaf_dtype": OneOf("bf16", "fp32"), "act": ANY}

IMPLS: tuple[ImplSpec, ...] = (
    ImplSpec(
        op="moe.route_score",
        impl_id="deterministic_fp32_gemm",
        version=1,
        supported_archs=_SM90,
    ),
    ImplSpec(
        op="moe.route_score",
        impl_id="sigmoid_fp32_gemm",
        version=1,
        supported_archs=_SM90,
    ),
    ImplSpec(
        op="moe.route_mechanics",
        impl_id="deterministic_sorted_topk",
        version=1,
        supported_archs=_SM90,
        twin_class=SORTED_TOPK,
    ),
    ImplSpec(
        op="moe.route_mechanics",
        impl_id="fused_o2",
        version=1,
        supported_archs=_SM90,
        twin_class=SORTED_TOPK,
    ),
    # Sigmoid scores with a no-aux expert bias and group top-k: a different selection function,
    # not a different implementation of the same one.
    ImplSpec(op="moe.route_mechanics", impl_id="sigmoid_noaux_bias_select", version=1, supported_archs=_SM90),
    ImplSpec(
        op="moe.expert_mlp",
        impl_id="cuda_wgmma_v1",
        version=1,
        supported_archs=_SM90,
        inputs=dict(_EXPERT_INPUTS),
        twin_class="moe.expert_mlp.sm90_wgmma_v1",
    ),
    ImplSpec(
        op="moe.expert_mlp",
        impl_id="cuda_wgmma_v1_ep_owner_a2a",
        version=1,
        supported_archs=_SM90,
        inputs=dict(_EXPERT_INPUTS),
        twin_class="moe.expert_mlp.sm90_wgmma_v1",
    ),
    ImplSpec(
        op="moe.combine",
        impl_id="pik_leaf_tree",
        version=1,
        supported_archs=_SM90,
        twin_class=KORDER,
    ),
    ImplSpec(
        op="moe.combine",
        impl_id="pik_leaf_tree_ep_owner_fold",
        version=1,
        supported_archs=_SM90,
        twin_class=KORDER,
    ),
    ImplSpec(op="moe.shared_expert", impl_id="eager", version=1, supported_archs=_SM90),
)
