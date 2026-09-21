"""Architecture-neutral moe API; importing the facade does not load kernel providers."""

from .._dispatch import exported as _exported

_EXPORTS = {
    "GroupedPlan": ("ops", "GroupedPlan"),
    "RoutePlan": ("ops", "RoutePlan"),
    "_PikTreeAllReduce": ("moe_batch_invariant", "_PikTreeAllReduce"),
    "_install_moe_matmul_invariance": ("moe_batch_invariant", "_install_moe_matmul_invariance"),
    "alloc_sleepable": ("moe_fused_weights", "alloc_sleepable"),
    "attach": ("packed_experts", "attach"),
    "build_combine_rows": ("moe_combine_kernel", "build_combine_rows"),
    "bump_epoch": ("param_storage", "bump_epoch"),
    "bump_sync_epoch": ("param_storage", "bump_sync_epoch"),
    "combine": ("ops", "combine"),
    "dispatch": ("ops", "dispatch"),
    "engine_combine_owner": ("moe_pik_combine_owner", "engine_combine_owner"),
    "engine_route_mechanics_o2": ("moe_router_o2_kernel", "engine_route_mechanics_o2"),
    "engine_router_o2_counts": ("moe_router_o2_kernel", "engine_router_o2_counts"),
    "engine_shared_glu_epilogue": ("moe_preamble_o12", "engine_shared_glu_epilogue"),
    "experts": ("ops", "experts"),
    "fc1": ("ops", "fc1"),
    "fc1_glu": ("ops", "fc1_glu"),
    "fc2": ("ops", "fc2"),
    "fused_combine": ("moe_combine_backward", "fused_combine"),
    "indexed_bmm": ("moe_indexed_bmm", "indexed_bmm"),
    "indexed_bmm_ready": ("moe_indexed_bmm", "indexed_bmm_ready"),
    "integration": ("integration", None),
    "leaftree_fold_stats": ("moe_batched_experts", "leaftree_fold_stats"),
    "make_plan": ("ops", "make_plan"),
    "materialize_meta_experts": ("packed_experts", "materialize_meta_experts"),
    "moe": ("ops", "moe"),
    "moe_batch_invariant": ("moe_batch_invariant", None),
    "moe_batched_experts": ("moe_batched_experts", None),
    "moe_combine_backward": ("moe_combine_backward", None),
    "moe_combine_kernel": ("moe_combine_kernel", None),
    "moe_combine_rows_kernel": ("moe_combine_rows_kernel", None),
    "moe_epilogue_kernel": ("moe_epilogue_kernel", None),
    "moe_fc2_ingemm": ("moe_fc2_ingemm", None),
    "moe_fused_permute": ("moe_fused_permute", None),
    "moe_fused_weights": ("moe_fused_weights", None),
    "moe_indexed_bmm": ("moe_indexed_bmm", None),
    "moe_leafcombine_kernel": ("moe_leafcombine_kernel", None),
    "moe_ordered_dispatch": ("moe_ordered_dispatch", None),
    "moe_pik_combine_owner": ("moe_pik_combine_owner", None),
    "moe_preamble_o12": ("moe_preamble_o12", None),
    "moe_router_o2_kernel": ("moe_router_o2_kernel", None),
    "moe_weight_cache": ("moe_weight_cache", None),
    "ops": ("ops", None),
    "packed_experts": ("packed_experts", None),
    "param_storage": ("param_storage", None),
    "release_to_storage_owner": ("packed_experts", "release_to_storage_owner"),
    "route": ("ops", "route"),
    "route_to_permuted_rows": ("moe_fused_permute", "route_to_permuted_rows"),
    "set_buffer_allocator": ("param_storage", "set_buffer_allocator"),
    "stage_shared_partial": ("moe_pik_combine_owner", "stage_shared_partial"),
    "stats": ("integration", "stats"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    return _exported("moe", name, _EXPORTS)


def __dir__():
    return sorted(set(globals()) | set(__all__))
