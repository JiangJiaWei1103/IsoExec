"""Declarative registry entries for the `collectives` op family."""

from __future__ import annotations

from ...core.registry import PER_MODEL, ImplSpec, OneOf, OpSpec

_SM90 = frozenset({"sm90"})
#: The leaf-tree plan both collectives ops take. `leaves` is config (ISOEXEC_PIK_LEAVES on the
#: bridge path, `Placement.leaves` on the unified one); `leaf_dtype` is the wire dtype.
_TREE_PINS = {"leaves": PER_MODEL, "leaf_dtype": OneOf("bf16", "fp32")}


def register(reg) -> None:
    reg.register_op(
        OpSpec(name="collectives.tree_all_reduce").add_impl(
            ImplSpec(impl_id="pik_tree", version=1, supported_archs=_SM90, pins=dict(_TREE_PINS))
        )
    )
    # Declare all-reduce and SP reduce-scatter as equivalent layouts of the same fixed-tree result.
    reg.register_op(
        OpSpec(name="collectives.row_parallel")
        .add_impl(
            ImplSpec(
                impl_id="pik_tree",
                version=1,
                supported_archs=_SM90,
                pins=dict(_TREE_PINS),
                twin_class="collectives.row_parallel.pik_tree",
            )
        )
        .add_impl(
            ImplSpec(
                impl_id="pik_tree_rs",
                version=1,
                supported_archs=_SM90,
                pins=dict(_TREE_PINS),
                twin_class="collectives.row_parallel.pik_tree",
            )
        )
    )
    # Trainer tensor-parallel byte movements.
    reg.register_op(
        OpSpec(name="collectives.tp_copy").add_impl(
            ImplSpec(
                impl_id="identity_fwd_tree_sum_bwd",
                version=1,
                supported_archs=_SM90,
                pins={
                    "tp": PER_MODEL,
                    # Use the fixed reduction tree for column-parallel input gradients.
                    "backward_reduction": "collectives.tree_all_reduce",
                    "leaves": PER_MODEL,
                    "leaf_dtype": OneOf("bf16", "fp32"),
                },
            )
        )
        # Gather sequence-local inputs and reduce-scatter their partial gradients.
        .add_impl(
            ImplSpec(
                impl_id="seq_all_gather_fwd_tree_rs_bwd",
                version=1,
                supported_archs=_SM90,
                pins={
                    "tp": PER_MODEL,
                    "backward_reduction": "collectives.tree_reduce_scatter",
                    "leaves": PER_MODEL,
                    "leaf_dtype": OneOf("bf16", "fp32"),
                },
            )
        )
    )
    reg.register_op(
        OpSpec(name="collectives.all_gather").add_impl(
            ImplSpec(
                impl_id="nccl_bytes_tree_rs_bwd",
                version=1,
                supported_archs=_SM90,
                pins={
                    "tp": PER_MODEL,
                    # NCCL carries bytes here and performs no arithmetic, so the channel count
                    # cannot move a bit in the forward.
                    "nccl_role": "byte_movement_only",
                    "backward": "collectives.tree_reduce_scatter",
                    "concat": "rank_order_last_dim",
                },
            )
        )
    )
    # Trainer context-parallel movement for the qualified two-rank layout.
    reg.register_op(
        OpSpec(name="collectives.cp_gather").add_impl(
            ImplSpec(
                impl_id="all_gather_unzigzag_fwd_sum_rs_bwd",
                version=1,
                supported_archs=_SM90,
                pins={
                    "cp": OneOf(2),
                    "layout": OneOf("gather_full_keep_owned"),
                    "backward_reduction": OneOf("sum_two_contributors"),
                },
            )
        )
    )
