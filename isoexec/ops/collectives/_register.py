"""Declarative registry entries for the ``collectives`` op family. No kernel behavior lives here.

``collectives.tree_all_reduce`` is pik's fixed balanced binary tree, with NCCL moving bytes only;
``collectives.row_parallel`` is Megatron's ``RowParallelLinear.forward`` rebound onto the pik
leaf-tree GEMM. Both take the same two pins, and both are the host's: how many leaves the tree has
and what dtype the leaves are in. Those two decide the reduction order, which is the whole of what
a TP-invariance claim rests on.

``collectives.tp_copy`` and ``collectives.all_gather`` are the two TRAINER-side TP wires
``runtimes/parallel.sharded_op_table`` installs at TP>1 (M4). Both are declared here so
``checks/execution.py`` can hash what a trainer bound -- an unregistered impl id is a refusal there,
not a shrug. Their pins are the host's decisions that change bits: the TP degree, and WHICH
reduction each one's adjoint is.

``collectives.nccl_pin`` is GONE (M6.4). It declared six exact ALGO/MIN/MAX identities as an op with
impls, which made a process-wide ENVIRONMENT fact look like a table binding: no host ever bound it,
no ``OpTable`` could hold it, and the only thing that read it was the contract's own (op, site)
selection. The identities themselves are alive and useful --
``ops/collectives/nccl_identity.py`` still names them and still reports which one a process is
running -- and ``checks/toolchain.py`` carries the whole NCCL story in ``engine_switches.nccl`` as
receipt material, deliberately not compared: the trainer configures channels per communicator and
the engine runs a process-wide cap, both green, because every reduction whose ORDER is contracted is
bound to ``pik_tree``, which the execution digest does compare.
"""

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
    # Two LAYOUTS of one fold, declared as twins under reconstruction (``TWIN_PROOFS``): ``pik_tree``
    # all-reduces the leaf-tree root to every rank; ``pik_tree_rs`` (sequence parallelism,
    # ``Placement.sp``) reduce-scatters the SAME root so each rank keeps its rank-ordered first-dim
    # chunk. A distinct impl id because the callable's contract differs ([T, N] vs [T/tp, N]); one
    # twin class because every value either computes is a value of the same root, which is what lets
    # an SP trainer and a non-SP engine digest the same.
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
    # -- M4: the trainer's TP movement pair. TRAINER sites only -- an engine holds no gradients, so
    # there is nothing for tp_copy's backward to sum, and its below-units projections are replicated
    # rather than split, so there is nothing for all_gather to reassemble. At TP=1 neither is bound.
    reg.register_op(
        OpSpec(name="collectives.tp_copy").add_impl(
            ImplSpec(
                impl_id="identity_fwd_tree_sum_bwd",
                version=1,
                supported_archs=_SM90,
                pins={
                    "tp": PER_MODEL,
                    # WHICH reduction sums the column-parallel partials. It is pik's fixed tree and
                    # not an NCCL SUM because M4 unpins the trainer's NCCL channels: a ring/tree
                    # NCCL SUM's per-element order depends on the channel count and the payload.
                    "backward_reduction": "collectives.tree_all_reduce",
                    "leaves": PER_MODEL,
                    "leaf_dtype": OneOf("bf16", "fp32"),
                },
            )
        )
        # Sequence parallelism (``Placement.sp``): the same module-input seam, but the input is this
        # rank's token chunk. Forward is a rank-ordered first-dim all-gather (bytes); the backward is
        # pik's fixed-tree reduce-scatter -- ``tree_all_reduce`` followed by a slice, bit for bit.
        # PLACEMENT_SCOPED like its sibling, so it never enters the digest a peer compares.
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
    # -- context parallelism (trainer only, degree 2). The gather moves BYTES in the forward (rank-ordered
    # all-gather + the zigzag inverse permutation), so the attention core it feeds is the unchanged
    # ``attention.core.gqa`` binding and its rows are the CP=1 rows by construction. The pins are the
    # host's decisions that change GRADIENT bits: the degree, the layout (which rows a rank keeps) and
    # the adjoint's reduction -- a plain SUM that is order-free only because there are two contributors.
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
