"""Declarative registry entries for the `collectives` op family.

Declarations are flat: each impl names its op, and ``Registry.add`` groups them. The inputs below
are the fixed-reduction-tree contract -- ``runtimes/parallel.validate_placement`` judges a live
``Placement`` against them by value -- and they are inputs precisely because the CALLER supplies
them: ``leaves`` comes off the placement (or ``ISOEXEC_PIK_LEAVES``), ``leaf_dtype`` is the wire
dtype, ``tp`` and ``cp`` are the group degrees. What the movement itself fixes -- NCCL's byte-only
role, the concatenation order, the CP layout and its two-contributor backward -- are the module
constants below, and are declared nowhere: each is a property of the movement rather than a value
anyone chooses. An all-gather that carries bytes and performs no arithmetic cannot round, its
concatenation order is the rank order it writes in, and the context-parallel core gathers the full
sequence and keeps only the rank's own rows so that CP>1 and CP=1 evaluate the identical attention
row.

Of those constants only ``CP_LAYOUT`` has a reader -- ``cp_gather`` stamps it on the core it returns
-- and only ``SP_SEAM_VERSION`` is read, by this module's own ``ImplSpec``s. The rest are words:
nothing imports them, so changing one changes no behaviour and refuses nothing. They are written
down because a property of a movement is still something the trainer and the engine have to agree
about, and a sentence is the only place a transport can be held against it.

The two sequence-parallel seams of the residual stream are the same statement carried further. They
are one split -- equal rank-ordered token chunks along dim 0 -- read in opposite directions, and
they are the only entries here that move bytes in BOTH directions: the gather concatenates and its
adjoint selects this rank's chunk, the scatter copies a slice and its adjoint concatenates. Nothing
in either seam performs a floating-point addition, so nothing in either can round, which is exactly
why neither declares a leaf plan. The fixed reduction tree -- the one thing in this family that does
round -- is absent from both directions of both, unlike ``tp_copy:seq_all_gather_fwd_tree_rs_bwd``
above, whose forward is the same gather and whose backward IS that tree.

Import-light on purpose: this module is what reading op metadata imports, so it names no kernel.
"""

from __future__ import annotations

from ...core.registry import ANY, ImplSpec, OneOf

#: NCCL moves bytes here and performs no arithmetic, so the channel count cannot move a bit.
NCCL_ROLE = "byte_movement_only"

#: The gathered result is each rank's slice in rank order along the last dimension.
ALL_GATHER_CONCAT = "rank_order_last_dim"

#: The context-parallel attention core: gather every rank's tokens, keep the owned rows' output.
#: ``cp_gather.make_cp_attention_core`` stamps this same name on the callable it returns.
CP_LAYOUT = "gather_full_keep_owned"

#: Its backward: a row's cotangent is the sum of exactly two contributors (own rank and peer).
CP_BACKWARD_REDUCTION = "sum_two_contributors"

#: The sequence-parallel layout of the residual stream, and the whole of what both SP seams are:
#: equal, rank-ordered token chunks along dim 0. ``tp_bytes._seq_chunk`` refuses a packed stream
#: that does not divide rather than padding one, so the chunk boundaries are the host's to get right
#: and never this movement's to invent.
SP_STREAM_SPLIT = "rank_order_dim0_chunks"

#: Both SP seams carry bytes in the forward AND in the adjoint -- concatenate, select, copy -- and
#: add nothing anywhere, so no transport choice can move a bit of either. The forward gather has two
#: transports (the symmetric-memory P2P pool and NCCL) and they agree bitwise over the complete bf16
#: encoding space, signed zeros and NaN payloads included; like ``NCCL_ROLE`` that is a property of
#: the movement and not a value anyone selects.
SP_SEAM_ROLE = "byte_movement_only_both_directions"

#: The replicated-consumer gather's adjoint: this rank's own chunk, selected, never summed. Its
#: consumers hold REPLICATED weights and each compute the COMPLETE input gradient, so folding the
#: group's copies with the tree would count the gradient ``tp`` times. The gather whose consumer
#: computes a PARTIAL is ``collectives.tp_copy``, and that one does reduce-scatter.
SP_GATHER_BACKWARD = "own_chunk_no_reduction"

#: The two SP seams' shared recipe identity. One number for both because they are one movement read
#: in two directions: a change to the bytes ``tp_bytes._gather_dim0`` writes changes the gather's
#: forward and the scatter's backward together, so a reader who saw one bump and not the other would
#: be reading a difference that does not exist. ``nn/_seams.py`` takes the version off this
#: declaration rather than restating it, because the version is the only declared signal that a
#: schedule changed and a second copy of that signal is the one drift nobody can see.
SP_SEAM_VERSION = 1

_SM90 = frozenset({"sm90"})
#: The leaf-tree plan both collectives ops take from their caller. `leaves` is config
#: (ISOEXEC_PIK_LEAVES on the bridge path, `Placement.leaves` on the unified one); `leaf_dtype` is
#: the wire dtype.
_TREE_INPUTS = {"leaves": ANY, "leaf_dtype": OneOf("bf16", "fp32")}

IMPLS: tuple[ImplSpec, ...] = (
    ImplSpec(
        op="collectives.tree_all_reduce",
        impl_id="pik_tree",
        version=1,
        supported_archs=_SM90,
        inputs=dict(_TREE_INPUTS),
    ),
    # Declare all-reduce and SP reduce-scatter as equivalent layouts of the same fixed-tree result.
    ImplSpec(
        op="collectives.row_parallel",
        impl_id="pik_tree",
        version=1,
        supported_archs=_SM90,
        inputs=dict(_TREE_INPUTS),
        twin_class="collectives.row_parallel.pik_tree",
    ),
    ImplSpec(
        op="collectives.row_parallel",
        impl_id="pik_tree_rs",
        version=1,
        supported_archs=_SM90,
        inputs=dict(_TREE_INPUTS),
        twin_class="collectives.row_parallel.pik_tree",
    ),
    # Trainer tensor-parallel byte movements.
    ImplSpec(
        op="collectives.tp_copy",
        impl_id="identity_fwd_tree_sum_bwd",
        version=1,
        supported_archs=_SM90,
        # The backward's fixed reduction tree (``collectives.tree_all_reduce``) is the impl, not an
        # input: this impl id IS "identity forward, tree sum backward".
        inputs={"tp": ANY, **_TREE_INPUTS},
    ),
    # Gather sequence-local inputs and reduce-scatter their partial gradients.
    ImplSpec(
        op="collectives.tp_copy",
        impl_id="seq_all_gather_fwd_tree_rs_bwd",
        version=1,
        supported_archs=_SM90,
        inputs={"tp": ANY, **_TREE_INPUTS},
    ),
    ImplSpec(
        op="collectives.all_gather",
        impl_id="nccl_bytes_tree_rs_bwd",
        version=1,
        supported_archs=_SM90,
        # NCCL carries bytes here and performs no arithmetic, so the channel count cannot move a bit
        # in the forward; the role, the concatenation order and the backward are all this impl's.
        inputs={"tp": ANY},
    ),
    # The two sequence-parallel seams of the residual stream: ``SP_STREAM_SPLIT`` read in opposite
    # directions. Both impl ids name their forward and their adjoint, as the two ``tp_copy`` ids do.
    #
    # ``tp`` is the only input. The split, both adjoints and the two-transport byte gather are the
    # impl (``SP_STREAM_SPLIT``, ``SP_GATHER_BACKWARD``, ``SP_SEAM_ROLE``); the TP rank the factories
    # also read is a coordinate every peer differs in by construction rather than a decision anyone
    # makes -- ``all_gather`` above reads one too and declares only the degree -- and the process
    # group is a host-owned handle, not a value two sides compare. No leaf plan: neither direction
    # of either seam reaches the fixed tree, so ``leaves`` and ``leaf_dtype`` would constrain nothing.
    #
    # No ``twin_class`` either: a class is impls OF ONE OP proven bitwise-equal, and each of these
    # ops has exactly one impl. The equality that IS proved -- the P2P byte gather against the NCCL
    # one, over the complete bf16 encoding space (``tests/seq_p2p_gather_gpu.py``, eight ranks, two
    # TP groups) -- is inside this single impl, and a class name with no second member would claim a
    # comparison nobody ran.
    #
    # ``sm90`` because that is where the battery ran: the shipped forward's fast path is pik's
    # symmetric-memory P2P pool, and the CPU/gloo battery (``tests/test_seq_parallel_cpu.py``)
    # exercises the shapes and the adjoints, not the transport a proof would have to travel with.
    ImplSpec(
        op="collectives.sp_gather",
        impl_id="seq_all_gather_replicated_fwd_slice_bwd",
        version=SP_SEAM_VERSION,
        supported_archs=_SM90,
        inputs={"tp": ANY},
    ),
    ImplSpec(
        op="collectives.sp_scatter",
        impl_id="seq_scatter_fwd_all_gather_bwd",
        version=SP_SEAM_VERSION,
        supported_archs=_SM90,
        inputs={"tp": ANY},
    ),
    # Trainer context-parallel movement for the qualified two-rank layout.
    ImplSpec(
        op="collectives.cp_gather",
        impl_id="all_gather_unzigzag_fwd_sum_rs_bwd",
        version=1,
        supported_archs=_SM90,
        # Only the degree is the caller's; the layout and its two-contributor backward are the impl.
        inputs={"cp": OneOf(2)},
    ),
)
