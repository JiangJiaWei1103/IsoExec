"""Placement movement, constructed by the component from the ``Placement`` it receives once.

The three fill paths of ``docs/nn-component-api.md`` section 1 separate by what the callable is a
function of. These are the middle class: a seam is a function of a ``Placement``, so it cannot be
imported at module scope like stateless arithmetic and it does not need an engine object like a
state-bearing core. It is built HERE, from facts this rank already holds.

Each builder is keyword-only over exactly the values it records, validates its own domain, and
returns a :class:`ResolvedOp`. That is what ``validate_placement`` was doing from the outside: it
compared a binding's DECLARED ``leaves`` / ``leaf_dtype`` against the live ``Placement``, which is
only possible when the two are separate copies. Here there is one value -- the placement's -- so the
comparison has nothing to compare and the refusals that remain are each collective's own.

Where the placement asks for no movement the slot is still FILLED, with the identity and the impl id
``none``. A recorded "no seam here" and an absent entry read the same to a human and differently to
a peer comparison, and only one of them is a statement.

:func:`bind_seam` is the other direction of the same subject: a resolved binding that reduces over a
sharded contraction cannot build its own collective, so the component hands it one. That is still
placement movement, and it lives beside the builders because the refusal is the same sentence
``runtimes/parallel.py::_with_seam`` states -- a binding with no seam keyword would keep running at
TP>1 over a fraction of the contraction and return numbers that look like numbers.
"""

from __future__ import annotations

import inspect
from typing import Any

from ..schema import Placement
from ._slots import ResolvedOp

#: The impl id a seam records where the placement asks for no movement at all.
NO_MOVEMENT = "none"

#: The provider of every collective in this module.
PROVIDER = "ops.collectives"


class SeamError(ValueError):
    """A ``Placement`` a seam refuses."""


def accepts_kw(fn, name: str) -> bool:
    """Does ``fn`` take a keyword called ``name``? The seam question, asked of the callable itself.

    Asked of the CALLABLE rather than read off a declaration because it is a question about one
    resolved binding at one site: whether this kernel exposes the wire is a property of the function
    the resolver returned, and a table saying so would be a second copy of it.
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    p = params.get(name)
    if p is not None and p.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
        return True
    return any(q.kind is inspect.Parameter.VAR_KEYWORD for q in params.values())


def bind_seam(resolved: ResolvedOp, *, site: str, **kw: Any) -> ResolvedOp:
    """``resolved`` with ``kw`` partially applied, or a refusal naming the seam it does not expose.

    Refusing is the point. A binding that reduces over a sharded K and exposes no seam would keep
    running at TP>1 and compute the TP=1 reduction over a fraction of the contraction -- numbers
    that look like numbers. The incumbent's ``_with_seam`` states the same refusal; this records the
    seam NAMES on the resolution as well, under the same ``"seams"`` key the incumbent pins, so the
    two sides of a peer comparison show the same evidence about which wires were handed in. Which
    wires ran where is a placement COORDINATE and not arithmetic, so the fold does not hash it
    against a declared impl (``nn/_slots.py`` says which inputs are hashed and why the rest are not).

    The partially applied callable carries the wrapped one's ``owns`` forward, because that is the
    only home of "what else this callable computes" and a stage that lost it would leave the ops it
    computes with no owner in the composition.
    """
    from .component import PlacementError

    for k in kw:
        if not accepts_kw(resolved.fn, k):
            raise PlacementError(
                f"{site}: {resolved.op} binding {resolved.impl!r} has no keyword-only seam {k!r}; the "
                f"component cannot hand it the collective it needs at this placement (a binding that "
                f"reduces over a sharded K must expose the seam)"
            )
    fn = resolved.fn

    def bound(*a, **k):
        return fn(*a, **kw, **k)

    bound.__name__ = bound.__qualname__ = getattr(fn, "__name__", "bound") + "|sharded"
    bound.owns = dict(getattr(fn, "owns", ()) or {})
    return ResolvedOp(
        resolved.op, resolved.impl, resolved.version, resolved.provider, {**resolved.inputs, "seams": tuple(kw)}, bound
    )


def _declared_version(op: str, impl_id: str) -> int:
    """The version ``ops/collectives/spec.py`` declares for ``(op, impl_id)``.

    Read from the declaration rather than restated here: an impl id this tier invented would not be
    refused by the registry, it would reach the digest as a per-op DIFFERENCE against the peer.
    """
    from ..ops.collectives.spec import IMPLS

    for spec in IMPLS:
        if spec.op == op and spec.impl_id == impl_id:
            return spec.version
    raise SeamError(f"{op}:{impl_id} is not declared in ops/collectives/spec.py")


def _identity(op: str, **inputs) -> ResolvedOp:
    from ..core.bindings import identity

    return ResolvedOp(op, NO_MOVEMENT, None, PROVIDER, inputs, identity)


def tp_copy(placement: Placement, *, site: str) -> ResolvedOp:
    """The column-parallel input wire: identity forward, fixed-tree TP sum backward.

    A trainer needs it because every column-parallel rank computes a partial input gradient over its
    own columns and no one else sums them. An engine holds no gradients and needs nothing -- unless
    sequence parallelism is on, where the seam's forward is the token ALL-GATHER that turns this
    rank's chunk back into the full stream, which is why the mixer reads its token count off the
    seam's output rather than its input.
    """
    del site
    tp, side, sp = placement.tp.size, placement.side, bool(placement.sp)
    if tp == 1 or not (side == "trainer" or sp):
        return _identity("collectives.tp_copy", tp=tp, side=side, sp=sp)
    from ..ops.collectives.tp_bytes import make_seq_all_gather, make_tp_copy

    impl = "seq_all_gather_fwd_tree_rs_bwd" if sp else "identity_fwd_tree_sum_bwd"
    fn = make_seq_all_gather(placement) if sp else make_tp_copy(placement)
    inputs = {"tp": tp, "side": side, "sp": sp, "leaves": int(placement.leaves), "leaf_dtype": placement.leaf_dtype}
    return ResolvedOp("collectives.tp_copy", impl, _declared_version("collectives.tp_copy", impl), PROVIDER, inputs, fn)


def kv_gather(placement: Placement, *, site: str, kv_heads: int) -> ResolvedOp:
    """Reassemble WHOLE kv heads from the ranks that share one, when the trainer split below a head.

    This is the seam the component owns because it knows both halves of the fact. Below the unit
    granule a trainer SPLITS the weight (decision 1: replicating it would leave ``tp // units`` ranks
    each holding a different partial gradient for the same bytes, reduced nowhere), so this rank's
    k/v projection output is a FRACTION of a head; the gather concatenates the fraction of every rank
    that shares the head, and the activation the core sees is whole heads again. An engine holds no
    gradients, replicates instead, and needs no gather.
    """
    tp, side = placement.tp.size, placement.side
    if kv_heads < 1:
        raise SeamError(f"{site}: kv_heads must be >= 1, got {kv_heads}")
    if tp == 1 or side != "trainer" or kv_heads >= tp:
        return _identity("collectives.all_gather", tp=tp, side=side, kv_heads=kv_heads)
    from ..ops.collectives.tp_bytes import make_kv_gather

    impl = "nccl_bytes_tree_rs_bwd"
    fn = make_kv_gather(placement, kv_heads)  # refuses a tp that is not a multiple of the head count
    inputs = {"tp": tp, "side": side, "kv_heads": kv_heads}
    version = _declared_version("collectives.all_gather", impl)
    return ResolvedOp("collectives.all_gather", impl, version, PROVIDER, inputs, fn)


def tp_grad_sum(placement: Placement, *, site: str) -> ResolvedOp:
    """The trainer's partial-input-gradient wire alone: identity forward, fixed-tree TP sum backward.

    :func:`tp_copy` is the MODULE-INPUT seam, and under sequence parallelism it becomes the token
    all-gather. This one is the other half of that op id and never does: it is the wire a
    column-parallel GEMM *inside* an already-gathered block needs, so that the partial input
    gradient every rank computes over its own columns is summed by the fixed tree. The MoE's shared
    expert is the shipped case -- its fc1 reads the stream the mixture already gathered, so the
    gather must not happen a second time, while the gradient sum still has to. The incumbent draws
    exactly this distinction by handing ``moe.shared_expert`` the plain ``make_tp_copy`` even at
    ``sp=True``, where the table's own ``collectives.tp_copy`` entry is the sequence all-gather.
    """
    del site
    tp, side = placement.tp.size, placement.side
    if tp == 1 or side != "trainer":
        return _identity("collectives.tp_copy", tp=tp, side=side)
    from ..ops.collectives.tp_bytes import make_tp_copy

    impl = "identity_fwd_tree_sum_bwd"
    inputs = {"tp": tp, "side": side, "leaves": int(placement.leaves), "leaf_dtype": placement.leaf_dtype}
    version = _declared_version("collectives.tp_copy", impl)
    return ResolvedOp("collectives.tp_copy", impl, version, PROVIDER, inputs, make_tp_copy(placement))


def sp_gather(placement: Placement, *, site: str) -> ResolvedOp:
    """The sequence all-gather a block whose consumers are REPLICATED puts in front of itself.

    A sequence-parallel residual stream carries this rank's token chunk. A mixture's router and
    shared expert read replicated weights, so each rank would otherwise route a different slice of
    the batch against the same expert set -- and the routing decision, unlike a pointwise op, is not
    a function of one token alone once the combine folds k terms per token. The gather restores the
    full stream for the mixture and :func:`sp_scatter` returns the result to this rank's chunk.

    Its backward is a SLICE, not a sum. That is the whole distinction the factory's name carries:
    a replicated-weight consumer computes the COMPLETE input gradient on every rank, so summing the
    group's copies would count it ``tp`` times. The gather whose consumer computes a PARTIAL is
    :func:`tp_copy`, and it reduce-scatters instead.

    ``ops/collectives/spec.py`` DOES declare both seams, at ``SP_SEAM_VERSION``, so the version is
    read off that declaration by :func:`_declared_version` like every other seam here. It used to be
    a hard ``None`` beside a docstring saying no declaration existed; the declaration landed and the
    two statements parted, which is the drift this module exists to make impossible -- a version is
    the only declared signal that a schedule changed, and a seam that answers ``None`` for one the
    registry versions is a record that understates what it knows.
    """
    del site
    op, impl = "collectives.sp_gather", "seq_all_gather_replicated_fwd_slice_bwd"
    tp, sp = placement.tp.size, bool(placement.sp)
    if not sp:
        return _identity(op, tp=tp, sp=sp)
    from ..ops.collectives.tp_bytes import make_seq_all_gather_replicated

    inputs = {"tp": tp, "sp": sp, "rank": placement.tp.rank}
    fn = make_seq_all_gather_replicated(placement)
    return ResolvedOp(op, impl, _declared_version(op, impl), PROVIDER, inputs, fn)


def sp_scatter(placement: Placement, *, site: str) -> ResolvedOp:
    """The inverse of :func:`sp_gather`: the full stream back to this rank's token chunk.

    Forward is a slice and a COPY -- not a view, because the residual join downstream writes in
    place and an autograd output that aliases its input may not be written to. Backward is the
    all-gather, which moves bytes and adds nothing. Its version is ``SP_SEAM_VERSION`` too, and for
    the reason that declaration gives: the two seams are one movement read in two directions, so a
    reader who saw one bump and not the other would be reading a difference that does not exist.
    """
    del site
    op, impl = "collectives.sp_scatter", "seq_scatter_fwd_all_gather_bwd"
    tp, sp = placement.tp.size, bool(placement.sp)
    if not sp:
        return _identity(op, tp=tp, sp=sp)
    from ..ops.collectives.tp_bytes import make_seq_scatter

    inputs = {"tp": tp, "sp": sp, "rank": placement.tp.rank}
    return ResolvedOp(op, impl, _declared_version(op, impl), PROVIDER, inputs, make_seq_scatter(placement))


def row_parallel(placement: Placement, *, site: str, inside_sp_gather: bool = False) -> ResolvedOp:
    """The K-reduction of a row-parallel projection (o_proj, fc2): the placement's fixed leaf tree.

    A function of the LEAF PLAN, at every TP including 1. This slot used to branch on ``tp`` and
    record the ``mm`` resolution at TP=1, on the reasoning that with no cross-rank fold the
    reduction IS the projection GEMM. That reasoning is wrong, and measurably so. At TP=1 one rank
    owns the WHOLE tree: ``leaves`` separate GEMMs, each rounded to ``leaf_dtype``, folded in fp32
    by the fixed balanced tree, one round at the root -- which is the mechanism that makes a TP=1
    trainer bitwise equal to a TP=8 engine, and which ``mm`` (one fp32 accumulation over the whole
    K, one round, no leaf rounding) does not perform. On an H100 at the 9B o_proj the two disagree
    in 41.4% of bf16 elements. An ``nn`` trainer that recorded ``mm`` here would therefore disagree
    with every engine already in the fleet, at TP=1 most of all.

    ``make_row_parallel``'s domain check already admits tp=1 for the same reason, so nothing about
    the factory changes across the degree; only which rank owns which leaf range does.

    On a NON-ACCELERATOR host the factory still BUILDS (its pik imports are all call-time) but
    cannot RUN, so the slot takes ``ops/collectives/reference.py::ref_row_parallel`` -- the same leaf plan
    stated in plain torch -- recorded under the reference provider, with ``version=None`` and with
    THAT table's own impl id, ``ref.leaf_tree``.

    The impl id is the whole comparison, and recording ``pik_tree`` for the reference was a
    false-equal. Nothing in the digest hashes the provider or the version (both ride along for
    diagnosis, because a trainer and an engine legitimately differ in provider and share a wheel),
    so what a peer comparison reads is the op id, the impl id and the inputs. ``pik_tree`` IS
    declared -- ``ops/collectives/spec.py`` gives it twin class ``collectives.row_parallel.pik_tree``
    -- so a CPU reference recording it folded to the same twin class and the same ``leaves`` /
    ``leaf_dtype`` as a real SM90 kernel and digested EQUAL to it, at every o_proj and every fc2.
    That is the one comparison a reference must always lose. ``ref.leaf_tree`` is declared by no
    ``spec.py``, which is deliberate (``checks/execution.py::_declared``): an undeclared id from the
    reference provider is admitted as a class of ONE and can never compare equal to the kernel it is
    a reference for. The id is read off ``ops/reference.py``'s own binding rather than spelled
    here, so the two statements of "what the plain-torch row-parallel is called" cannot part; the
    callable is rebuilt for THIS placement's leaf plan, because that table's binding answers for its
    own default plan and a reference built for another one would state a different function.

    Under SEQUENCE PARALLELISM the tree's LAYOUT changes, and the value does not. A sequence-parallel
    residual stream carries this rank's token chunk, so a block whose module input was all-gathered
    by :func:`tp_copy` must hand a chunk back to the residual join -- and the reduction that returns
    the full stream is a reduce-SCATTER of the identical fixed tree, not a second function.
    ``ops/collectives/spec.py`` declares the two as one twin class
    (``collectives.row_parallel.pik_tree``: "all-reduce returns the full fixed-tree root; SP
    reduce-scatter retains the rank-owned slice"), and the incumbent binds ``pik_tree_rs`` at exactly
    this placement (``runtimes/parallel.py::sharded_op_table``). Recording ``pik_tree`` here while
    the block returned the full stream into a chunked residual would be the numbers-that-look-like-
    numbers failure ``bind_seam`` refuses one paragraph up, with the peer comparison agreeing.

    ``inside_sp_gather`` says this contraction runs INSIDE a region something already gathered, so
    the reduce-scatter must NOT happen here. The mixture's shared expert is the shipped case: the
    router and the shared expert read replicated weights, so :func:`sp_gather` restores the full
    stream in front of them and :func:`sp_scatter` returns the joined result to this rank's chunk
    ONCE, after the combine. The incumbent draws the same line in the same place -- it hands
    ``moe.shared_expert`` the plain ``make_row_parallel`` even at ``sp=True``, where the table's own
    ``collectives.row_parallel`` entry is the reduce-scatter -- and it is the same distinction
    :func:`tp_grad_sum` draws against :func:`tp_copy` for the fc1 wire of that same shared expert.

    THE ARCH QUESTION IS ASKED FIRST, and once, because it is the same question for both layouts.
    The reduce-scatter form used to be chosen ABOVE the arch branch, so a non-accelerator host asked
    for a sequence-parallel row-parallel reduction got ``pik_tree_rs`` -- a declared SM90 impl id, in
    the same twin class as ``pik_tree``, recorded from a composition running plain torch. That is
    precisely the false-equal the paragraph above spends thirty lines preventing for the plain form,
    reintroduced two branches later. It is a REFUSAL now and not a reference, because there is no
    plain-torch reduce-scatter to fall back to: ``ops/collectives/reference.py`` binds the whole tree
    on one rank and nothing that splits the result across a group, and the pik factory builds on any
    host but cannot run on this one. A refusal at placement names the composition; a fabricated id
    would have named the wrong kernel and then failed inside the arithmetic.

    There is no ``deferred_root``. The owner-combine layout -- this rank's partial handed on
    unreduced so the cross-rank root runs inside the combine, together with the routed fold rather
    than beside it -- was reachable from ``nn.MoE`` by no production path, and the moment of the
    root is a LAYOUT the digest cannot see: ``deferred_root`` was recorded as an input and
    ``collectives.row_parallel`` declares ``leaves`` and ``leaf_dtype``, so the fold dropped it and
    the two layouts digested identically with no battery saying they are the same bits. See
    ``moe.py``'s note for what was removed with it and what brings it back.
    """
    tp, g = placement.tp.size, int(placement.leaves)
    # Named HERE, like kv_gather's head count, so the refusal carries the site; the rest of the leaf
    # plan's domain is the factory's own (``tp_tree._tree_domain`` / ``ref_row_parallel``).
    if tp > g or g % tp != 0:
        raise SeamError(
            f"{site}.row_parallel: tp={tp} must divide leaves={g} (every rank owns whole leaves of the fixed tree)"
        )
    op = "collectives.row_parallel"
    inputs = {"tp": tp, "leaves": g, "leaf_dtype": placement.leaf_dtype}
    # The same fixed tree, scattered: this rank keeps its own token slice of the root.
    scattered = bool(placement.sp) and tp > 1 and not inside_sp_gather
    from ._resolve import REFERENCE_PROVIDER, accelerator_provider, reference_binding

    if accelerator_provider(op) is None:
        if scattered:
            raise SeamError(
                f"{site}.row_parallel: a sequence-parallel reduce-scatter of the fixed tree has no "
                f"plain-torch statement, and this host serves {op!r} from the reference table. Recording "
                f"the pik impl id from here would put a reference in the kernel's twin class and digest "
                f"EQUAL to it, which is the one comparison a reference must always lose"
            )
        from ..ops.collectives.reference import ref_row_parallel

        ref_impl = reference_binding(op, site=f"{site}.row_parallel").impl_id
        fn = ref_row_parallel(leaves=g, leaf_dtype=placement.leaf_dtype, tp=tp)
        return ResolvedOp(op, ref_impl, None, REFERENCE_PROVIDER, inputs, fn)
    from ..ops.collectives.tp_tree import make_row_parallel, make_row_parallel_rs

    impl = "pik_tree_rs" if scattered else "pik_tree"
    fn = make_row_parallel_rs(placement) if scattered else make_row_parallel(placement)
    return ResolvedOp(op, impl, _declared_version(op, impl), PROVIDER, inputs, fn)


__all__ = [
    "NO_MOVEMENT",
    "PROVIDER",
    "SeamError",
    "accepts_kw",
    "bind_seam",
    "kv_gather",
    "row_parallel",
    "sp_gather",
    "sp_scatter",
    "tp_copy",
    "tp_grad_sum",
]
