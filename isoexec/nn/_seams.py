"""Placement movement, constructed by the component from the ``Placement`` it receives once.

The three fill paths of ``docs/nn-component-api.md`` section 1 separate by what the callable is a
function of. These are the middle class: a seam is a function of a ``Placement``, so it cannot be
imported at module scope like stateless arithmetic and it does not need an engine object like a
state-bearing core. It is built HERE, from facts this rank already holds.

:class:`Seams` is re-exported from ``isoexec.nn`` and reached as
:attr:`~isoexec.nn.Component.seams` on a placed component. It is PUBLIC because the three fill
paths were not equally available: ``resolve`` published the stateless-arithmetic path and
``attach_core`` is the adapter's own, while placement movement had no public name, so a component
this tier does not ship could fill its ``mm`` honestly and then had to reach into a private module
for its ``tp_copy``. A tier that publishes two thirds of a contract publishes an argument.

The class binds the two values every builder repeats -- the ``Placement`` this rank received once,
and the site a refusal is named under -- and :meth:`Seams.at` narrows the site for a seam that
belongs to one part of a component. Each method is keyword-only over exactly what it adds,
validates its own domain, and returns a :class:`ResolvedOp`. That is what ``validate_placement``
did from the outside, comparing a binding's DECLARED leaf plan against the live ``Placement``;
here there is one value, so there is nothing to compare and the refusals that remain are each
collective's own.

Where the placement asks for no movement the slot is still FILLED, with the identity and the impl
id ``none``. A recorded "no seam here" and an absent entry read the same to a human and
differently to a peer comparison, and only one of them is a statement.

:func:`bind_seam` is the other direction of the same subject: a resolved binding that reduces over
a sharded contraction cannot build its own collective, so the component hands it one. It is a
function rather than a method because it is a function of the BINDING and not of a placement --
``runtimes/engine_surface.py`` hands an engine's own vocab-parallel group to a log-softmax with no
``Placement`` in reach.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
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
    running at TP>1 and compute the TP=1 reduction over a fraction of the contraction -- numbers that
    look like numbers. The seam NAMES are recorded on the resolution under the same ``"seams"`` key the
    incumbent pins, so both sides show the same evidence about which wires were handed in; which wires
    ran where is a placement COORDINATE and not arithmetic, so the fold does not hash it
    (``nn/_slots.py`` says which inputs are hashed and why).

    The partially applied callable carries the wrapped one's ``owns`` forward, because that is the only
    home of "what else this callable computes".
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


def no_movement(x):
    """The callable a seam slot holds where the placement asks for no movement at all.

    Stated here rather than taken from ``core/bindings.py``, which is the HOST TABLE's module: the
    Stack's per-module wires take their identity from there because a table entry needs one, and a
    component tier that imported it for a one-line function would be reaching into the carrier this
    refactor deletes to say something it owns. What "no movement" means at a seam is a seam fact.
    """
    return x


def _identity(op: str, **inputs) -> ResolvedOp:
    return ResolvedOp(op, NO_MOVEMENT, None, PROVIDER, inputs, no_movement)


@dataclass(frozen=True)
class Seams:
    """The placement movement available at one site, built from the ``Placement`` a rank holds.

    Constructed with the two values every seam is a function of and every builder would otherwise
    repeat: the placement, and the site a refusal and an identity-report entry are named under. A
    component reaches its own through :attr:`~isoexec.nn.Component.seams`, which is the same object
    built from the placement ``apply_placement`` recorded; anything else -- a test, a host walk
    proving what a degree changes -- constructs one directly.

    Args:
        placement: the ``Placement`` this rank was placed under.
        site: the FQN a refusal names and the identity report files a per-site difference under.
    """

    placement: Placement
    site: str

    def at(self, part: str) -> Seams:
        """The same placement, at ``f"{site}.{part}"``.

        A component whose parts take DIFFERENT seams says which part in the site rather than in a
        comment: the mixture's ``fc1`` wire and its ``shared`` fc2 tree are two statements about two
        contractions, and a reader of the identity report needs them under two names.
        """
        if not part:
            raise SeamError(f"{self.site}: Seams.at needs a non-empty part name")
        return Seams(self.placement, f"{self.site}.{part}")

    # -- the column-parallel input wire ------------------------------------------------------------

    def tp_copy(self) -> ResolvedOp:
        """The column-parallel input wire: identity forward, fixed-tree TP sum backward.

        A trainer needs it because every column-parallel rank computes a partial input gradient over
        its own columns and no one else sums them. An engine holds no gradients and needs nothing --
        unless sequence parallelism is on, where the seam's forward is the token ALL-GATHER that
        turns this rank's chunk back into the full stream, which is why the mixer reads its token
        count off the seam's output rather than its input.
        """
        placement = self.placement
        tp, side, sp = placement.tp.size, placement.side, bool(placement.sp)
        if tp == 1 or not (side == "trainer" or sp):
            return _identity("collectives.tp_copy", tp=tp, side=side, sp=sp)
        from ..ops.collectives.tp_bytes import make_seq_all_gather, make_tp_copy

        impl = "seq_all_gather_fwd_tree_rs_bwd" if sp else "identity_fwd_tree_sum_bwd"
        fn = make_seq_all_gather(placement) if sp else make_tp_copy(placement)
        inputs = {"tp": tp, "side": side, "sp": sp, "leaves": int(placement.leaves), "leaf_dtype": placement.leaf_dtype}
        version = _declared_version("collectives.tp_copy", impl)
        return ResolvedOp("collectives.tp_copy", impl, version, PROVIDER, inputs, fn)

    def tp_grad_sum(self) -> ResolvedOp:
        """The trainer's partial-input-gradient wire alone: identity forward, tree TP sum backward.

        :meth:`tp_copy` is the MODULE-INPUT seam and becomes the token all-gather under sequence
        parallelism; this one is the other half of that op id and never does. It is the wire a
        column-parallel GEMM *inside* an already-gathered block needs, so that the partial input gradient
        every rank computes over its own columns is summed by the fixed tree. The MoE's shared expert is
        the shipped case: its fc1 reads the stream the mixture already gathered, so the gather must not
        happen a second time while the gradient sum still has to.
        """
        placement = self.placement
        tp, side = placement.tp.size, placement.side
        if tp == 1 or side != "trainer":
            return _identity("collectives.tp_copy", tp=tp, side=side)
        from ..ops.collectives.tp_bytes import make_tp_copy

        impl = "identity_fwd_tree_sum_bwd"
        inputs = {"tp": tp, "side": side, "leaves": int(placement.leaves), "leaf_dtype": placement.leaf_dtype}
        version = _declared_version("collectives.tp_copy", impl)
        return ResolvedOp("collectives.tp_copy", impl, version, PROVIDER, inputs, make_tp_copy(placement))

    # -- reassembly below the unit granule ---------------------------------------------------------

    def kv_gather(self, *, kv_heads: int) -> ResolvedOp:
        """Reassemble WHOLE kv heads from the ranks that share one, when the trainer split below one.

        The component owns this seam because it knows both halves of the fact. Below the unit granule a
        trainer SPLITS the weight (replicating it would leave ``tp // units`` ranks each holding a
        different partial gradient for the same bytes, reduced nowhere), so this rank's k/v projection
        output is a FRACTION of a head; the gather concatenates every sharing rank's fraction and the core
        sees whole heads again. An engine holds no gradients, replicates instead, and needs no gather.
        """
        placement = self.placement
        tp, side = placement.tp.size, placement.side
        if kv_heads < 1:
            raise SeamError(f"{self.site}: kv_heads must be >= 1, got {kv_heads}")
        if tp == 1 or side != "trainer" or kv_heads >= tp:
            return _identity("collectives.all_gather", tp=tp, side=side, kv_heads=kv_heads)
        from ..ops.collectives.tp_bytes import make_kv_gather

        impl = "nccl_bytes_tree_rs_bwd"
        fn = make_kv_gather(placement, kv_heads)  # refuses a tp that is not a multiple of the head count
        inputs = {"tp": tp, "side": side, "kv_heads": kv_heads}
        version = _declared_version("collectives.all_gather", impl)
        return ResolvedOp("collectives.all_gather", impl, version, PROVIDER, inputs, fn)

    # -- the sequence-parallel pair ----------------------------------------------------------------

    def sp_gather(self) -> ResolvedOp:
        """The sequence all-gather a block whose consumers are REPLICATED puts in front of itself.

        A sequence-parallel residual stream carries this rank's token chunk. A mixture's router and shared
        expert read replicated weights, so each rank would otherwise route a different slice of the batch
        against the same expert set -- and the routing decision, unlike a pointwise op, is not a function
        of one token alone once the combine folds k terms per token. The gather restores the full stream
        and :meth:`sp_scatter` returns the result to this rank's chunk.

        Its backward is a SLICE, not a sum: a replicated-weight consumer computes the COMPLETE input
        gradient on every rank, so summing the group's copies would count it ``tp`` times. The gather whose
        consumer computes a PARTIAL is :meth:`tp_copy`, and it reduce-scatters instead.
        """
        op, impl = "collectives.sp_gather", "seq_all_gather_replicated_fwd_slice_bwd"
        placement = self.placement
        tp, sp = placement.tp.size, bool(placement.sp)
        if not sp:
            return _identity(op, tp=tp, sp=sp)
        from ..ops.collectives.tp_bytes import make_seq_all_gather_replicated

        inputs = {"tp": tp, "sp": sp, "rank": placement.tp.rank}
        fn = make_seq_all_gather_replicated(placement)
        return ResolvedOp(op, impl, _declared_version(op, impl), PROVIDER, inputs, fn)

    def sp_scatter(self) -> ResolvedOp:
        """The inverse of :meth:`sp_gather`: the full stream back to this rank's token chunk.

        Forward is a slice and a COPY -- not a view, because the residual join downstream writes in place
        and an autograd output that aliases its input may not be written to. Backward is the all-gather,
        which moves bytes and adds nothing. Both seams share ``SP_SEAM_VERSION``, because they are one
        movement read in two directions and a reader who saw one bump and not the other would be reading a
        difference that does not exist.
        """
        op, impl = "collectives.sp_scatter", "seq_scatter_fwd_all_gather_bwd"
        placement = self.placement
        tp, sp = placement.tp.size, bool(placement.sp)
        if not sp:
            return _identity(op, tp=tp, sp=sp)
        from ..ops.collectives.tp_bytes import make_seq_scatter

        inputs = {"tp": tp, "sp": sp, "rank": placement.tp.rank}
        return ResolvedOp(op, impl, _declared_version(op, impl), PROVIDER, inputs, make_seq_scatter(placement))

    # -- the context-parallel attention seam -------------------------------------------------------

    def cp_attention(self, core: ResolvedOp | None) -> tuple[ResolvedOp, ResolvedOp | None]:
        """``(the cp_gather record, the attention core that performs it)`` at this placement.

        ONE builder returning BOTH halves, because they are one statement and a caller that made half of it
        would be making a false one. A composition that recorded the gather and did not wrap the core would
        report a movement nothing performs; one that wrapped the core and recorded no gather would run a
        collective the peer comparison cannot see -- which is the failure
        :attr:`~isoexec.nn.Component.CONTEXT_PARALLEL` refuses one level down. From here neither half is
        reachable alone.

        WHAT THE SEAM IS. A context-parallel cut gives this rank the zigzag chunks of every packed sequence
        (``ops/collectives/cp_layout.py``), and attention is the one stage in a dense row whose result is
        not a function of one token's row alone. ``make_cp_attention_core`` all-gathers q, k and v into the
        GLOBAL packed stream, runs the UNMODIFIED inner core over the whole sequence, and keeps the rows of
        this rank's own tokens -- so cp>1 and cp=1 evaluate the identical attention row -- while the
        adjoint un-permutes and reduce-scatters the SUM of the two contributors.

        THE CORE'S OWN RESOLUTION DOES NOT MOVE, and that is the claim rather than an omission: the
        arithmetic is the same kernel over the same bytes, and what a CP cut changes is which rank held
        them. The returned core carries the op id, impl id, version and inputs it arrived with, and the
        movement is recorded BESIDE it under its own op id. ``cp`` is its only input because it is the only
        part a caller chooses; the layout, the concatenation order and the two-contributor backward are the
        impl's own. Degree 4 refuses twice before any collective -- at ``Placement`` and again at
        ``cp_gather._cp_axis`` -- because that backward's SUM is order-free only for two contributors.

        ``core`` is ``None`` for a side whose core arrives AFTER placement (an engine's ``attach_core``).
        cp is structurally 1 there, so there is nothing to wrap and the seam is the recorded identity. A
        cp>1 placement with no core in hand REFUSES rather than recording a gather in front of a slot
        nothing has filled.
        """
        op, impl = "collectives.cp_gather", "all_gather_unzigzag_fwd_sum_rs_bwd"
        placement = self.placement
        cp = placement.cp.size
        if cp == 1:
            return _identity(op, cp=cp), core
        if core is None:
            raise SeamError(
                f"{self.site}.cp_attention: cp={cp} and no attention core was resolved at this site. The "
                f"context-parallel seam IS the core, gathered; recording the gather next to a slot nothing "
                f"has filled would state a movement no callable performs"
            )
        from ..ops.collectives.cp_gather import make_cp_attention_core, make_cp_gather

        gather = ResolvedOp(op, impl, _declared_version(op, impl), PROVIDER, {"cp": cp}, make_cp_gather(placement))
        wrapped = make_cp_attention_core(core.fn, placement)
        # The gather is an op THIS callable computes, so the statement lives on the callable -- the
        # one home ``_slots.ResolvedOp.owns`` gives it -- and ``checks/execution.records_from_tree``
        # checks it against the owner record above instead of emitting a second, input-less one.
        wrapped.owns = {**core.owns, core.op: core.impl, op: impl}
        return gather, ResolvedOp(core.op, core.impl, core.version, core.provider, core.inputs, wrapped)

    # -- the row-parallel K-reduction --------------------------------------------------------------

    def row_parallel(self, *, inside_sp_gather: bool = False, deferred_root: bool = False) -> ResolvedOp:
        """The K-reduction of a row-parallel projection (o_proj, fc2): the placement's fixed leaf tree.

        A function of the LEAF PLAN, at every TP INCLUDING 1 -- not the ``mm`` resolution, however tempting
        that looks with no cross-rank fold to perform. At TP=1 one rank owns the WHOLE tree: ``leaves``
        separate GEMMs, each rounded to ``leaf_dtype``, folded in fp32 by the fixed balanced tree, one
        round at the root. That is the mechanism that makes a TP=1 trainer bitwise equal to a TP=8 engine,
        and ``mm`` (one fp32 accumulation over the whole K, one round, no leaf rounding) does not perform
        it: on an H100 at the 9B o_proj the two disagree in 41.4% of bf16 elements. ``make_row_parallel``'s
        domain check admits tp=1 for the same reason, so nothing about the factory changes across the
        degree; only which rank owns which leaf range does.

        On a NON-ACCELERATOR host the factory still BUILDS (its pik imports are all call-time) but cannot
        RUN, so the slot takes ``ops/collectives/reference.py::ref_row_parallel`` -- the same leaf plan in
        plain torch -- under the reference provider, with ``version=None`` and with THAT table's own impl
        id, ``ref.leaf_tree``.

        THE IMPL ID IS THE WHOLE COMPARISON. Nothing in the digest hashes the provider or the version, so
        what a peer reads is the op id, the impl id and the inputs. ``pik_tree`` IS declared, with twin
        class ``collectives.row_parallel.pik_tree``, so a CPU reference recording it folded to the same
        twin class and the same leaf plan as a real SM90 kernel and digested EQUAL to it at every o_proj
        and fc2 -- the one comparison a reference must always lose. ``ref.leaf_tree`` is declared by no
        ``spec.py`` on purpose (``checks/execution.py::_declared``): an undeclared id from the reference
        provider is a class of ONE. It is read off ``ops/reference.py``'s own binding rather than spelled
        here, and the callable is rebuilt for THIS placement's leaf plan, because that binding answers for
        its own default plan.

        Under SEQUENCE PARALLELISM the tree's LAYOUT changes and the value does not: a block whose module
        input was all-gathered by :meth:`tp_copy` must hand a chunk back to the residual join, and the
        reduction that returns the full stream is a reduce-SCATTER of the identical fixed tree, not a
        second function. ``ops/collectives/spec.py`` declares the two as one twin class. Recording
        ``pik_tree`` here while the block returned the full stream into a chunked residual would be the
        numbers-that-look-like-numbers failure :func:`bind_seam` refuses.

        ``inside_sp_gather`` says this contraction runs INSIDE a region something already gathered, so the
        reduce-scatter must NOT happen here. The mixture's shared expert is the shipped case: the router
        and the shared expert read replicated weights, so :meth:`sp_gather` restores the full stream in
        front of them and :meth:`sp_scatter` returns the joined result to this rank's chunk ONCE, after the
        combine. It is the same distinction :meth:`tp_grad_sum` draws against :meth:`tp_copy` for that
        expert's fc1 wire.

        THE ARCH QUESTION IS ASKED FIRST, and once, because it is the same question for both layouts. Ask
        it after choosing the reduce-scatter form and a non-accelerator host records ``pik_tree_rs`` -- a
        declared SM90 impl id in the same twin class -- from a composition running plain torch, which is
        the false-equal above reintroduced two branches later. It is a REFUSAL and not a reference because
        there is no plain-torch reduce-scatter to fall back to: the reference binds the whole tree on one
        rank, and the pik factory builds on any host but cannot run on this one.

        ``deferred_root`` hands the caller THIS RANK'S PARTIAL instead of the root, with the tree it still
        owes attached to the callable (``ops/collectives/tp_tree.make_row_parallel_partial``). The
        mixture's shared expert at the owner-combine placement is the one caller: the combine executes the
        identical fixed tree for each token by the rank that owns it, together with the routed fold,
        instead of every rank all-reducing every row twice. Only the executing rank and the transport move,
        so the impl id is ``pik_tree`` either way and the recorded inputs are the same.

        That the digest cannot see the difference is deliberate. An impl id or an input distinguishing the
        two layouts would make an engine that defers its root and a trainer that does not compare UNEQUAL
        at this slot, which is the one comparison the whole leaf-tree contract exists to make pass. What
        holds the claim up is therefore a measurement rather than the record, taken on the live operand at
        every geometry: the owner combine compares its own result against the in-place composition bit for
        bit before it serves one, agrees the verdict across the group, and runs the in-place trees on any
        dissent. A layout that stopped computing the same bits would stop being served, not start digesting
        differently.
        """
        placement, site = self.placement, self.site
        tp, g = placement.tp.size, int(placement.leaves)
        if deferred_root and (not inside_sp_gather or tp == 1):
            raise SeamError(
                f"{site}.row_parallel: deferred_root is the owner-combine layout of a contraction that runs "
                f"inside an already-gathered region at tp>1 (got inside_sp_gather={inside_sp_gather}, tp={tp}); "
                f"there is nothing to defer at tp=1 and no combine owns a reduce-scattered root"
            )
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
            if deferred_root:
                raise SeamError(
                    f"{site}.row_parallel: the owner-combine layout hands on an unreduced partial with the pik "
                    f"tree attached to it, and this host serves {op!r} from the reference table, which states the "
                    f"whole tree on one rank and nothing that defers it. Recording the pik impl id from here "
                    f"would put a reference in the kernel's twin class"
                )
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
        from ..ops.collectives.tp_tree import make_row_parallel, make_row_parallel_partial, make_row_parallel_rs

        impl = "pik_tree_rs" if scattered else "pik_tree"
        if deferred_root:
            fn = make_row_parallel_partial(placement)
        else:
            fn = make_row_parallel_rs(placement) if scattered else make_row_parallel(placement)
        return ResolvedOp(op, impl, _declared_version(op, impl), PROVIDER, inputs, fn)


__all__ = [
    "NO_MOVEMENT",
    "PROVIDER",
    "SeamError",
    "Seams",
    "accepts_kw",
    "bind_seam",
    "no_movement",
]
