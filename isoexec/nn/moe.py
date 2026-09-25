"""``MoE``: a top-k mixture -- the router, the routed experts, and the optional shared expert.

This is the component that touches every fill path in ``docs/nn-component-api.md`` section 1 at
once: stateless arithmetic it imports (``moe.route_score``, ``moe.route_mechanics``), placement
movement it constructs (the SP seams, the shared expert's two wires, the EP/ETP wrappers around
``moe.expert_mlp`` and ``moe.combine``), and parameters whose very EXISTENCE on this rank is a
function of the placement. Three facts carry the whole file, and each is load-bearing in a way a
shape assertion would not catch.

The combine's fold order, and why the held experts stay in ascending global id
=============================================================================

A token's routed output is the sum of its ``k`` expert terms. ``ops/moe/spec.py`` pins that sum:
**ascending GLOBAL expert id**, fp32 accumulator, one narrowing at the end. Change the order or
narrow the accumulator and the same weights produce different bits at a different EP layout -- which
is precisely the divergence the EP proof exists to exclude. So when ``apply_placement`` prunes the
experts this rank does not own, it deletes them from the ``ModuleList`` *in place* and keeps the
survivors under their original keys. The names stay global (``experts.13.gate`` is expert 13 on
every rank), the iteration order stays ascending, and ``expert_weight_views`` stacks them in that
order -- so the local expert index the kernel sees is ``global - lo``, a shift, never a permutation.
Re-keying the survivors ``0..n-1`` would produce the same shapes and a silently different fold.

The expert reduction, and the one layout this component will not build
=====================================================================

At ETP > 1 each rank holds a K-slice of every expert's fc2, so each computes an fp32 PARTIAL of the
same term. Those partials are folded by the fixed tree, not by NCCL's own reduction, whose order is
a function of the transport, and the tree runs IN ``expert_mlp``: each rank's partial is reduced
before the ordered fold. ``etp`` and ``fc2_leaves_local`` are recorded beside it and are NOT hashed
by the execution fold, which is the leaf-tree contract speaking rather than an omission -- the
tree's result is a function of ``leaves`` and ``leaf_dtype`` (both declared, both hashed) and not of
how many ranks own them, which is the same property that lets a TP=1 trainer compare bitwise equal
to a TP=8 engine.

THE OWNER COMBINE IS NOT BUILT HERE. The other place to run that tree is at the combine: the
partials travel on the ``ExpertOutputs`` and the combine kernel runs the cross-rank root ONCE, after
the ordered fold, together with the shared expert's own deferred fc2 partial. One collective instead
of two -- and a DIFFERENT association of fp32 additions, for which no battery in this repo compares
the two layouts bit for bit. The machinery for it used to live in this file, and it had no way into
production: ``ops/moe/resolve.py`` returns ``combine_fixed_order``, which takes no ``owner_group``
seam, and this component has no injection point for a combine, so the only thing that ever reached
it was a monkeypatched test double. Meanwhile the decision was invisible to a peer: ``deferred``,
``deferred_root`` and the combine's ``seams`` tuple are undeclared inputs on declared impls, so
``checks/execution.py`` dropped all three and two trainers with different reduction layouts digested
identically. An unreachable layout that the record cannot distinguish from the reachable one is the
exact defect this tier exists to exclude, so it is gone rather than silently equal. The incumbent
form survives in ``runtimes/parallel.py::sharded_op_table`` and comes back here with migration step
7 -- with the bit-equality battery, and with the layout DECLARED as an input so the fold hashes it.

The router weight is held fp32 while the checkpoint is bf16
===========================================================

An exact upcast, and the one place in this tree where the held dtype is not the checkpoint's. The
router GEMM is fp32 in and fp32 out (``ops/moe/spec.py::ROUTER_DTYPE``) because the top-k boundary
is a *decision*: two logits a bf16 round apart select different experts, and a token routed to a
different expert is not a small numerical difference downstream. ``router.expert_bias`` exists iff
the routing is ``sigmoid_noaux_bias_select``; it is a SYNCED BUFFER rather than a parameter because
it influences selection only and never receives a gradient, and it is declared through
``synced_buffers()`` so that the transport's allowlist can eventually read it off the component
instead of hard-coding the name.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

import torch
from torch import nn

from ..common.vocabulary import torch_dtype
from ..schema import Mlp, Placement, SequenceContext, ShardAxis, col, expert, replicated, row
from . import _resolve, _seams
from ._slots import ResolvedOp
from .component import Component, PlacementError

#: Family policy, not an argument: every expert and shared-expert projection is held bf16.
HELD_DTYPE = "bf16"

#: The router weight and its correction bias are held fp32 -- an exact upcast of a bf16 checkpoint,
#: because the top-k boundary is a decision and a bf16 round can move it to another expert.
#:
#: THE VALUE IS THE FAMILY'S, declared at ``ops/moe/spec.py::ROUTER_DTYPE``, and this is a second
#: copy of it rather than a read of it. The reason is the one import rule this tier has: a component
#: must be CONSTRUCTIBLE without importing ``isoexec.ops`` -- that is what lets a vLLM general
#: plugin and a pre-instance cache planner build a model before a device is chosen, and it is
#: asserted in a subprocess by ``nn/tests/test_purity_cpu.py`` -- and the held dtype is needed in
#: ``_Router.__init__``, which runs at construction. Importing the declaration there would pull in
#: ``ops/moe/spec.py``'s module-level ``.._dispatch``, and with it ``core.arch``.
#:
#: A copy that is merely hoped equal is the drift this whole tier exists to remove, so the equality
#: is PINNED: ``nn/tests/test_moe_inventory_cpu.py`` reads both and refuses them apart. That is the
#: same shape the tier uses wherever a value cannot be read at the moment it is needed -- state the
#: copy, name the original, and make a test the only way the two can part.
ROUTER_DTYPE = "fp32"

#: The routings this kind admits. A second routing arrives with its own function and its own gate,
#: not with a field (``ops/moe/routing.py``).
ROUTINGS = ("softmax_renorm", "sigmoid_noaux_bias_select")

#: The routing whose selection reads a per-expert correction bias the checkpoint ships.
BIAS_ROUTING = "sigmoid_noaux_bias_select"

#: Keyword-only seams the host bindings expose, named identically to ``runtimes/parallel.py`` so a
#: reader can put the two side by side. A binding that lacks one at TP>1 is refused by name.
SEAM_ROW_PARALLEL = "row_parallel"  # moe.shared_expert: the fc2 K-reduction callable
SEAM_TP_COPY = "tp_copy"  # moe.shared_expert: the fc1 INPUT wire (identity fwd, TP sum bwd)
SEAM_N_LEAVES = "n_leaves"  # moe.expert_mlp: the leaves this rank folds (G // ETP)

#: What the EP wrappers do to the two routed stages, named on the resolution so a peer comparison
#: can see it -- the same shape ``embed.py`` records ``vocab_parallel`` in, and for the same reason.
EP_DISPATCH = "owner_a2a"  # moe.expert_mlp: tokens to their expert's owner and the rows back
EP_FOLD = "owner_fold"  # moe.combine: the owner already folded the k terms; this adds the shared one


def expert_range(num_experts: int, ep: int, ep_rank: int, *, site: str) -> tuple[int, int]:
    """The CONTIGUOUS global expert-id range ``[lo, hi)`` EP rank ``ep_rank`` owns (design 03 §2.3).

    Contiguous and equal-sized, which is what lets the dispatcher turn a global expert id into
    ``(owner rank, local index)`` with one integer division and no table.
    """
    if ep < 1 or not (0 <= ep_rank < ep):
        raise PlacementError(f"{site}: ep_rank {ep_rank} out of range for ep={ep}")
    if num_experts % ep != 0:
        raise PlacementError(f"{site}: {num_experts} experts do not divide over ep={ep}")
    per = num_experts // ep
    return ep_rank * per, (ep_rank + 1) * per


class _Router(nn.Module):
    """``router.weight`` fp32, and ``router.expert_bias`` as a synced buffer when the routing reads one."""

    def __init__(self, num_experts: int, hidden: int, *, bias: bool, device: torch.device | str) -> None:
        super().__init__()
        dtype = torch_dtype(ROUTER_DTYPE)
        self.weight = nn.Parameter(torch.empty(num_experts, hidden, dtype=dtype, device=device))
        if bias:
            # A BUFFER, not a parameter: the correction bias steers SELECTION only, so it never
            # receives a gradient, and holding it as a zero-grad parameter only invites an optimizer
            # to notice it. It still travels with the weights, which ``synced_buffers`` declares.
            self.register_buffer("expert_bias", torch.zeros(num_experts, dtype=dtype, device=device))
        else:
            self.expert_bias = None

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        """The router is replicated: every rank scores every token against every expert."""
        return {"weight": replicated()}

    def synced_buffers(self) -> Mapping[str, ShardAxis]:
        return {} if self.expert_bias is None else {"expert_bias": replicated()}


class _Expert(nn.Module):
    """One routed expert's SwiGLU pair. Whole on its owner; split by role only at ETP > 1."""

    def __init__(self, inter: int, hidden: int, device: torch.device | str) -> None:
        super().__init__()
        dtype = torch_dtype(HELD_DTYPE)
        self.gate = nn.Parameter(torch.empty(inter, hidden, dtype=dtype, device=device))
        self.up = nn.Parameter(torch.empty(inter, hidden, dtype=dtype, device=device))
        self.down = nn.Parameter(torch.empty(hidden, inter, dtype=dtype, device=device))

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        """``expert()`` for all three: the FIRST partition of an expert tensor is by expert id.

        The tensor split *inside* an expert -- ``gate``/``up`` by output row, ``down`` by the
        contracted dim -- is a second partition that only exists at ETP > 1, and it is a function of
        the ROLE, which is the parameter's own name. The sharder reads it off that name
        (``runtimes/parallel._EXPERT_ROLE_AXIS``) so that one declaration covers both degrees;
        stating a col/row axis here would say the tensor splits over the TP group even at ETP=1,
        where it does not.
        """
        return {"gate": expert(), "up": expert(), "down": expert()}


class _Shared(nn.Module):
    """The always-on shared expert: an ordinary column/row-parallel SwiGLU, plus its own sigmoid gate."""

    def __init__(self, inter: int, hidden: int, *, gated: bool, device: torch.device | str) -> None:
        super().__init__()
        dtype = torch_dtype(HELD_DTYPE)
        self.gate = nn.Parameter(torch.empty(inter, hidden, dtype=dtype, device=device))
        self.up = nn.Parameter(torch.empty(inter, hidden, dtype=dtype, device=device))
        self.down = nn.Parameter(torch.empty(hidden, inter, dtype=dtype, device=device))
        # One row of weights over the residual: sigmoid(x @ expert_gate.T) scales the shared output.
        self.expert_gate = nn.Parameter(torch.empty(1, hidden, dtype=dtype, device=device)) if gated else None

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        axes: dict[str, ShardAxis] = {"gate": col(), "up": col(), "down": row()}
        if self.expert_gate is not None:
            # Replicated, and NOT sum_over_tp: it contracts the FULL hidden width on every rank, so
            # each rank's gradient for it is already complete rather than a partial over a slice.
            axes["expert_gate"] = replicated()
        return axes


class MoE(Component):
    """A top-k mixture of experts over a packed (thd) batch.

    Parameters are registered at GLOBAL shape and GLOBAL expert count on ``device``, in the
    checkpoint vocabulary's order: ``router.weight``, then ``experts.{e}.{gate,up,down}`` for every
    ``e`` in the model, then ``shared.{gate,up,down,expert_gate}`` when the row has a shared expert.
    ``apply_placement`` is what narrows the expert set to this rank's.

    Args:
        hidden: the residual width the router scores and every expert reads.
        num_experts: the GLOBAL routed-expert count. ``apply_placement`` keeps this rank's slice.
        top_k: experts selected per token. The combine folds exactly this many terms.
        intermediate: the per-expert SwiGLU width.
        routing: ``"softmax_renorm"`` or ``"sigmoid_noaux_bias_select"``. The second reads a
            per-expert correction bias the checkpoint ships and applies ``routed_scale``.
        shared_intermediate: the always-on shared expert's width, or ``0`` for a row with none.
        shared_expert_gate: whether the shared expert carries its own sigmoid gate over the residual.
            Read only when ``shared_intermediate`` is non-zero.
        routed_scale: the checkpoint's scale on the renormalized routed probabilities.
        device: ``"meta"`` by default. Construction allocates no bytes and resolves nothing.
    """

    #: ``{slot: op id}``. ``fc1_tp_copy`` and ``shared_row_parallel`` are wires the expert BINDINGS
    #: take, not calls this module makes -- recorded here because which fc2 tree the shared expert
    #: runs, and whether the fc1 gradients are summed, are placement facts a peer comparison has to
    #: be able to see.
    SLOT_OPS = MappingProxyType(
        {
            "route_score": "moe.route_score",
            "route_select": "moe.route_mechanics",
            "expert_mlp": "moe.expert_mlp",
            "shared_expert": "moe.shared_expert",
            "combine": "moe.combine",
            "fc1_tp_copy": "collectives.tp_copy",
            "shared_row_parallel": "collectives.row_parallel",
            "sp_gather": "collectives.sp_gather",
            "sp_scatter": "collectives.sp_scatter",
        }
    )
    SLOTS = tuple(SLOT_OPS)

    def __init__(
        self,
        *,
        hidden: int,
        num_experts: int,
        top_k: int,
        intermediate: int,
        routing: str = "softmax_renorm",
        shared_intermediate: int = 0,
        shared_expert_gate: bool = True,
        routed_scale: float = 1.0,
        device: torch.device | str = "meta",
    ) -> None:
        if min(hidden, num_experts, top_k, intermediate) < 1:
            raise ValueError(
                f"MoE: hidden/num_experts/top_k/intermediate must be >= 1, "
                f"got {(hidden, num_experts, top_k, intermediate)}"
            )
        if top_k > num_experts:
            raise ValueError(f"MoE: top_k={top_k} selects more experts than the {num_experts} the row has")
        if routing not in ROUTINGS:
            raise ValueError(f"MoE: routing must be one of {ROUTINGS}, got {routing!r}")
        if shared_intermediate < 0:
            raise ValueError(f"MoE: shared_intermediate must be >= 0, got {shared_intermediate}")
        super().__init__()
        self.hidden, self.num_experts, self.top_k = hidden, num_experts, top_k
        self.intermediate, self.routing = intermediate, routing
        self.shared_intermediate = shared_intermediate
        self.shared_expert_gate = bool(shared_expert_gate) and bool(shared_intermediate)
        self.routed_scale = float(routed_scale)

        self.router = _Router(num_experts, hidden, bias=routing == BIAS_ROUTING, device=device)
        self.experts = nn.ModuleList(_Expert(intermediate, hidden, device) for _ in range(num_experts))
        self.shared = (
            _Shared(shared_intermediate, hidden, gated=self.shared_expert_gate, device=device)
            if shared_intermediate
            else None
        )

        #: This rank's contiguous global expert range, or ``None`` when it holds every expert. The
        #: packed-expert hook reads this name, so it is part of the duck-typed surface.
        self.ep_range: tuple[int, int] | None = None
        #: The free-alias hook for the stacked expert operands. ``None`` until a build path calls
        #: ``ops/moe/packed_experts.attach``; ``None`` from the hook means "stack".
        self.expert_views: Callable[[], tuple[torch.Tensor, torch.Tensor] | None] | None = None

        # The routing mechanics take the schema row (``ops/moe/routing.py``), so the component
        # carries one built from its own fields. The row is built HERE and never escapes: it is an
        # argument to the stateless routing functions, not a second copy of the configuration --
        # ``facts()`` answers from the fields, and every value below is read off one of them.
        self._spec = Mlp(
            intermediate_size=intermediate,
            num_experts=num_experts,
            top_k=top_k,
            shared_intermediate=shared_intermediate,
            routing=routing,
            routed_scale=self.routed_scale,
            shared_expert_gate=self.shared_expert_gate,
        )

    # -- declarations -----------------------------------------------------------------------------

    # ``tensor_axes`` is the base class's ``{}``: the mixture holds no parameters directly, and the
    # router, the experts and the shared expert each declare their own.

    def facts(self) -> Mapping[str, Any]:
        return {
            "kind": "moe",
            "hidden": self.hidden,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "intermediate": self.intermediate,
            "routing": self.routing,
            "routed_scale": self.routed_scale,
            "shared_intermediate": self.shared_intermediate,
            "shared_expert_gate": self.shared_expert_gate,
            "activation": self._spec.activation,
            "router_dtype": ROUTER_DTYPE,
            "held_dtype": HELD_DTYPE,
        }

    # -- placement --------------------------------------------------------------------------------

    def _place(self, placement: Placement) -> None:
        site = self.site
        self._refuse_context_parallel(placement)
        ep, ep_rank = placement.ep.size, placement.ep.rank
        etp = placement.etp.size
        # Parameters first: what this rank HOLDS is settled before any op is resolved, so a slot
        # built afterwards is built against the expert set that actually exists here. The act is
        # ``narrow_held`` below rather than three lines here because it is also owed to a mixture
        # that is never placed -- see its docstring and ``nn/inspect.py::place``.
        self.narrow_held(placement, site=site)

        # Stateless arithmetic, through the family facades. Arch selection happens HERE.
        # ``routing`` is both: sorted top-k with a softmax renormalization and sigmoid scores with a
        # no-aux bias are two SELECTION FUNCTIONS, so it chooses the mechanics, and it is a decision
        # the peer must have made the same way, so it is recorded on both stages.
        self.slots.route_score = _resolve.resolve(
            "moe.route_score", site=f"{site}.score", inputs={"routing": self.routing},
            facts={"routing": self.routing},
        )
        self.slots.route_select = _resolve.resolve(
            "moe.route_mechanics",
            site=f"{site}.mechanics",
            inputs={"routing": self.routing, "top_k": self.top_k, "routed_scale": self.routed_scale},
            facts={"routing": self.routing},
        )
        # ``act``, ``leaves`` and ``leaf_dtype`` under EXACTLY those names: they are what every
        # ``moe.expert_mlp`` impl declares (``ops/moe/moe_sm90/spec.py::_EXPERT_INPUTS``), and an
        # input a peer comparison cannot find under its declared name is not a spelling difference
        # -- the fold refuses it as a decision the composition skipped, whatever else was supplied.
        # The leaf plan is the PLACEMENT's, which is the same copy ``_install_expert_parallel``
        # divides by ``etp`` below; the expert fc2 folds the same fixed tree every other row-parallel
        # contraction does, so a second statement of it here could only ever disagree with the first.
        #
        # ``act`` is the one key a RESOLUTION may overwrite. Its value names the activation the
        # expert fc1 epilogue runs, and on an arch whose expert kernel fuses that epilogue only the
        # kernel knows what to call it (``ops/moe/moe_sm90/integration.ACT``), so the kernel states
        # it and this row's model-side name is what a reference composition records instead. See
        # ``isoexec.nn._resolve.resolve``.
        self.slots.expert_mlp = _resolve.resolve(
            "moe.expert_mlp",
            site=f"{site}.experts",
            inputs={
                "act": self._spec.activation,
                "leaves": int(placement.leaves),
                "leaf_dtype": placement.leaf_dtype,
            },
        )
        self.slots.combine = _resolve.resolve("moe.combine", site=f"{site}.combine", inputs={"top_k": self.top_k})
        if self.shared is not None:
            self.slots.shared_expert = _resolve.resolve(
                "moe.shared_expert", site=f"{site}.shared", inputs={"gated": self.shared_expert_gate}
            )
        else:
            self.slots.declare_unbound("shared_expert", "nothing does: this row has no shared expert")

        # Placement movement, from the Placement this component receives once.
        self.slots.sp_gather = _seams.sp_gather(placement, site=site)
        self.slots.sp_scatter = _seams.sp_scatter(placement, site=site)
        # ONE fc1 input-gradient wire, read by two consumers: the shared expert's fc1 and, at ETP>1,
        # the routed experts' fc1. Both read a column shard of the same gathered stream, so both owe
        # the same tree sum; an engine holds no gradients and a TP=1 rank's partial is already whole.
        wire = _seams.tp_grad_sum(placement, site=f"{site}.fc1")
        self.slots.fc1_tp_copy = wire
        tp_copy = wire.fn if wire.impl != _seams.NO_MOVEMENT else None
        self._install_shared_seams(placement, tp_copy=tp_copy)
        self._install_expert_parallel(placement, ep=ep, ep_rank=ep_rank, etp=etp, tp_copy=tp_copy)

    def _refuse_context_parallel(self, placement: Placement) -> None:
        """Refuse ``cp > 1``. This is ``runtimes/parallel.py::_refuse_context_parallel_rows``, moved
        onto the kind whose property the reason is.

        A context-parallel cut gives each rank a subset of the tokens. Attention is qualified there
        because its core gathers the full sequence back and keeps only the owned rows, so CP>1 and
        CP=1 evaluate the identical attention row (``ops/collectives/spec.py::CP_LAYOUT``). A
        mixture has no such statement: routing is a decision per token, the dispatch moves tokens
        between experts over a group that knows nothing of the CP cut, and no battery has ever run
        the combine's fold under one. So it is a refusal, in the incumbent's words, and the site
        replaces the row index -- the same information under the name the walk already has.
        """
        cp = placement.cp.size
        if cp > 1:
            raise PlacementError(
                f"{self.site}: context parallelism (cp={cp}) is admitted for dense softmax-attention "
                f"models only: this row is MoE (expert dispatch under a CP-cut token set is unqualified)"
            )

    def narrow_held(self, placement: Placement, *, site: str) -> int:
        """Narrow this mixture to the experts ``placement`` gives this rank; return how many went.

        Sets ``ep_range`` to this rank's contiguous global range (``None`` at EP=1 means "all of
        them") and unregisters the experts outside it, keeping the survivors' GLOBAL keys and
        order. After this, ``named_parameters()`` is exactly the held set -- which is what lets the
        inventory, the shard plan and the checkpoint loader agree without a second "is this mine"
        predicate anywhere. Deleting from ``_modules`` rather than rebuilding the list is what keeps
        ``experts.13`` meaning expert 13 on every rank; see the module docstring for why a re-keyed
        survivor set would fold the same terms in a different order.

        PUBLIC, and a method of its own rather than three lines of :meth:`_place`, because
        narrowing is a HOLD act and not an execution act. Which experts exist on this rank is a
        property of how the checkpoint is divided -- the same property the shard plan states as
        ``LocalSpec.ep_local`` -- while which kernels this row resolves is a property of what RUNS
        here. Qwen3.5's MTP row is the case that pulls the two apart: it is loaded, sharded and
        synced and neither host executes it (``unexecuted.py``), so
        :func:`~isoexec.nn.inspect.place` narrows it through this method and places nothing under
        it. Nothing here resolves an op, claims a site or fills a slot, which is what makes that
        call legitimate on a component that placement never reached -- and is why ``site`` is an
        argument rather than a read of ``self.site``: it names this row in a refusal at a moment
        when the component has no site of its own. Calling it twice with one placement re-derives
        the same range over the survivors and removes nothing further.
        """
        ep, ep_rank = placement.ep.size, placement.ep.rank
        self.ep_range = None if ep == 1 else expert_range(self.num_experts, ep, ep_rank, site=site)
        if self.ep_range is None:
            return 0
        lo, hi = self.ep_range
        removed = 0
        for key in list(self.experts._modules):
            if not lo <= int(key) < hi:
                del self.experts._modules[key]
                removed += 1
        return removed

    def _install_shared_seams(self, placement: Placement, *, tp_copy) -> None:
        """The two wires the shared-expert binding takes at TP>1, and why neither exists at TP=1.

        At TP=1 the shared expert's own kernel owns its whole fc2 contraction and its fc1 input
        gradient is already complete, so there is nothing to hand it -- the slots stay
        :class:`~isoexec.nn._slots.Unbound` with that sentence, which is a statement rather than an
        absence. At TP>1 the fc2 K is split across the group, so the reduction is the placement's
        fixed leaf tree, and the fc1 reads a column shard, so its per-rank partial input gradient
        needs the tree sum. The gate GEMM contracts the full hidden width on every rank, which is
        why only the fc1 is wired.
        """
        if self.shared is None:
            self.slots.declare_unbound("shared_row_parallel", "nothing does: this row has no shared expert")
            return
        if placement.tp.size == 1:
            self.slots.declare_unbound(
                "shared_row_parallel",
                "nothing does: at tp=1 the shared expert's own kernel owns its whole fc2 contraction",
            )
            return
        # ``inside_sp_gather``: the shared expert reads the stream ``sp_gather`` already restored,
        # and ``sp_scatter`` returns the joined result to this rank's chunk once, after the combine.
        # Its fc2 tree must therefore return the FULL stream, not a reduce-scattered slice -- the
        # same line ``tp_grad_sum`` draws for its fc1 wire, and the one the incumbent draws by
        # handing this site the plain ``make_row_parallel`` even at ``sp=True``.
        rp = _seams.row_parallel(placement, site=f"{self.site}.shared", inside_sp_gather=True)
        self.slots.shared_row_parallel = rp
        seams: dict[str, Any] = {SEAM_ROW_PARALLEL: rp.fn}
        if tp_copy is not None:
            seams[SEAM_TP_COPY] = tp_copy
        self.slots.shared_expert = _seams.bind_seam(
            self.slots.resolved()["shared_expert"], site=f"{self.site}.shared", **seams
        )

    def _install_expert_parallel(self, placement: Placement, *, ep: int, ep_rank: int, etp: int, tp_copy) -> None:
        """Wrap ``expert_mlp`` and ``combine`` with the EP / ETP movement this placement asks for.

        ``Placement`` refuses ``ep > 1`` together with ``etp > 1``, so these two branches are
        mutually exclusive by construction and the order below is a reading order, not a precedence.

        NEITHER WRAPPER INVENTS AN IMPL ID. Both preserve the one the resolution read off what was
        selected and record the movement as an input, which is the doctrine :class:`~isoexec.nn.embed.Embedding`
        already follows for the vocab-parallel gather-and-select: the arithmetic is unchanged at
        every degree, and what differs is where the bytes went.

        This file used to have two doctrines. ``expert_mlp`` derived an id by concatenation
        (``f"{base.impl}_ep_owner_a2a"``) and ``combine`` spelled a LITERAL,
        ``"pik_leaf_tree_ep_owner_fold"``, whatever it had wrapped. On a non-accelerator host the
        base is the reference's ``ref.k_order_combine``, so the rewritten record became
        ``(moe.combine, pik_leaf_tree_ep_owner_fold, ops.reference)`` -- and that pair IS declared,
        with twin class ``moe.combine.korder_fp32``, so ``checks/execution._declared`` handed a
        plain-torch fold the SM90 kernel's twin class and the two digested byte-equal. A CPU trainer
        at EP=2 would have handshaken clean against an SM90 engine.

        Deriving the id from the base would have fixed that one record and kept the defect's shape:
        an impl id assembled by string concatenation is a name this tier invented, and the whole
        resolver tier is built on ids being READ OFF what was selected. So both stages keep theirs.
        Nothing is lost by it -- ``ops/moe/moe_sm90/spec.py`` puts ``cuda_wgmma_v1`` and
        ``cuda_wgmma_v1_ep_owner_a2a`` in ONE twin class, and ``pik_leaf_tree`` and
        ``pik_leaf_tree_ep_owner_fold`` in another, which is the declaration saying in as many words
        that the EP form computes the base's bits; an id that needs a twin class to say it is the
        same as its sibling is an id that should not have been minted. ``ep`` is recorded and is not
        hashed against a declared impl, which is that same statement read from the other side: the
        combine folds a token's k terms in ascending GLOBAL expert id (``ops/moe/spec.py::COMBINE_ORDER``)
        precisely so an EP split cannot reorder the sum. The reference keeps its own undeclared id,
        stays a class of one, and can never compare equal to the kernel it is a reference for.
        """
        if etp > 1:
            from ..ops.moe.expert_parallel import expert_reduce

            base = self.slots.resolved()["expert_mlp"]
            # The GLOBAL leaf count, read back off the resolution that recorded it rather than off
            # the placement a second time: the two are the same value by construction, and reading
            # the record is what keeps them that way. A rank owns whole leaves, so etp must divide it.
            fc2_leaves = int(base.inputs["leaves"])
            if etp > fc2_leaves or fc2_leaves % etp:
                raise PlacementError(
                    f"{self.site}: expert fc2 leaves {fc2_leaves} not divisible by etp={etp} (every rank "
                    f"owns whole leaves of the fixed tree)"
                )
            n_leaves = fc2_leaves // etp
            inner = _seams.bind_seam(base, site=f"{self.site}.experts", **{SEAM_N_LEAVES: n_leaves})
            fn = expert_reduce(inner.fn, etp=etp, group=placement.etp.group, tp_copy=tp_copy)
            self.slots.expert_mlp = ResolvedOp(
                base.op,
                base.impl,
                base.version,
                base.provider,
                {**inner.inputs, "etp": etp, "fc2_leaves_local": n_leaves},
                fn,
            )
        if ep > 1:
            from ..ops.moe.expert_parallel import ep_combine, expert_dispatch

            base, combine = self.slots.resolved()["expert_mlp"], self.slots.resolved()["combine"]
            fn = expert_dispatch(
                base.fn,
                ep=ep,
                ep_rank=ep_rank,
                ep_group=placement.ep.group,
                combine=combine.fn,
                placement=placement,
            )
            self.slots.expert_mlp = ResolvedOp(
                base.op,
                base.impl,
                base.version,
                base.provider,
                {**base.inputs, "ep": ep, "ep_movement": EP_DISPATCH, "dispatch_shard": placement.tp.size},
                fn,
            )
            # The returned rows are already folded, so the combine's remaining job is the shared add.
            self.slots.combine = ResolvedOp(
                combine.op,
                combine.impl,
                combine.version,
                combine.provider,
                {**combine.inputs, "ep": ep, "ep_movement": EP_FOLD},
                ep_combine(combine.fn, ep=ep),
            )

    # -- the packed-expert hook (duck-typed; see ops/moe/moe_sm90/packed_experts.py) ---------------

    def held_experts(self) -> list[nn.Module]:
        """This rank's experts in ascending GLOBAL expert order -- the combine's fold order."""
        return list(self.experts)

    def expert_weight_views(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(gate_up[E, 2I, H], down[E, H, I])`` over the held experts. One call, one alias check."""
        packed = self.expert_views() if self.expert_views is not None else None
        if packed is not None:
            return packed
        held = self.held_experts()
        return (
            torch.stack([torch.cat([e.gate, e.up], dim=0) for e in held], dim=0),
            torch.stack([e.down for e in held], dim=0),
        )

    def gate_up_view(self) -> torch.Tensor:
        return self.expert_weight_views()[0]

    def down_view(self) -> torch.Tensor:
        return self.expert_weight_views()[1]

    # -- forward ----------------------------------------------------------------------------------

    def forward(
        self, x: torch.Tensor, seq: SequenceContext, aux: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        del seq  # a mixture reads no sequence geometry: every stage is per token
        # Gather the replicated router/shared inputs; scatter outputs with matching gradient ownership.
        x = self.slots.sp_gather(x)
        scores = self.slots.route_score(x, self.router.weight)
        want = aux is not None
        if self.routing == BIAS_ROUTING:
            routing = self.slots.route_select(scores, self._spec, want, expert_bias=self.router.expert_bias)
        else:
            routing = self.slots.route_select(scores, self._spec, want)
        if want and routing.scores_full is not None:
            name = f"{self.require_placed('forward')}.router.scores_full"
            if name in aux:
                raise KeyError(f"aux entry {name!r} added twice in one forward")
            aux[name] = routing.scores_full
        gate_up, down = self.expert_weight_views()
        routed = self.slots.expert_mlp(x, routing, gate_up, down)
        shared = None
        if self.shared is not None:
            s = self.shared
            shared = self.slots.shared_expert(x, s.gate, s.up, s.down, s.expert_gate)
        if routed.layout == "combined_local":
            if shared is not None and not isinstance(shared, torch.Tensor):
                raise TypeError(f"{self.site}: the combined_local layout needs a full shared Tensor or None")
            local_shared = None if shared is None else self.slots.sp_scatter(shared)
            combined = self.slots.combine(routed, local_shared)
            # ONE post-condition, stated once for both branches: a mixture hands back storage its
            # CALLER owns. The block's residual join adds into the returned tensor in place, and an
            # autograd output that aliases its input may not be written to. Every other exit
            # allocates on the way out -- the scatter copies a slice, the combine sums k terms into
            # a fresh accumulator -- and this is the one that does not: with no shared term to add,
            # the EP combine has nothing to compute and returns the dispatcher's own rows.
            return combined.clone() if shared is None else combined
        return self.slots.sp_scatter(self.slots.combine(routed, shared))

    def extra_repr(self) -> str:
        return (
            f"hidden={self.hidden}, num_experts={self.num_experts}, top_k={self.top_k}, "
            f"intermediate={self.intermediate}, routing={self.routing!r}, "
            f"shared_intermediate={self.shared_intermediate}, shared_expert_gate={self.shared_expert_gate}"
        )


__all__ = ["BIAS_ROUTING", "HELD_DTYPE", "ROUTER_DTYPE", "ROUTINGS", "MoE", "expert_range"]
