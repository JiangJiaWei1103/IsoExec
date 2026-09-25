"""What every ``isoexec.nn`` component is, and the one moment placement reaches it.

A component is an ``nn.Module`` that declares four things about itself and fills a closed set of op
slots when it is placed:

``tensor_axes()``   the ``ShardAxis`` of each parameter it registers -- what the inspection walk
                    reads, replacing the per-kind folds of ``schema/vocabulary.py``. ``{}`` for a
                    component that composes others and holds nothing itself.
``state_specs()``   the engine-side cache the kind needs, so a host can size it before a model
                    exists. State semantics belong to the state refactor; a component reproduces
                    what ``schema/state.py`` declares and invents nothing.
``facts()``         the effective-configuration record the runtime config hash reads.
``apply_placement`` the ONE resolution point. Construction registers parameters at GLOBAL shape on
                    meta and touches no device; everything that is a function of the placement, the
                    arch or the side happens here, once.

Why one resolution point rather than a table handed to the constructor: threading a host-specific
object through every ``model.py`` means a model can only be built by the host that owns the right
table, and it forces kernel imports at meta build -- which is exactly what pre-instance cache
planning and the vLLM plugin path cannot pay. See ``docs/nn-component-api.md`` section 8.

Parameter STORAGE localization is not here. It stays generic in the sharder, because the shard plan
must also be computable for a destination side that has no model at all; two copies of that
arithmetic is the drift this design exists to remove. What the component owns is ACTIVATION
geometry, which the sharder cannot compute because it is a function of the kind's own head counts
and the side's below-units policy together.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from torch import nn

from ..schema import Placement, ShardAxis, StateSpec
from ._seams import Seams
from ._slots import OpSlots


class PlacementError(ValueError):
    """A placement a component refuses, or a component asked to run before it was placed."""


class Component(nn.Module):
    """Base of every ``isoexec.nn`` component: the slot set, the site, and the placement protocol."""

    #: ``{slot: op id}``. ``SLOTS`` -- the closed set a reader addresses -- is its keys.
    SLOT_OPS: Mapping[str, str] = MappingProxyType({})
    SLOTS: tuple[str, ...] = ()

    #: The CONTEXT-PARALLEL form this kind states, or ``None`` for a kind that states none.
    #:
    #: THE DEFAULT IS THE POINT, AND IT IS FAIL-CLOSED. A context-parallel cut gives each rank a
    #: SUBSET of the tokens, so a kind that does not gather them back computes something else --
    #: and computes it with the same op ids, the same impl ids and the same inputs as a cp=1 peer,
    #: because every one of those is a function of the weights and the arch and none is a function
    #: of which tokens this rank holds. The execution digest therefore FOLDS EQUAL across the two.
    #: A model placed at ``cp=2`` on this tier used to succeed for exactly that reason: nothing here
    #: read ``placement.cp``, no seam gathered anything, and the handshake passed against a
    #: non-CP peer while the bits differed. That is the failure this system exists to refuse, so
    #: the tier refuses the PLACEMENT instead, by name, and a kind that grows a real CP form says so
    #: here.
    #:
    #: TWO SHAPES OF FORM ARE STATED IN THIS TIER, and both are a statement rather than a waiver.
    #: ``Attention`` installs a real SEAM -- ``collectives.cp_gather`` in front of its core, which
    #: gathers every rank's tokens, runs the unmodified core over the whole sequence and keeps this
    #: rank's rows -- so a cp=2 site resolves an op a cp=1 site does not. The TOKEN-WISE kinds
    #: (``MLP``, ``RMSNorm``, ``Embedding``, ``LMHead``, ``DecoderBlock``) state instead that every
    #: op they run is a function of ONE token's row, so a cut that changes which rows this rank
    #: holds changes nothing about what it computes for them; those kinds build no seam because
    #: there is nothing for one to carry. ``GDN``, ``MoE`` and ``LatentAttention`` state none, each
    #: for its own arithmetic, so a model holding one of those rows still refuses -- which is the
    #: same admission ``runtimes/parallel.py::_refuse_component_context_parallel`` states over the
    #: tree, and the same one the incumbent's ``_refuse_context_parallel_rows`` states over a config.
    #:
    #: ``checks/topology.py``'s cp=2 trainer rows are therefore this tier's shapes too, and the
    #: reconciliation this note used to ask for is done: T06 (cp=2 alone), C7 (PP=2 x CP=2), C6
    #: (TP=2 + SP x CP=2) are ADMITTED and composite C8 is QUALIFYING, and each of them now names a
    #: composition this tier can actually build. cp=4 remains refused in three places, because only
    #: degree 2 was gated: ``Placement`` refuses the size, ``cp_gather._cp_axis`` refuses it again
    #: before any collective, and ``ops/collectives/spec.py`` declares the impl at ``OneOf(2)``.
    CONTEXT_PARALLEL: str | None = None

    #: Why THIS kind has no context-parallel form, when the reason is the kind's own arithmetic
    #: rather than "this tier has not implemented one". Appended to the refusal.
    NO_CONTEXT_PARALLEL: str = ""

    def __init__(self, *, slot_ops: Mapping[str, str] | None = None) -> None:
        super().__init__()
        ops = dict(self.SLOT_OPS if slot_ops is None else slot_ops)
        self.slots = OpSlots(ops, site=f"<unplaced {type(self).__name__}>")
        self.site: str | None = None
        self.placement: Placement | None = None

    # -- declarations -----------------------------------------------------------------------------

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        """``{parameter name: ShardAxis}`` for every parameter this module registers DIRECTLY.

        ``{}`` by default, which is the true and complete statement for a component that composes
        others and registers nothing of its own -- a decoder row, a mixture. Each child declares its
        own tensors, so a child pruned at placement takes its declaration with it instead of having
        to be removed from a second list.

        The default is safe because it is not the only witness. ``inspect.declared_axes`` compares
        this mapping against the parameters the module actually registered and refuses in BOTH
        directions, so a component that holds a tensor and inherits this default is refused by name
        rather than planned as whole-on-every-rank. That cross-check is what makes an empty
        declaration a statement rather than a silence -- and it is exactly what :meth:`facts` has
        no equivalent of, which is why that one stays abstract.
        """
        return {}

    def state_specs(self) -> tuple[StateSpec, ...]:
        """The engine-side caches this kind declares; ``()`` for a stateless kind."""
        return ()

    def synced_buffers(self) -> Mapping[str, ShardAxis]:
        """Buffers that travel with the weights, if any.

        A buffer NOT declared here is local scratch -- the packed-projection alias is the shipped
        case -- and the inventory leaves it out rather than refusing it, because a buffer that no one
        syncs has no logical name to collide with.
        """
        return {}

    def facts(self) -> Mapping[str, Any]:
        """The effective configuration of this component, as the config hash reads it.

        ABSTRACT on purpose, where :meth:`tensor_axes` above defaults to ``{}``. The asymmetry is
        not taste, it is what each declaration can be checked against. An empty ``tensor_axes`` is
        compared with the parameters the module registered, so it cannot lie without being refused.
        NOTHING anywhere can check that this record names every value that changes the numbers:
        there is no second copy of ``eps``, of a norm convention or of a routing mode to compare it
        with, which is the whole reason those values live on their owner in this tier.

        So a default here -- ``{}`` or ``{"kind": type(self).__name__}`` alike -- would let a
        component whose author never considered the question contribute nothing but its class name
        to model identity, silently. Two peers built from different configurations would then hash
        EQUAL, pass the handshake, and disagree at step 300 about a number neither side can trace;
        that is the failure this system exists to refuse, and it is worth one deliberate method per
        component to keep it impossible. A composite with no configuration of its own says so in
        one line, and says it on purpose.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.facts(): state the effective configuration this component "
            f"contributes to model identity -- its kind, and every constructor value that changes "
            f"the numbers it computes. Nothing cross-checks this record, so an omission here is a "
            f"config difference two peers cannot see."
        )

    # -- placement --------------------------------------------------------------------------------

    def apply_placement(self, placement: Placement, *, site: str) -> None:
        """Resolve this component for ``placement``, under the FQN ``site``.

        Called once, by the one tree walk the sharder performs anyway, with ``site`` taken from
        ``named_modules()``. ``ns`` is not a constructor argument in this tier because it was doing
        two jobs: the FQN prefix is PyTorch's and the site string is this walk's. Nothing executes
        before placement, so nothing else needs it.

        In order: refuse re-entry; record the site and the placement; derive ACTIVATION geometry
        (never parameter geometry); construct the placement seams (:attr:`seams`, from the placement
        this method just recorded); resolve the stateless ops through
        the family facades -- which is where arch selection happens; and leave the engine-side state
        slots :class:`~isoexec.nn._slots.Unbound` for the adapter's ``attach_core``.
        """
        if self.placement is not None:
            raise PlacementError(
                f"{self.site}: apply_placement already ran for this component. The transform is applied "
                f"ONCE, to the meta model; a second placement would resolve over already-derived "
                f"activation geometry and silently halve it again."
            )
        if not site:
            raise PlacementError(f"{type(self).__name__}.apply_placement needs a non-empty site (a named_modules path)")
        self.site = site
        self.placement = placement
        self.slots.site = site
        self._refuse_unstated_context_parallel(placement)
        self._place(placement)

    def _refuse_unstated_context_parallel(self, placement: Placement) -> None:
        """Refuse ``cp > 1`` for a kind that states no context-parallel form. See :attr:`CONTEXT_PARALLEL`.

        Here and not in each kind's ``_place`` because the failure it prevents is a SILENCE, and a
        rule every kind has to remember is the silence one kind forgets. Two kinds did remember --
        ``GDN`` and ``MoE`` each refused with a sentence about its own arithmetic -- and the kind
        the incumbent actually qualifies CP for, dense softmax attention, did not, which is how a
        dense model reached a cp=2 placement that resolved byte-identically to cp=1. Attention has
        its seam now and states it; what this still refuses is every kind that does not, and the
        default stays the closed one so the next kind fails closed rather than silently.
        """
        cp = placement.cp.size
        if cp > 1 and self.CONTEXT_PARALLEL is None:
            note = f" ({self.NO_CONTEXT_PARALLEL})" if self.NO_CONTEXT_PARALLEL else ""
            raise PlacementError(
                f"{self.site}: context parallelism (cp={cp}) is implemented on this tier for dense "
                f"softmax-attention rows only, and {type(self).__name__} states no context-parallel "
                f"form{note}. A CP cut gives this rank "
                f"a SUBSET of the tokens; nothing here gathers them back, and the composition a rank would "
                f"record is byte-identical to a cp=1 peer's -- so the handshake would pass while the bits "
                f"differed. Place this model with cp=1, or state the form on the kind (Component.CONTEXT_PARALLEL)."
            )

    def _place(self, placement: Placement) -> None:
        """Derive geometry and fill the slots. Subclasses implement; ``apply_placement`` calls."""
        raise NotImplementedError(f"{type(self).__name__}._place()")

    @property
    def placed(self) -> bool:
        return self.placement is not None

    @property
    def seams(self) -> Seams:
        """The placement movement available at this component's site.

        The second of the three fill paths of ``docs/nn-component-api.md`` section 1, reached the
        same way the first two are: :attr:`slots` takes what the adapter attaches, ``nn.resolve``
        answers for stateless arithmetic, and this answers for everything that is a function of the
        ``Placement``. It is a property over the placement :meth:`apply_placement` recorded rather
        than an argument threaded through ``_place``, so the two values every seam is built from --
        the placement and the site -- are stated once, where they were recorded, and a component
        that wants one part's seams under their own name narrows it (``self.seams.at("fc1")``).

        Available only once placed, because there is nothing to build one from before: a seam is a
        function of a ``Placement``, which is the sentence ``_seams.py`` opens with.
        """
        if self.placement is None:
            raise PlacementError(
                f"{type(self).__name__}.seams: apply_placement has not run, so there is no Placement to "
                f"build placement movement from"
            )
        return Seams(self.placement, self.require_placed("seams"))

    def require_placed(self, what: str) -> str:
        """The site, or a refusal naming what was attempted before placement."""
        if self.site is None:
            raise PlacementError(f"{type(self).__name__}.{what}: apply_placement has not run on this component")
        return self.site


__all__ = ["Component", "PlacementError"]
