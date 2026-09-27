"""What every ``isoexec.nn`` component is, and the one moment placement reaches it.

A component is an ``nn.Module`` that declares four things about itself and fills a closed set of op
slots when it is placed:

``tensor_axes()``   the ``ShardAxis`` of each parameter it registers -- what the inspection walk
                    reads. ``{}`` for a component that composes others and holds nothing itself.
``state_specs()``   the engine-side cache the kind needs, so a host can size it before a model
                    exists. A component reproduces what ``schema/state.py`` declares and invents
                    nothing.
``facts()``         the effective-configuration record the runtime config hash reads.
``apply_placement`` the ONE resolution point. Construction registers parameters at GLOBAL shape on
                    meta and touches no device; everything that is a function of the placement, the
                    arch or the side happens here, once.

Why one resolution point rather than a table handed to the constructor: threading a host-specific
object through every ``model.py`` means a model can only be built by the host that owns the right
table, and it forces kernel imports at meta build -- which is exactly what pre-instance cache
planning and the vLLM plugin path cannot pay. See ``docs/nn-component-api.md`` section 8.

Parameter STORAGE localization is not here. It stays generic in the sharder, because the shard plan
must also be computable for a destination side that has no model at all. What the component owns is
ACTIVATION geometry, which the sharder cannot compute because it is a function of the kind's own
head counts and the side's below-units policy together.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..ops.table import OpTable

from torch import nn

from ..schema import Placement, ShardAxis, StateSpec
from ._seams import Seams
from ._slots import OpSlots


class PlacementError(ValueError):
    """A placement a component refuses, or a component asked to run before it was placed."""


class Component(nn.Module):
    """Base component: operation slots, site identity and placement protocol.

    Numerical configuration is fixed at placement. Changing constructor settings
    such as epsilon or gamma convention requires rebuilding and revalidating the
    model. Slot finalization prevents binding replacement; it does not intercept
    arbitrary Python attribute assignment or mutate PyTorch's parameter lifecycle.
    """

    #: ``{slot: op id}``. ``SLOTS`` -- the closed set a reader addresses -- is its keys.
    SLOT_OPS: Mapping[str, str] = MappingProxyType({})
    SLOTS: tuple[str, ...] = ()

    #: The CONTEXT-PARALLEL form this kind states, or ``None`` for a kind that states none.
    #:
    #: THE DEFAULT IS FAIL-CLOSED, AND THAT IS THE POINT. A CP cut gives each rank a SUBSET of the
    #: tokens, so a kind that does not gather them back computes something else -- with the same op
    #: ids, impl ids and inputs as a cp=1 peer, because none of those is a function of which tokens
    #: this rank holds. The execution digest FOLDS EQUAL across the two, so the handshake passes
    #: while the bits differ. The tier refuses the PLACEMENT instead, by name.
    #:
    #: A form here is a statement, not a waiver, and it takes one of two shapes. ``Attention``
    #: installs a real SEAM (``collectives.cp_gather`` in front of its core), so a cp=2 site
    #: resolves an op a cp=1 site does not. The TOKEN-WISE kinds state that every op they run is a
    #: function of ONE token's row, so they build no seam because there is nothing for one to
    #: carry. A kind that states neither still refuses -- the same admission
    #: ``runtimes/parallel.py::_refuse_component_context_parallel`` states over the tree.
    #:
    #: cp=4 is refused in three places, because only degree 2 was gated: ``Placement`` refuses the
    #: size, ``cp_gather._cp_axis`` refuses it again before any collective, and
    #: ``ops/collectives/spec.py`` declares the impl at ``OneOf(2)``.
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

        ``{}`` by default, the true and complete statement for a component that composes others and
        registers nothing of its own. It is safe because ``inspect.declared_axes`` compares this mapping
        against the parameters the module actually registered and refuses in BOTH directions, so a
        component that holds a tensor and inherits the default is refused by name rather than planned as
        whole-on-every-rank. That cross-check is what :meth:`facts` has no equivalent of, which is why that
        one stays abstract.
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

        ABSTRACT on purpose, where :meth:`tensor_axes` defaults to ``{}``. NOTHING can check that this
        record names every value that changes the numbers -- there is no second copy of ``eps``, of a norm
        convention or of a routing mode to compare it with -- so a default here would let a component whose
        author never considered the question contribute nothing but its class name to model identity. Two
        peers built from different configurations would hash EQUAL, pass the handshake, and disagree at
        step 300 about a number neither side can trace. A composite with no configuration of its own says
        so in one line, and says it on purpose.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.facts(): state the effective configuration this component "
            f"contributes to model identity -- its kind, and every constructor value that changes "
            f"the numbers it computes. Nothing cross-checks this record, so an omission here is a "
            f"config difference two peers cannot see."
        )

    # -- placement --------------------------------------------------------------------------------

    def apply_placement(self, placement: Placement, *, site: str, op_table: OpTable | None = None) -> None:
        """Resolve this component for ``placement``, under the FQN ``site``.

        Called once, by the one tree walk the sharder performs anyway, with ``site`` taken from
        ``named_modules()``. In order: refuse re-entry; record the site and the placement; derive ACTIVATION
        geometry (never parameter geometry); construct the placement seams (:attr:`seams`); resolve the
        stateless ops through the family facades -- which is where arch selection happens; and leave the
        engine-side state slots :class:`~isoexec.nn._slots.Unbound` for the adapter's ``attach_core``.
        """
        if self.placement is not None:
            raise PlacementError(
                f"{self.site}: apply_placement already ran for this component. The transform is applied "
                f"ONCE, to the meta model; a second placement would resolve over already-derived "
                f"activation geometry and silently halve it again."
            )
        if not site:
            raise PlacementError(f"{type(self).__name__}.apply_placement needs a non-empty site (a named_modules path)")
        if op_table is None:
            from ..ops.table import OpTable

            op_table = OpTable()
        self._op_table = op_table
        self.site = site
        self.placement = placement
        self.slots.site = site
        self._refuse_unstated_context_parallel(placement)
        self._place(placement)

    def bind_op(self, op: str, *, site: str | None = None, inputs=None, convention=None, facts=None):
        """Resolve a component operation using this build's implementation table.

        Component subclasses call this during placement. Runtime adapters may use
        it to finish resource-dependent bindings before execution validation.
        """
        own_site = self.require_placed("bind_op")
        return self._op_table.bind(
            op, site=own_site if site is None else site, inputs=inputs, convention=convention, facts=facts
        )

    def _refuse_unstated_context_parallel(self, placement: Placement) -> None:
        """Refuse ``cp > 1`` for a kind that states no context-parallel form. See :attr:`CONTEXT_PARALLEL`.

        Here and not in each kind's ``_place`` because the failure it prevents is a SILENCE, and a rule
        every kind has to remember is the silence one kind forgets. ``GDN`` and ``MoE`` each did remember;
        dense softmax attention -- the kind the incumbent actually qualifies CP for -- did not, which is how
        a dense model reached a cp=2 placement that resolved byte-identically to cp=1. Attention states its
        form now; the default stays the closed one so the next kind fails closed rather than silently.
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

        The second of the three fill paths of ``docs/nn-component-api.md`` section 1 (:attr:`slots` takes
        what the adapter attaches, ``bind_op`` uses this build's OpTable for stateless arithmetic).
        A property over the placement :meth:`apply_placement` recorded rather than an argument threaded through ``_place``, so
        the two values every seam is built from are stated once, where they were recorded; a component that
        wants one part's seams narrows it (``self.seams.at("fc1")``).
        """
        if self.placement is None:
            raise PlacementError(
                f"{type(self).__name__}.seams: apply_placement has not run, so there is no Placement to "
                f"build placement movement from"
            )
        return Seams(self.placement, self.require_placed("seams"), self._op_table)

    def require_placed(self, what: str) -> str:
        """The site, or a refusal naming what was attempted before placement."""
        if self.site is None:
            raise PlacementError(f"{type(self).__name__}.{what}: apply_placement has not run on this component")
        return self.site


__all__ = ["Component", "PlacementError"]
