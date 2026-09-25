"""What every ``isoexec.nn`` component is, and the one moment placement reaches it.

A component is an ``nn.Module`` that declares four things about itself and fills a closed set of op
slots when it is placed:

``tensor_axes()``   the ``ShardAxis`` of each parameter it registers -- what the inspection walk
                    reads, replacing the per-kind folds of ``common/vocabulary.py``. ``{}`` for a
                    component that composes others and holds nothing itself.
``state_specs()``   the engine-side cache the kind needs, so a host can size it before a model
                    exists. State semantics belong to the state refactor; a component reproduces
                    what ``common/state.py`` declares and invents nothing.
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
from ._slots import OpSlots


class PlacementError(ValueError):
    """A placement a component refuses, or a component asked to run before it was placed."""


class Component(nn.Module):
    """Base of every ``isoexec.nn`` component: the slot set, the site, and the placement protocol."""

    #: ``{slot: op id}``. ``SLOTS`` -- the closed set a reader addresses -- is its keys.
    SLOT_OPS: Mapping[str, str] = MappingProxyType({})
    SLOTS: tuple[str, ...] = ()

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
        (never parameter geometry); construct the placement seams; resolve the stateless ops through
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
        self._place(placement)

    def _place(self, placement: Placement) -> None:
        """Derive geometry and fill the slots. Subclasses implement; ``apply_placement`` calls."""
        raise NotImplementedError(f"{type(self).__name__}._place()")

    @property
    def placed(self) -> bool:
        return self.placement is not None

    def require_placed(self, what: str) -> str:
        """The site, or a refusal naming what was attempted before placement."""
        if self.site is None:
            raise PlacementError(f"{type(self).__name__}.{what}: apply_placement has not run on this component")
        return self.site


__all__ = ["Component", "PlacementError"]
