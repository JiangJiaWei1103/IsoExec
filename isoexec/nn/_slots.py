"""Per-instance op slots: the callables a component executes, and where each one came from.

A component does not hold an ``OpTable``. It holds a closed, attribute-addressed set of SLOTS, one
per callable its ``forward`` invokes, and each slot records the resolution that filled it rather
than only the callable. That difference is the whole point of this module:

* the record lives ON the object that executes, so there is nothing for a process-global table of
  resolved callables to drift from -- the digest reads the module that runs;
* a slot filled by assigning a bare callable is recorded with ``provider="test"``, so a substituted
  op is VISIBLE in the identity report and can never quietly become a production fallback;
* a slot that nothing has filled holds :class:`Unbound`, which is a callable that RAISES naming the
  site, the slot and the verb that fills it. It is never ``None``, because a ``None`` mid-forward
  reports itself as ``'NoneType' object is not callable`` from inside the arithmetic instead of as
  the installation mistake it is.

``ResolvedOp.inputs`` carries the CALLER-SUPPLIED values the callable was actually built with --
``tp``, ``side``, ``convention``, ``rotary_dim`` -- and nothing else. Kernel-fixed properties
(``num_splits``, ``kv_dtype``, the all-gather's concatenation order) are implied by
``(impl, version)`` and are written once in the family's ``spec.py``; repeating them here would be a
second copy of a value, which is the drift commit ``4198611`` records. The values are passed to the
factory and recorded from the same expression, so the recorded value and the built one cannot part.

WHAT THE PEER COMPARISON ACTUALLY READS is narrower than ``inputs``, and saying otherwise was
itself a false statement this record exists to prevent. ``checks/execution.py::_digested_inputs``
hashes the keys the SELECTED IMPL DECLARES and drops every other key a site supplied; only a record
whose ``(op, impl)`` pair the registry declares nothing for is hashed whole
(``_undeclared_inputs``), which is how a reference impl stays a class of one. So an input key is
one of three things, and a component author owes the reader which:

* DECLARED by the impl -- ``leaves``, ``leaf_dtype``, ``convention``, ``act``. Hashed. A decision
  the peer must have made the same way, and a record that omits one refuses as ``MissingInput``.
* MODEL CONFIGURATION -- ``top_k``, ``routing``, ``routed_scale``, ``gated``. Not hashed here and
  compared by ``checks/config.py`` instead, because it is not a decision a composition made but the
  model both sides agreed to run. It is recorded because the record of a resolution says what the
  callable was BUILT with, and that is what it was built with.
* a placement COORDINATE the implementation is PROVEN independent of -- ``tp``, ``etp``, ``ep``,
  ``side``, ``rank``, and which seams were handed in. Not hashed, and that is the proof speaking:
  the fixed leaf tree's result is a function of ``leaves`` and ``leaf_dtype`` and not of how many
  ranks own them, which is exactly what lets a TP=1 trainer compare equal to a TP=8 engine, and the
  combine folds in ascending GLOBAL expert id so that an EP split cannot reorder a token's sum.

There is no fourth category. A value that changes the arithmetic is either declared by the impl it
changes, or it is a difference two peers cannot see -- so ``nn`` builds no composition that records
one, and ``nn/tests/test_accelerator_resolution_cpu.py`` walks a placed tree and refuses any key
that is in none of the three. See ``moe.py``'s note on the owner combine for the layout that was
removed rather than left silently equal.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

#: The provider recorded for a slot filled by assigning a bare callable.
TEST_PROVIDER = "test"


class SlotError(AttributeError):
    """A write this slot set refuses: a name outside the declared set, or a value for another op."""


class UnfilledSlotError(RuntimeError):
    """A slot was called before anything filled it."""


@dataclass(frozen=True)
class Unbound:
    """The value of every slot until something fills it: a callable that refuses, by name.

    ``fill_verb`` is the verb a reader has to perform, not a description of the failure --
    ``apply_placement`` for a stateless op or a placement seam, ``attach_core`` for the engine-side
    state slots an adapter injects, or a sentence naming why this configuration leaves the slot
    empty for good (a row with no output gate has nothing to fill ``gate`` with).
    """

    site: str
    slot: str
    fill_verb: str

    def __call__(self, *args: Any, **kwargs: Any):
        raise UnfilledSlotError(f"{self.site}.{self.slot}: nothing has filled this slot; {self.fill_verb}")


@dataclass(frozen=True)
class ResolvedOp:
    """One filled slot: which op it is, which implementation, from where, built with what.

    ``version`` is ``None`` when the provider declares none. The plain-torch references in
    ``ops/reference.py`` carry no version, and recording a fabricated ``1`` for them would make a
    reference compare EQUAL to a peer's real v1 kernel -- the one comparison this record exists to
    make fail. A consumer that requires a version refuses ``None``; it cannot be fooled by it.

    ``owns`` is ``{op id: impl id}`` for every op this one callable computes, its own included, and
    it is empty for the ordinary op that computes only itself: the GDN scan folds the q/k l2 norm
    and the gate in kernel, the fused q/k-norm-plus-rope kernel computes the rotation. It is a
    PROPERTY over ``fn.owns`` and not a field, because the statement has exactly one home and that
    home is the callable. Every reader of a filled slot already looks there --
    :attr:`ops` reads its keys and ``checks/execution.py::_owned_impl`` reads its values -- so a
    copy on the record would be a second home for one sentence, and the two composed-stage builders
    in this tier were observed filling it differently (a stage with three owned ops beside a record
    that said it owned none). The RESOLVERS still state it from their own authority -- ``OpBinding``
    in ``ops/reference.py`` on a non-accelerator host, the kernel package's ``_OWNED`` on an
    accelerator -- and ``nn/_resolve.py`` stamps what they say onto the callable it hands back, so a
    component reading ``resolved.owns`` to decide what NOT to resolve separately is reading the one
    statement rather than a copy of it.
    """

    op: str
    impl: str
    version: int | None
    provider: str
    inputs: Mapping[str, Any] = field(default_factory=dict)
    fn: Callable[..., Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise TypeError(f"ResolvedOp({self.op!r}, {self.impl!r}).fn is not callable")
        if not self.op or not self.impl:
            raise ValueError(f"ResolvedOp needs an op id and an impl id, got {self.op!r}/{self.impl!r}")
        object.__setattr__(self, "inputs", MappingProxyType(dict(self.inputs)))

    @property
    def owns(self) -> Mapping[str, str]:
        """``{op id: impl id}`` for every op the callable computes. See the class docstring."""
        return MappingProxyType(dict(getattr(self.fn, "owns", ()) or {}))

    @property
    def ops(self) -> tuple[str, ...]:
        """Every op id this callable executes -- ``(self.op,)`` unless it is a composed stage.

        The keys of :attr:`owns`, which the builder of a composed stage stamps on the callable it
        returns rather than declaring it beside the op: the q/k norm and the rotation are ONE stage
        of a softmax row, and whether that is two ops or one fused kernel is the rope family's
        statement, settled where the stage is built.
        """
        return tuple(self.owns) or (self.op,)


#: Names ``OpSlots`` keeps for itself; everything else is a slot.
_RESERVED = frozenset({"site", "_ops", "_values", "_verbs"})


class OpSlots:
    """The closed, attribute-addressed slot set of ONE component instance.

    Reading a slot yields the callable (``slots.core(q, k, v, ...)``). Assigning a
    :class:`ResolvedOp` records a resolution with its provenance; assigning a bare callable records
    a test substitution; assigning anything else, or any name outside the declared set, refuses.
    Writing ``slots.site`` re-stamps the site on every slot still :class:`Unbound`, which is how a
    component constructed long before it is placed still refuses under its real FQN.
    """

    def __init__(self, slot_ops: Mapping[str, str], *, site: str, fill_verb: str = "apply_placement fills it") -> None:
        object.__setattr__(self, "_ops", dict(slot_ops))
        object.__setattr__(self, "_verbs", {slot: fill_verb for slot in slot_ops})
        object.__setattr__(self, "site", site)
        object.__setattr__(self, "_values", {s: Unbound(site, s, fill_verb) for s in slot_ops})

    # -- reading ----------------------------------------------------------------------------------

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name.startswith("_"):  # reached only before __init__ ran; never recurse into _values
            raise AttributeError(name)
        try:
            value = self._values[name]
        except KeyError:
            raise SlotError(f"{self.site}: {name!r} is not one of the declared slots {tuple(self._ops)}") from None
        # An unfilled slot yields the refusing sentinel ITSELF, so the caller always has something
        # callable in hand and the refusal reads as an installation mistake rather than a TypeError.
        return value.fn if isinstance(value, ResolvedOp) else value

    def __contains__(self, name: str) -> bool:
        return name in self._ops

    def __iter__(self) -> Iterator[str]:
        return iter(self._ops)

    def op_of(self, slot: str) -> str:
        """The op id the component declares for ``slot``."""
        try:
            return self._ops[slot]
        except KeyError:
            raise SlotError(f"{self.site}: {slot!r} is not one of the declared slots {tuple(self._ops)}") from None

    def resolved(self) -> dict[str, ResolvedOp]:
        """``{slot: ResolvedOp}`` for the filled slots, in declaration order."""
        return {s: v for s, v in self._values.items() if isinstance(v, ResolvedOp)}

    def unfilled(self) -> dict[str, Unbound]:
        """``{slot: Unbound}`` for the slots nothing has filled, in declaration order."""
        return {s: v for s, v in self._values.items() if isinstance(v, Unbound)}

    # -- filling ----------------------------------------------------------------------------------

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "site":
            self._retarget(value)
            return
        if name in _RESERVED:
            object.__setattr__(self, name, value)
            return
        if name not in self._ops:
            raise SlotError(f"{self.site}: {name!r} is not one of the declared slots {tuple(self._ops)}")
        self._values[name] = self._record(name, value)

    def declare_unbound(self, slot: str, fill_verb: str) -> None:
        """Leave ``slot`` unfilled and say what fills it -- an engine's ``attach_core``, or nothing."""
        self.op_of(slot)  # refuses a slot outside the declared set
        self._verbs[slot] = fill_verb
        self._values[slot] = Unbound(self.site, slot, fill_verb)

    def _record(self, slot: str, value: Any) -> ResolvedOp | Unbound:
        if isinstance(value, Unbound):
            return value
        if isinstance(value, ResolvedOp):
            self._refuse_other_op(slot, value)
            return value
        if not callable(value):
            raise TypeError(f"{self.site}.{slot}: a slot holds a callable or a ResolvedOp, got {type(value).__name__}")
        # A bare callable is a SUBSTITUTION. It is recorded as one so that it shows up in the
        # identity report as `test`, where a peer comparison sees it, rather than passing for
        # whatever the resolver would have put here.
        name = getattr(value, "__qualname__", None) or getattr(value, "__name__", type(value).__name__)
        module = getattr(value, "__module__", "?")
        return ResolvedOp(self._ops[slot], f"{module}.{name}", None, TEST_PROVIDER, {}, value)

    def _refuse_other_op(self, slot: str, value: ResolvedOp) -> None:
        """What this slot set will accept into ``slot``, in the two sentences it takes to say it.

        ``SLOT_OPS`` is a contract or it is decoration, and until this ran it was decoration: an
        adapter could fill ``core`` with a resolution for another op id and the digest would report
        that op at this site, compared against the wrong peer entry. Both ``attach_core`` methods in
        this tier wrote half the check out by hand, which is one statement in as many places as
        there are injection points.

        1. The slot's declared op is one the callable COMPUTES (``value.ops``), not necessarily the
           one the record is named after. A fused stage is honest here and an equality would call it
           a violation: on sm90 the ``qk_rope`` slot holds one callable whose own op id is
           ``norms.qk`` and which also computes ``rope.apply``.
        2. The record's OWN op -- the owner record ``records_from_tree`` emits for this slot -- is
           one THIS COMPONENT declares a slot for. That is what a fused stage always is: two of the
           component's own stages run by one kernel, with the surviving slot answering under the
           absorbed one's id and the absorbed slot left unbound. A resolution answering under an op
           id this component has no slot for is not a fusion, it is a core from another kind, and
           (1) alone would admit it whenever its stage happened to list the right op among its own.
        """
        declared = self._ops[slot]
        if declared not in value.ops:
            raise SlotError(
                f"{self.site}.{slot} takes {declared!r}, and {value.op}:{value.impl} computes "
                f"{list(value.ops)}: a resolution that does not compute this slot's op leaves it with "
                f"no owner in the composition and nothing to compare against the peer"
            )
        if value.op not in self._ops.values():
            raise SlotError(
                f"{self.site}.{slot} takes {declared!r}, and {value.op}:{value.impl} answers under "
                f"{value.op!r}, which is no slot of {tuple(self._ops)}: the owner record this site states "
                f"would name an op this kind does not run, and be compared against the wrong peer entry"
            )

    def _retarget(self, site: str) -> None:
        object.__setattr__(self, "site", site)
        for slot, value in self._values.items():
            if isinstance(value, Unbound):
                self._values[slot] = Unbound(site, slot, self._verbs[slot])

    def __repr__(self) -> str:
        parts = [f"{s}={v.impl if isinstance(v, ResolvedOp) else 'UNBOUND'}" for s, v in self._values.items()]
        return f"OpSlots({self.site}: {', '.join(parts)})"


__all__ = [
    "TEST_PROVIDER",
    "OpSlots",
    "ResolvedOp",
    "SlotError",
    "Unbound",
    "UnfilledSlotError",
]
