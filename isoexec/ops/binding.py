"""What a family's ``reference.py`` states about one op id: the carrier the reference arm owns.

``ops/reference.py`` assembles the plain-torch statement of every v1 op id out of these, and
``nn/_resolve.py`` takes one and turns it into a :class:`~isoexec.nn._slots.ResolvedOp`. Four fields,
and nothing else, because four is what the arm actually reads.

WHY IT IS NOT ``core/bindings.py::OpBinding``
=============================================
It was, and that was the shortcut. ``OpBinding``/``OpTable`` are the HOST TABLE's types: a flat
``{op id: binding}`` mapping handed to a ``common/Stack`` module that looks its ops up by name, with
the single-ownership invariant, the ``describe()`` fold against the registry, and the ``require``
lookup that the table-driven modules need. The component tier replaces all of that -- a component
holds slots, not a table, and resolves each one at placement -- so the reference arm written DURING
that refactor was built on the type the refactor exists to delete. The clearest tell was in
``nn/_resolve.py``, which wrapped a single binding in ``OpTable({op: binding})`` for no reason but
to satisfy a signature: the tier was constructing the old carrier to talk to itself.

None of the table's machinery was ever used here. The arm reads ``fn``, ``impl_id``, ``owns`` (one
family states it) and ``declares`` (two do), and ``nn`` reads the same four. So the reference arm
states them itself, and the one place that still needs a table -- ``reference_table()``, for the
``Stack`` and the hosts still on it -- converts at that boundary and says so.

``declares`` is ``pins`` under the name that is true of it. ``OpBinding.pins`` carries "the
caller-supplied inputs the impl declares, PLUS whatever report material the host wants", and its own
comment says the name stays ``pins`` only while the host tables carry both. Nothing in this arm ever
put report material in it: ``ops/norms/reference.py`` states the gamma convention its function
reads, and ``ops/collectives/reference.py`` states the leaf plan its tree folds. Both are the
implementation declaring what it is, which is what the resolver's post-condition compares against.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class ReferenceBinding:
    """One op id's plain-torch statement, as the family that owns the op id states it."""

    #: The callable. Its signature is the op id's, which ``ops/<family>/spec.py`` declares.
    fn: Callable[..., Any]

    #: The impl id, which no ``spec.py`` declares on purpose: an undeclared id from the reference
    #: provider is admitted as a class of ONE and can never compare equal to the kernel it is a
    #: reference for (``checks/execution.py::_declared``). Every one of them starts ``ref.``.
    impl_id: str

    #: The OTHER ops this one callable computes, each mapped to the impl id whose bits it computes
    #: for that op. ``gdn.core`` is the only reference that states any: it folds the q/k l2 norm and
    #: the gate, exactly as the production fused kernel does, so a composition over this arm skips
    #: the same steps the eager host skips. A resolution states the whole set including its own.
    owns: Mapping[str, str] = field(default_factory=dict)

    #: What the IMPLEMENTATION declares about itself -- the norm convention its arithmetic reads,
    #: the leaf plan its tree folds. It is what a resolver's post-condition compares the model's own
    #: value against, which is why it is the binding's and not the caller's.
    declares: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise TypeError(f"ReferenceBinding.fn for impl {self.impl_id!r} is not callable")


__all__ = ["ReferenceBinding"]
