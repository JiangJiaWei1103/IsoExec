"""What a family's ``reference.py`` states about one op id: the carrier the reference arm owns.

``ops/reference.py`` assembles the plain-torch statement of every v1 op id out of these, and
``nn/_resolve.py`` takes one and turns it into a :class:`~isoexec.nn._slots.ResolvedOp`. Four
fields, and nothing else, because four is what the arm actually reads.

NOT ``core/bindings.py::OpBinding``, which is the HOST TABLE's type: a flat ``{op id: binding}``
mapping handed to a ``common/Stack`` module, with the single-ownership invariant, the ``describe()``
fold and the ``require`` lookup that table-driven modules need. The component tier replaces all of
that -- a component holds slots, not a table -- so building the reference arm on it would be
building on the type the refactor exists to delete. None of the table's machinery was ever used
here. The one place that still needs a table, ``reference_table()``, converts at that boundary.

``declares`` is ``pins`` under the name that is true of it: ``OpBinding.pins`` carries declared
inputs PLUS whatever report material the host wants, and nothing in this arm ever put report
material in it. What is here is the implementation declaring what it is, which is what the
resolver's post-condition compares against.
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
