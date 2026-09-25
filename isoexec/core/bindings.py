"""Bind registered operators to model operations and record their numerical settings.

WHY THIS IS IN ``core/`` AND NOT IN THE TIER THAT USES IT. ``OpBinding`` is the BOUND counterpart of
the ``ImplSpec`` beside it in ``registry.py``: one states what an implementation is, the other states
which callable serves an op id at a site. Both are vocabulary rather than either arithmetic or
composition, and both are needed on both sides of a forbidden edge -- ``ops/*/integration.py`` builds
bindings for a host table while ``common/`` and ``runtimes/`` consume them, and ``common -> ops`` and
``ops -> common`` are each forbidden with no exemption. A type two tiers must name belongs UNDER both
of them, which is here; it lived in ``common/bindings.py`` until the interface types moved down
(``docs/nn-component-api.md`` section 9, migration step 2).

A table key used to be checked against ``schema/kinds.py::REGION_IDS``, a closed list of op ids, and
so did a binding's owned ids. That list was the one file a contributor had to patch to add an op,
and it could not be derived here -- ``schema/`` is stdlib-only and this module sits below ``ops/`` --
so the check is gone rather than computed.

Where each refusal now lands. A KEY no ``ops/*/spec.py`` declares is still refused, by
``checks/execution.py::_spec`` (``UnregisteredImpl``), when the table is digested -- later than
here, but before any comparison trusts it. An ``owns`` entry goes through that SAME door: it names
an op id and an impl id, so ``execution_view`` looks it up like any other bound pair and a bogus
one refuses instead of riding into the digest as a difference against the peer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping


class UnboundOpError(KeyError):
    """A module's op id has no binding in the table (and is not subsumed by a neighbour)."""


#: Column-parallel inputs use identity forward and a fixed-tree TP gradient sum.
TP_COPY = "collectives.tp_copy"
#: Reassemble split activation columns in rank order.
ALL_GATHER = "collectives.all_gather"
#: Gather context-parallel tokens; backward restores local order and sums CP contributions.
CP_GATHER = "collectives.cp_gather"
#: The dense GEMM every projection site runs.
MM = "mm"
#: A ROW-parallel projection (o_proj, fc2): the GEMM and the K-reduction over the TP group as ONE
#: callable, because the reduction's leaf tree is part of its arithmetic and not a step after it.
ROW_PARALLEL = "collectives.row_parallel"
#: The K-reduction :data:`ROW_PARALLEL` folds its leaf partials with; a contracted region of its own.
TREE_ALL_REDUCE = "collectives.tree_all_reduce"


def identity(x: Any) -> Any:
    """The callable a per-module wire holds when the placement needs no movement."""
    return x


@dataclass(frozen=True)
class OpBinding:
    fn: Callable[..., Any]
    impl_id: str
    #: The OTHER ops this one callable computes at this site, each mapped to the impl id whose bits
    #: it computes for that op. A mapping rather than a list of ids because the impl is the part a
    #: reader cannot derive: the engine's fused GDN core computes the conv, and WHICH conv it
    #: computes is what decides the twin class the digest records for ``conv.short``. Per site, not
    #: per declaration, because the same kernels fold differently on the two hosts.
    owns: Mapping[str, str] = field(default_factory=dict)
    #: The caller-supplied inputs the impl declares, PLUS whatever report material the host wants in
    #: its identity record. The digest reads only the declared keys, so the extras cost nothing.
    #: The name stays ``pins`` while the host tables still carry both.
    pins: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise TypeError(f"OpBinding.fn for impl {self.impl_id!r} is not callable")


class OpTable:
    """op id -> OpBinding. A binding's ``owns`` ids must not themselves be bound (single
    ownership)."""

    def __init__(self, entries: Mapping[str, OpBinding] | Iterable[tuple[str, OpBinding]] = ()) -> None:
        items = dict(entries.items() if isinstance(entries, Mapping) else entries)
        for k, b in items.items():
            if not isinstance(b, OpBinding):
                raise TypeError(f"OpTable[{k!r}] must be an OpBinding, got {type(b).__name__}")
            for s in b.owns:
                if s in items:
                    raise ValueError(
                        f"OpTable: {k!r} ({b.impl_id}) owns {s!r} but {s!r} is also bound to "
                        f"{items[s].impl_id!r}; a stage has exactly one owner"
                    )
        self._entries: dict[str, OpBinding] = items

    def __contains__(self, op_id: str) -> bool:
        return op_id in self._entries

    def __getitem__(self, op_id: str) -> OpBinding:
        try:
            return self._entries[op_id]
        except KeyError:
            raise UnboundOpError(f"no binding for op id {op_id!r}") from None

    def get(self, op_id: str) -> OpBinding | None:
        return self._entries.get(op_id)

    def op_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))

    def with_entries(self, extra: Mapping[str, OpBinding]) -> "OpTable":
        merged = dict(self._entries)
        merged.update(extra)
        return OpTable(merged)

    def describe(self) -> dict[str, dict[str, Any]]:
        """Describe the binding and its registered equivalence class; no digest inputs change."""
        from .registry_build import build_registry

        registry = build_registry(strict=True)
        out = {}
        for op_id, binding in sorted(self._entries.items()):
            spec = registry.get_op(op_id).impls.get(binding.impl_id) if registry.has_op(op_id) else None
            twin = (spec.twin_class or f"{op_id}:{spec.impl_id}") if spec is not None else None
            out[op_id] = {
                "impl_id": binding.impl_id,
                "owns": dict(binding.owns),
                "pins": dict(binding.pins),
                "twin_class": twin,
            }
        return out


def require(table: OpTable, op_id: str, site: str) -> Callable[..., Any]:
    """The callable bound to ``op_id``, or ``UnboundOpError`` naming the ``site`` (instance FQN plus
    the stage it plays) that needs it."""
    if op_id not in table:
        raise UnboundOpError(f"{site}: op id {op_id!r} has no binding (bound: {table.op_ids()})")
    return table[op_id].fn


__all__ = [
    "ALL_GATHER",
    "CP_GATHER",
    "MM",
    "ROW_PARALLEL",
    "TP_COPY",
    "TREE_ALL_REDUCE",
    "OpBinding",
    "OpTable",
    "UnboundOpError",
    "identity",
    "require",
]
