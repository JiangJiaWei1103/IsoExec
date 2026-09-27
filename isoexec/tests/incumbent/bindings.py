"""Flat binding table retained only for independent incumbent parity tests."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


class UnboundOpError(KeyError):
    """A module's op id has no binding in the table (and is not subsumed by a neighbour)."""


from ...core.bindings import (
    ALL_GATHER,
    CP_GATHER,
    MM,
    ROW_PARALLEL,
    TP_COPY,
    TREE_ALL_REDUCE,
    identity,
)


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

    def with_entries(self, extra: Mapping[str, OpBinding]) -> OpTable:
        merged = dict(self._entries)
        merged.update(extra)
        return OpTable(merged)

    def describe(self) -> dict[str, dict[str, Any]]:
        """Describe the binding and its registered equivalence class; no digest inputs change."""
        from ...core.registry_build import build_registry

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


def reference_table(*, conventions=None, leaves=None, leaf_dtype=None, selectors=None):
    """Adapt production reference bindings to the independent incumbent's flat table."""
    from ...ops.reference import ReferencePlan, reference_bindings

    bound = reference_bindings(ReferencePlan(dict(conventions or {}), leaves, leaf_dtype, dict(selectors or {})))
    return OpTable(
        {
            op: OpBinding(b.fn, b.impl, owns={k: v for k, v in b.owns.items() if k != op}, pins=dict(b.inputs))
            for op, b in bound.items()
        }
    )
