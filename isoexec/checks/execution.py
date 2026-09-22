"""Compare the operators and numerical settings actually bound by each runtime."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any, Mapping

from ..common.bindings import OpBinding, OpTable
from ..core.registry import PER_MODEL, ImplSpec, OneOf, Registry, pin_values_equal
from . import Refusal


class UnregisteredImpl(Refusal):
    """A table binds an op id or an impl id the registry does not declare."""


class MissingPin(Refusal):
    """A binding did not set a key its impl declares. The host skipped a required decision."""


class IllegalPin(Refusal):
    """A binding set a declared key to a value the impl does not admit."""


class UnhashablePin(Refusal):
    """A declared pin holds a value that has no canonical JSON form."""


def twin_class_of(op_id: str, spec: ImplSpec) -> str:
    """The impl's proven-equal class, or its own singleton class ``"{op}:{impl_id}"``."""
    return spec.twin_class or f"{op_id}:{spec.impl_id}"


def _spec(registry: Registry, op_id: str, impl_id: str) -> ImplSpec:
    if not registry.has_op(op_id):
        raise UnregisteredImpl(
            f"digests.execution: the table binds op {op_id!r}, which no ops/*/_register.py declares; "
            f"an op with no registry entry has no twin class and no battery"
        )
    op = registry.get_op(op_id)
    spec = op.impls.get(impl_id)
    if spec is None:
        raise UnregisteredImpl(
            f"digests.execution: {op_id} is bound to impl {impl_id!r}, which the registry does not "
            f"declare (registered: {sorted(op.impls)})"
        )
    return spec


def _plain(value: Any, *, where: str) -> Any:
    """A pin value in its canonical JSON form; tuples become lists, everything else must be plain."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v, where=where) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _plain(v, where=where) for k, v in sorted(value.items())}
    raise UnhashablePin(
        f"digests.execution: pin {where} holds {value!r} of type {type(value).__name__}, which has no "
        f"canonical JSON form; a pin is a constant the two sides compare, so it must be plain data"
    )


def _pin_refusal(declared: Any, value: Any) -> str | None:
    """``None`` when ``value`` satisfies the impl's declaration, else why it does not."""
    if declared is PER_MODEL:
        return None
    if isinstance(declared, OneOf):
        return None if value in declared else f"the impl declares {declared!r}"
    return None if pin_values_equal(declared, value) else f"the impl declares {declared!r}"


def _digested_pins(op_id: str, binding: OpBinding, spec: ImplSpec) -> dict[str, Any]:
    """The declared keys of ``spec``, read off ``binding``. Host-added keys never enter."""
    out: dict[str, Any] = {}
    for key in sorted(spec.pins):
        if key not in binding.pins:
            raise MissingPin(
                f"digests.execution: {op_id}:{spec.impl_id} declares pin {key!r} and the binding did not "
                f"set it (set: {sorted(binding.pins)}). Either the host owes the decision or the impl "
                f"over-declares -- both are the composition being under-specified"
            )
        out[key] = _plain(binding.pins[key], where=f"{op_id}:{spec.impl_id}.{key}")
    return out


#: Exclude trainer-only byte movements from the numerical execution digest.
PLACEMENT_SCOPED: frozenset[str] = frozenset(
    {"collectives.tp_copy", "collectives.all_gather", "collectives.cp_gather"}
)


def execution_view(table: OpTable, registry: Registry) -> dict[str, dict]:
    """Describe registered operator equivalence classes and numerical pins, including fused operations."""
    view: dict[str, dict] = {}
    for op_id in table.op_ids():
        binding = table[op_id]
        spec = _spec(registry, op_id, binding.impl_id)
        pins = _digested_pins(op_id, binding, spec)
        if op_id in PLACEMENT_SCOPED:
            for key, value in pins.items():
                reason = _pin_refusal(spec.pins[key], value)
                if reason is not None:
                    raise IllegalPin(f"digests.execution: {op_id}.{key}={value!r}: {reason}")
            continue
        view[op_id] = {
            "twin_class": twin_class_of(op_id, spec),
            "pins": pins,
        }
    for op_id in table.op_ids():
        if op_id in PLACEMENT_SCOPED:
            continue
        binding = table[op_id]
        owner_class = view[op_id]["twin_class"]
        for subsumed in binding.subsumes:
            # OpTable's constructor already refuses a subsumed op that is also bound, so the only
            # way two owners can collide here is two bindings naming the same op in `subsumes`.
            previous = view.get(subsumed)
            if previous is not None and previous["twin_class"] != owner_class:
                raise Refusal(
                    f"digests.execution: {subsumed!r} is subsumed by two impls of different twin classes "
                    f"({previous['twin_class']!r} and {owner_class!r}); a stage has exactly one owner"
                )
            view[subsumed] = {"twin_class": owner_class, "pins": {}}
    return dict(sorted(view.items()))


def _precision_view(precision: Mapping[str, Any]) -> dict[str, dict]:
    """``{op_id: {weights, act_quant, gemm_impl, boundary_out_dtype}}``, canonically."""
    out: dict[str, dict] = {}
    for op_id, fp in sorted(precision.items()):
        act = fp.act_quant
        out[op_id] = {
            "weights": dataclasses.asdict(fp.weights),
            "act_quant": act.value if hasattr(act, "value") else str(act),
            "gemm_impl": fp.gemm_impl,
            "boundary_out_dtype": fp.boundary_out_dtype,
        }
    return out


def per_op_digests(table: OpTable, registry: Registry | None = None) -> dict[str, str]:
    """Return a short digest per operator to identify execution mismatches."""
    if registry is None:
        from ..core.registry_build import build_registry

        registry = build_registry()
    view = execution_view(table, registry)
    return {
        op: hashlib.sha256(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]
        for op, entry in view.items()
    }


def diff_per_op(local: Mapping[str, str], peer: Mapping[str, str]) -> str:
    """A human sentence naming the ops two :func:`per_op_digests` maps disagree about."""
    if not local or not peer:
        return "neither side reported a per-op breakdown"
    only_local = sorted(set(local) - set(peer))
    only_peer = sorted(set(peer) - set(local))
    both = sorted(op for op in set(local) & set(peer) if local[op] != peer[op])
    parts = []
    if both:
        parts.append(f"differing: {both}")
    if only_local:
        parts.append(f"bound here only: {only_local}")
    if only_peer:
        parts.append(f"bound on the peer only: {only_peer}")
    return "; ".join(parts) or "the per-op breakdowns agree, so the difference is in the precision block"


def execution_digest(table: OpTable, precision: Mapping[str, Any], registry: Registry | None = None) -> str:
    """Hash the resolved operators and precision settings."""
    if registry is None:
        from ..core.registry_build import build_registry

        registry = build_registry()
    doc = {"ops": execution_view(table, registry), "precision": _precision_view(precision)}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def check_pins(table: OpTable, registry: Registry) -> None:
    """Install-time: every declared key is set, and set to a value the impl admits."""
    for op_id in table.op_ids():
        binding = table[op_id]
        spec = _spec(registry, op_id, binding.impl_id)
        for key, declared in sorted(spec.pins.items()):
            if key not in binding.pins:
                raise MissingPin(
                    f"digests.execution: {op_id}:{spec.impl_id} declares pin {key!r} and the binding did "
                    f"not set it (set: {sorted(binding.pins)})"
                )
            reason = _pin_refusal(declared, binding.pins[key])
            if reason is not None:
                raise IllegalPin(
                    f"digests.execution: {op_id}:{spec.impl_id} pins {key}={binding.pins[key]!r}, but {reason}"
                )


__all__ = [
    "PLACEMENT_SCOPED",
    "diff_per_op",
    "per_op_digests",
    "IllegalPin",
    "MissingPin",
    "UnhashablePin",
    "UnregisteredImpl",
    "check_pins",
    "execution_digest",
    "execution_view",
    "twin_class_of",
]
