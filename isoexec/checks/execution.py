"""Check 2 -- the execution digest: what each side ACTUALLY bound, after install.

This is the strongest of the eight and the one that replaces the most machinery. The authored
contract compared each side against a specification derived from config and source; two processes on
the same commit cannot disagree about that, so it could never catch the failure it was built for --
a by-value bind leaving the engine on a different kernel than the trainer. The execution digest
compares the two *resolved op tables*, after ``shard()`` and after every host-specific rebind, which
is exactly where that failure lives.

Three rules make the digest comparable across hosts that legitimately bind different callables:

**Twin classes.** A trainer at EP=8 binds ``moe.expert_mlp:cuda_wgmma_v1_ep_owner_a2a`` where an
engine at EP=1 binds ``cuda_wgmma_v1``. They are bitwise-equal on the shared domain, proved by a colocated
battery, and the registry says so with ``ImplSpec.twin_class``. The digest hashes the CLASS, never
the member. An impl that declares no class is a class of one, spelled ``"{op}:{impl_id}"``, so
"these two are the same kernel" is always an explicit registry claim backed by a test.

**Declared pins only.** Hosts decorate a binding with report material -- ``tp``, ``ep``, ``seams``,
``dispatch_shard``, ``glu_epilogue``, the kernel-path string a paged attention binding carries. None
of that is numerics, and no two hosts spell it the same way. Only the keys the impl's ``ImplSpec``
declares enter the digest; a declared key the binding did NOT set is a refusal, because a pin the
host was required to make and did not make is exactly the silent divergence this check exists for.

**Subsumption closure.** The engine's ``gdn.core`` subsumes ``conv.short``, ``gdn.l2norm`` and
``gdn.gating``; the trainer binds ``conv.short`` standalone. Both sides expand to the same four keys
because every one of those impls declares ``twin_class="gdn.cpr"``, so the two tables agree without
either side having to know how the other fused its layer.

The precision dict rides in the same document: it is what makes a one-sided cuBLASLt self-check
failure (``ops/mm/mm_cublaslt._DISABLED``) a refusal rather than a silent bit divergence, since the
``mm`` provider is read off the installed kernel, not off a config field.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any, Mapping

from ..common.bindings import OpBinding, OpTable
from ..core.registry import PER_MODEL, ImplSpec, OneOf, Registry, pin_values_equal
from . import Refusal


class UnregisteredImpl(Refusal):
    """A table binds an op id or an impl id the registry does not declare.

    Nothing can be said about a kernel with no registry entry: it has no twin class, no declared
    pins and no battery. A table that reaches ``execution_view`` with one is unhashable, not
    partially hashable.
    """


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


#: Ops the digest does NOT cover, and the only ones. Both are M4's TRAINER-side TP movement pair,
#: installed by ``sharded_op_table`` at TP>1 and absent everywhere else -- an engine holds no
#: gradients, so there is nothing for ``tp_copy``'s backward to sum, and its below-units projections
#: are REPLICATED rather than split (decision 1), so there is nothing for ``all_gather`` to
#: reassemble. Both declare ``tp`` as a pin.
#:
#: WHY THEY ARE OUT, and the run that showed it. A production deployment is mismatched-TP by design
#: -- the 9B recipe trains at TP=4 and rolls out at TP=8 -- so the trainer's table carries these two
#: keys with ``tp=4`` and the engine's carries neither. Including them made the digest a function of
#: the placement, and ``gate_trainer_engine`` tiny TP=4 refused a pair whose every kernel agreed
#: (measured 2026-09-07: ``digests.execution: local=d4d5dfdb... peer=3d111bac...``). A refusal that
#: fires on a green deployment is a bug in the check.
#:
#: What is given up is nothing the digest could have said: ``tp_copy``'s FORWARD is ``x.view_as(x)``
#: and ``all_gather``'s is one gather plus a reshape copy (M4 ``ops/collectives/tp_bytes.py``), so
#: neither computes a value the peer also computes. Their content is the BACKWARD, which is
#: outside the forward bitwise contract and is what ``gate_tensor_parallel --grad-check`` measures.
#: They are still validated LOCALLY: ``check_pins`` runs over the whole table, so an illegal
#: ``tp``/``leaves``/``leaf_dtype`` on either refuses at install on the side that has them.
#:
#: ``collectives.cp_gather`` joins them for the same reason: it is the TRAINER's context-parallel
#: movement (``ops/collectives/cp_gather.py``), bound only at ``cp > 1``; its forward is a rank-ordered
#: all-gather plus a permutation -- bytes -- and the attention core it feeds stays the digested
#: ``attention.core.gqa`` binding, called on the same global packed batch a CP=1 trainer calls it on.
PLACEMENT_SCOPED: frozenset[str] = frozenset(
    {"collectives.tp_copy", "collectives.all_gather", "collectives.cp_gather"}
)


def execution_view(table: OpTable, registry: Registry) -> dict[str, dict]:
    """``{op_id: {"twin_class", "pins"}}`` over the table's subsumption CLOSURE.

    A bound op contributes its impl's twin class and the values of exactly the keys its ``ImplSpec``
    declares. Every op a binding ``subsumes`` contributes the OWNER's twin class and no pins, so a
    host that fused three stages into one kernel and a host that ran them separately produce the
    same view when the registry says those kernels are twins.

    :data:`PLACEMENT_SCOPED` is excluded -- see there for which two ops and why.
    """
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
    """``{op_id: 12 hex}`` -- one short digest per op of the view, so a mismatch can NAME its ops.

    A refusal that says only "these two 64-hex strings differ" is a stop, not a diagnosis, and this
    package's house rule is that every refusal names the field it disagreed about. Thirty short
    strings ride the message beside the root digest and cost nothing; when the roots differ,
    :func:`~.handshake.check` sets them against each other and reports the ops, which is the
    difference between "your composition differs" and "your ``moe.expert_mlp`` differs".
    """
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
    """sha256 over ``{"ops": execution_view(...), "precision": ...}``.

    ``registry`` defaults to the process registry; pass one explicitly in tests so the digest is a
    pure function of its inputs.
    """
    if registry is None:
        from ..core.registry_build import build_registry

        registry = build_registry()
    doc = {"ops": execution_view(table, registry), "precision": _precision_view(precision)}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def check_pins(table: OpTable, registry: Registry) -> None:
    """Install-time: every declared key is set, and set to a value the impl admits.

    ``execution_view`` already refuses a missing key -- it has to, since it cannot hash what is not
    there. This adds the value judgement (a literal, ``PER_MODEL``, or ``OneOf(...)``), which the
    digest deliberately does not make: two sides can agree on an illegal value.
    """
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
