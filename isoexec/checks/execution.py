"""Canonical, site-specific numerical identities of the bound component tree.

Execution and validation read the same immutable binding. Provider names are
informational; declared recipe versions and qualified equivalence membership are
numerical identity. Placement-only byte movements are checked but not compared.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..core.registry import ANY, ImplSpec, OneOf, Registry
from . import Refusal


class UnregisteredImpl(Refusal):
    """A binding names an op or implementation absent from the registry."""


class MissingInput(Refusal):
    """A binding did not supply an input its impl declares. The host skipped a required decision."""


class IllegalInput(Refusal):
    """A binding supplied a declared input outside the domain the impl admits."""


class UnhashablePin(Refusal):
    """A declared input holds a value that has no canonical JSON form."""


class SubstitutedImpl(Refusal):
    """A record names the test provider. A substitution is never a production composition."""


class UnfilledSlot(Refusal):
    """A slot of the placed tree is still waiting on a verb somebody owes it."""


#: The provider of the plain-torch statement of an op id (``ops/table.py`` names the same string;
#: it is repeated rather than imported because ``checks/`` must not depend on the ``nn`` tier).
REFERENCE_PROVIDER = "ops.reference"

#: The provider of every placement seam a component builds from its ``Placement``
#: (``nn/_seams.py::PROVIDER``; repeated for the same reason as :data:`REFERENCE_PROVIDER`).
COLLECTIVES_PROVIDER = "ops.collectives"

#: The provider ``nn/_slots.py`` stamps on a slot filled by assigning a bare callable. It exists so
#: that a substituted op is VISIBLE rather than passing for whatever the resolver would have put
#: there, and this fold is where that visibility becomes a refusal: a peer comparison whose evidence
#: includes a stand-in is comparing something other than what will run.
TEST_PROVIDER = "test"

#: The impl id a seam records where the placement asks for NO MOVEMENT at all
#: (``nn/_seams.py::NO_MOVEMENT``). It is not an impl and the registry declares none for it; see
#: :func:`_declared`.
NO_MOVEMENT = "none"

#: Full hashes preserve site-specific numerical evidence in the handshake.
SITE_DIGEST_HEX = 64


@dataclass(frozen=True)
class Record:
    """One ``(site, op)`` pair the composition executes, and what executes it.

    ``inputs`` is ``None`` for an OWNED op -- one that some other record's callable also computes at
    this site. An owned op is not a special case of the fold (it is looked up in the registry like
    any other pair) but it is a special case of the inputs: the caller supplies them to the OWNER,
    which is the record that has them, so an owned record states that it has none of its own rather
    than stating an empty set it would then be judged against.

    ``version`` is ``None`` when the source declares none, which is what ``ops/reference.py``'s
    plain-torch statements are: recording a fabricated ``1`` for one would make a reference compare
    equal to a peer's real v1 kernel, which is the one comparison this record exists to fail.
    """

    site: str
    op: str
    impl: str
    version: int | None
    provider: str
    inputs: Mapping[str, Any] | None

    @property
    def owned(self) -> bool:
        """True when another record at this site holds the inputs and this op rides on it."""
        return self.inputs is None


def _owned_impl(resolved: Any, op: str, *, site: str, slot: str) -> str:
    """Read explicit fused ownership from the binding used by forward."""
    owns = resolved.owns
    if not isinstance(owns, Mapping) or op not in owns:
        raise Refusal(
            f"digests.execution: {site}.{slot}: the stage lists {op!r} among the ops it computes and its "
            f"binding's owns names no impl for it; an owned op with no impl id has no twin class"
        )
    return owns[op]


def records_from_tree(model: Any) -> list[Record]:
    """Read every executed binding and its explicit fused ownership.

    Required unbound slots refuse admission. Configuration-absent slots are marked
    explicitly by the component and need no record. If a fused stage repeats an op
    separately bound at the same site, its implementation must agree with that
    binding; the standalone binding supplies the numerical inputs.
    """
    from ..nn.inspect import resolved_ops, verify_placed

    for site, unfilled in verify_placed(model, required_only=True).items():
        for slot, verb in unfilled.items():
            raise UnfilledSlot(
                f"digests.execution: {site}.{slot} is still unbound and {verb}; "
                "complete required runtime attachments before validating execution"
            )
    out: list[Record] = []
    for site, slots in resolved_ops(model).items():
        owner_of_op = {resolved.op: (slot, resolved.impl) for slot, resolved in slots.items()}
        for slot, resolved in slots.items():
            if (
                resolved.version is None
                and resolved.impl != NO_MOVEMENT
                and resolved.provider not in {REFERENCE_PROVIDER, TEST_PROVIDER}
            ):
                raise Refusal(
                    f"digests.execution: {site}.{slot}: production binding {resolved.op}:{resolved.impl} "
                    "does not declare its recipe version"
                )
            out.append(
                Record(site, resolved.op, resolved.impl, resolved.version, resolved.provider, dict(resolved.inputs))
            )
            for op in resolved.ops:
                if op == resolved.op:
                    continue
                impl = _owned_impl(resolved, op, site=site, slot=slot)
                held = owner_of_op.get(op)
                if held is None:
                    # An owned op carries no inputs of its own: the caller supplies them to the
                    # owner. The registry supplies the owned implementation recipe version.
                    out.append(Record(site, op, impl, None, resolved.provider, None))
                elif held[1] != impl:
                    raise Refusal(
                        f"digests.execution: {site}: slot {held[0]!r} resolves {op!r} to impl {held[1]!r} and "
                        f"slot {slot!r}'s stage computes it as {impl!r}; one site computes one op one way"
                    )
    return out


def twin_class_of(op_id: str, spec: ImplSpec) -> str:
    """The impl's proven-equal class, or its own singleton class ``"{op}:{impl_id}"``."""
    return spec.twin_class or f"{op_id}:{spec.impl_id}"


def _where(record: Record) -> str:
    """Prefix a refusal with its logical site; the historical test oracle uses "*"."""
    return "" if record.site == "*" else f"{record.site}: "


def _spec(registry: Registry, record: Record) -> ImplSpec:
    where = _where(record)
    if not registry.has_op(record.op):
        raise UnregisteredImpl(
            f"digests.execution: {where}the composition binds op {record.op!r}, which no ops/*/spec.py "
            f"declares; an op with no registry entry has no twin class and no battery"
        )
    op = registry.get_op(record.op)
    spec = op.impls.get(record.impl)
    if spec is None:
        raise UnregisteredImpl(
            f"digests.execution: {where}{record.op} is bound to impl {record.impl!r}, which the registry "
            f"does not declare (registered: {sorted(op.impls)})"
        )
    return spec


def _undeclared_pair(registry: Registry, record: Record) -> bool:
    """Whether the registry declares nothing for this record's ``(op, impl)`` pair."""
    return not (registry.has_op(record.op) and record.impl in registry.get_op(record.op).impls)


def _declared(registry: Registry, record: Record) -> ImplSpec | None:
    """This record's declaration, or ``None`` where the registry deliberately has none.

    TWO admissions, each narrow, each for a different reason.

    ``ops/reference.py`` states every op id in plain torch under impl ids like ``ref.attention``
    that no ``ops/*/spec.py`` declares, and that absence is the point: a reference is readable eager
    torch, not a kernel anyone proved anything about, and declaring it would put it in the same
    vocabulary as the kernels it is a reference FOR. So a record from that provider is admitted with
    no declaration behind it and takes the singleton twin class, which can never compare equal to a
    peer's real kernel.

    :data:`NO_MOVEMENT` is not an impl id at all. It is what a seam records where the placement asks
    for no movement -- the identity, filled rather than left empty so that "no seam here" is a
    statement a peer can read instead of an absence it has to guess at. There is no kernel to look
    up and there must not be one: a registry entry for "moved nothing" would give it a twin class in
    the same vocabulary as the collectives that do move bytes. It takes the singleton class
    ``"{op}:none"``, so an identity can never fold equal to a movement.

    Every other provider refuses, because an impl id with no declaration has no twin class and no
    battery. Note what neither of the two admits: a pair the registry DOES declare is judged normally
    whatever the provider, so the admissions cover the missing declaration and never the caller.
    """
    if record.impl == NO_MOVEMENT:
        return None
    if record.provider == REFERENCE_PROVIDER and _undeclared_pair(registry, record):
        return None
    return _spec(registry, record)


def _plain(value: Any, *, where: str) -> Any:
    """An input's canonical JSON form; tuples become lists, everything else must be plain."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v, where=where) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _plain(v, where=where) for k, v in sorted(value.items())}
    raise UnhashablePin(
        f"digests.execution: input {where} holds {value!r} of type {type(value).__name__}, which has no "
        f"canonical JSON form; an input is a value the two sides compare, so it must be plain data"
    )


def _input_refusal(declared: Any, value: Any) -> str | None:
    """``None`` when ``value`` satisfies the impl's declaration, else why it does not."""
    if declared is ANY:
        return None
    if isinstance(declared, OneOf):
        return None if value in declared else f"the impl declares {declared!r}"
    return f"the impl declares {declared!r}"


def _digested_inputs(record: Record, spec: ImplSpec) -> dict[str, Any]:
    """The declared inputs of ``spec``, read off what the site supplied. Host-added keys never enter."""
    supplied, out = record.inputs, {}
    for key in sorted(spec.inputs):
        if key not in supplied:
            raise MissingInput(
                f"digests.execution: {_where(record)}{record.op}:{spec.impl_id} declares input {key!r} and "
                f"the binding did not supply it (supplied: {sorted(supplied)}). Either the host owes the "
                f"decision or the impl over-declares -- both are the composition being under-specified"
            )
        out[key] = _plain(supplied[key], where=f"{record.op}:{spec.impl_id}.{key}")
    return out


def _undeclared_inputs(record: Record) -> dict[str, Any]:
    """Every value an admitted record with no declaration was built with: with no declaration there
    is no declared-key filter, and such a record carries its caller's own arguments rather than host
    report material."""
    return {key: _plain(record.inputs[key], where=f"{record.op}:{record.impl}.{key}") for key in sorted(record.inputs)}


#: Exclude trainer-only byte movements from the numerical execution digest.
#:
#: The two sequence-parallel seams belong here for the same reason as the other three, and the
#: reason is the deployment: SP is a trainer-side LAYOUT of the residual stream -- each rank holds a
#: token chunk, the mixture gathers the full stream because its weights are replicated, and the
#: scatter hands the chunk back -- chosen for memory and not for arithmetic. A trainer that turns it
#: on must stay bitwise equal to the engine it is compared against, which holds the whole stream and
#: runs neither seam; putting either op in the shared digest would rotate it the moment SP is
#: enabled and refuse every engine in the fleet. The DEGREES themselves are still compared, by
#: ``checks/topology.py``, which judges ``sp`` per side against the qualified envelope.
PLACEMENT_SCOPED: frozenset[str] = frozenset(
    {
        "collectives.tp_copy",
        "collectives.all_gather",
        "collectives.cp_gather",
        "collectives.sp_gather",
        "collectives.sp_scatter",
    }
)


def _numerical_identity(record: Record, spec: ImplSpec | None, registry: Registry) -> dict:
    if spec is None:
        return {"twin_class": f"{record.op}:{record.impl}", "version": record.version}
    if record.version is not None and record.version != spec.version:
        raise Refusal(
            f"digests.execution: {_where(record)}{record.op}:{record.impl} binding version "
            f"{record.version} disagrees with declared version {spec.version}"
        )
    if spec.twin_class:
        # A proof qualifies these concrete recipes. Changing any member's version
        # changes the class identity on both hosts, even when they bind different members.
        versions = {
            impl.impl_id: impl.version
            for impl in registry.get_op(record.op).impls.values()
            if impl.twin_class == spec.twin_class
        }
        return {"twin_class": spec.twin_class, "recipes": dict(sorted(versions.items()))}
    return {"twin_class": twin_class_of(record.op, spec), "version": spec.version}


def _fold(records: Sequence[Record], registry: Registry) -> tuple[dict[str, dict], dict[str, dict]]:
    """Return op->site->entry and site->op->entry without collapsing logical sites."""
    by_op: dict[str, dict] = {}
    by_site: dict[str, dict] = {}
    owners: dict[tuple[str, str], str] = {}
    for record in records:
        if record.provider == TEST_PROVIDER:
            raise SubstitutedImpl(
                f"digests.execution: {_where(record)}{record.op} is served by {record.impl!r} "
                f"under provider {TEST_PROVIDER!r}; a substitution is never a production composition"
            )
        spec = _declared(registry, record)
        identity = _numerical_identity(record, spec, registry)
        inputs = (
            {} if record.owned else (_digested_inputs(record, spec) if spec is not None else _undeclared_inputs(record))
        )
        if record.op in PLACEMENT_SCOPED:
            if spec is not None:
                for key, value in inputs.items():
                    reason = _input_refusal(spec.inputs[key], value)
                    if reason is not None:
                        raise IllegalInput(f"digests.execution: {_where(record)}{record.op}.{key}={value!r}: {reason}")
            continue
        key = (record.site, record.op)
        if record.owned:
            previous = owners.setdefault(key, record.impl)
            if previous != record.impl:
                raise Refusal(
                    f"digests.execution: {_where(record)}{record.op!r} is owned by two bindings "
                    f"naming different impls ({previous!r} and {record.impl!r})"
                )
        entry = {**identity, "inputs": inputs}
        previous = by_site.setdefault(record.site, {}).setdefault(record.op, entry)
        if previous != entry:
            raise Refusal(
                f"digests.execution: {_where(record)}{record.op!r} has conflicting bindings "
                f"({previous} vs {entry}); one logical site must have one numerical identity"
            )
        by_op.setdefault(record.op, {})[record.site] = entry
    return by_op, by_site


def execution_view(source: Sequence[Record], registry: Registry) -> dict[str, dict]:
    """Return ``{op: {logical_site: numerical_identity_and_inputs}}``."""
    view, _ = _fold(source, registry)
    return {op: dict(sorted(sites.items())) for op, sites in sorted(view.items())}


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


def _digest(doc: Any) -> str:
    """The one canonical hash every digest in this module is: sorted keys, no separator padding."""
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _registry(registry: Registry | None) -> Registry:
    if registry is None:
        from ..core.registry_build import build_registry

        return build_registry()
    return registry


def per_op_digests(source: Sequence[Record], registry: Registry | None = None) -> dict[str, str]:
    """Hash each operator across its logical sites for mismatch diagnosis."""
    view, _ = _fold(source, _registry(registry))
    return {op: _digest(entry) for op, entry in sorted(view.items())}


def per_op_precision_digests(precision: Mapping[str, Any]) -> dict[str, str]:
    """Hash each operator precision declaration for mismatch diagnosis."""
    return {op_id: _digest(entry) for op_id, entry in sorted(_precision_view(precision).items())}


def per_site_digests(source: Sequence[Record], registry: Registry | None = None) -> dict[str, str]:
    """Hash each logical site across its bound operators for mismatch diagnosis."""
    _, per_site = _fold(source, _registry(registry))
    return {
        site: _digest(dict(sorted(entries.items())))[:SITE_DIGEST_HEX] for site, entries in sorted(per_site.items())
    }


def _three_way(local: Mapping[str, str], peer: Mapping[str, str]) -> tuple[list[str], list[str], list[str]]:
    """``(differing on both sides, here only, on the peer only)`` over two digest maps."""
    return (
        sorted(key for key in set(local) & set(peer) if local[key] != peer[key]),
        sorted(set(local) - set(peer)),
        sorted(set(peer) - set(local)),
    )


def diff_per_op(local: Mapping[str, str], peer: Mapping[str, str]) -> str:
    """A human sentence naming the ops two :func:`per_op_digests` maps disagree about."""
    if not local or not peer:
        return "neither side reported a per-op breakdown"
    both, only_local, only_peer = _three_way(local, peer)
    parts = []
    if both:
        parts.append(f"differing: {both}")
    if only_local:
        parts.append(f"bound here only: {only_local}")
    if only_peer:
        parts.append(f"bound on the peer only: {only_peer}")
    return "; ".join(parts) or "the per-op breakdowns agree, so the difference is in the precision block"


def diff_per_site(local: Mapping[str, str], peer: Mapping[str, str]) -> str:
    """A human sentence naming the sites two :func:`per_site_digests` maps disagree about.

    The other half of :func:`diff_per_op`'s answer, in the same three-way shape: that one says which
    op, this one says where. A site only one side reports is not automatically wrong -- a pipeline
    peer holds a different stretch of the model -- which is why it is named rather than counted.
    """
    if not local or not peer:
        return "neither side reported a per-site breakdown"
    both, only_local, only_peer = _three_way(local, peer)
    parts = []
    if both:
        parts.append(f"differing sites: {both}")
    if only_local:
        parts.append(f"placed here only: {only_local}")
    if only_peer:
        parts.append(f"placed on the peer only: {only_peer}")
    return "; ".join(parts) or "the per-site breakdowns agree"


def execution_digest(source: Sequence[Record], precision: Mapping[str, Any], registry: Registry | None = None) -> str:
    """Hash the resolved operators and precision settings."""
    doc = {"ops": execution_view(source, _registry(registry)), "precision": _precision_view(precision)}
    return _digest(doc)


def check_inputs(source: Sequence[Record], registry: Registry) -> None:
    """Install-time: every declared input is supplied, and supplied inside the impl's domain.

    Owned ops are checked too: an owned record names an ``(op, impl)`` pair the registry must
    declare, and an owned impl that does not exist is a claim about a kernel nothing can say
    anything about. What this adds over the digest's own fold is the DOMAIN: the digest hashes the
    value a caller supplied, and this judges it, here, where the host is still installing rather
    than at the seam where the peer is waiting.
    """
    for record in source:
        if record.provider == TEST_PROVIDER:
            raise SubstitutedImpl(
                f"digests.execution: {_where(record)}{record.op} is served by {record.impl!r} under provider "
                f"{TEST_PROVIDER!r}; a substitution is never a production composition"
            )
        spec = _declared(registry, record)
        if spec is None or record.owned:
            continue
        for key, declared in sorted(spec.inputs.items()):
            if key not in record.inputs:
                raise MissingInput(
                    f"digests.execution: {_where(record)}{record.op}:{spec.impl_id} declares input {key!r} and "
                    f"the binding did not supply it (supplied: {sorted(record.inputs)})"
                )
            reason = _input_refusal(declared, record.inputs[key])
            if reason is not None:
                raise IllegalInput(
                    f"digests.execution: {_where(record)}{record.op}:{spec.impl_id} supplies "
                    f"{key}={record.inputs[key]!r}, but {reason}"
                )


__all__ = [
    "COLLECTIVES_PROVIDER",
    "NO_MOVEMENT",
    "PLACEMENT_SCOPED",
    "REFERENCE_PROVIDER",
    "SITE_DIGEST_HEX",
    "TEST_PROVIDER",
    "IllegalInput",
    "MissingInput",
    "Record",
    "SubstitutedImpl",
    "UnfilledSlot",
    "UnhashablePin",
    "UnregisteredImpl",
    "check_inputs",
    "diff_per_op",
    "diff_per_site",
    "execution_digest",
    "execution_view",
    "per_op_digests",
    "per_op_precision_digests",
    "per_site_digests",
    "records_from_tree",
    "twin_class_of",
]
