"""Compare the operators and numerical settings actually bound by each runtime.

What is folded is a list of RECORDS -- one per ``(site, op)`` pair the composition executes -- and
not the ``OpTable`` a host assembles. The table is still what the shipped hosts build, and
:func:`records_from_table` reads it, so no digest moves; what changes is the SHAPE the fold reads,
and that shape is one a walk of the placed module tree can also produce. A tree knows the thing a
table cannot say: WHICH SITE ran the op. A table states one composition for the whole model, so it
answers ``"*"`` to that question and :func:`per_site_digests` has a single entry; a tree answers a
module path per layer, and the same fold then says not only which op two peers disagree about but
where.

A record carries ``version`` and ``provider`` that nothing hashes. Both ride along for diagnosis
only, and deliberately: the two peers run the same wheel, so the version is the toolchain check's
business rather than this one's, and the provider legitimately differs between a trainer and an
engine computing the same op with the same proven arithmetic. Hashing either would refuse a pair
that agrees on everything the numbers depend on.

:func:`records_from_tree` is the second adapter: the same record shape, read off a PLACED component
tree instead of a table. It is the one that can answer "where", so it is also the one that meets
three statements a table never makes -- a seam recorded as ``"none"`` because the placement asks for
no movement, the two sequence-parallel seam op ids no ``spec.py`` declares yet, and a slot nothing
has filled. Each is settled once, here, and the reasoning is on the function.

The two adapters are not expected to produce IDENTICAL records. A table pins what its own declared
impls need; a component records the caller-supplied values it was BUILT with, and an undeclared
reference impl (which has no declared-key filter) therefore carries the constructor's own arguments
-- the norms' ``eps``, ``row_parallel``'s ``tp``. That difference is legitimate and is stated as a
set in ``tests/test_tree_table_invariant_cpu.py`` rather than absorbed by a tolerance.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..core.bindings import OpTable
from ..core.registry import ANY, ImplSpec, OneOf, Registry
from . import Refusal


class UnregisteredImpl(Refusal):
    """A table binds an op id or an impl id the registry does not declare."""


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


#: The site a record carries when its source states none. An ``OpTable`` is one statement for the
#: whole model -- it cannot say that layer 3's norm differs from layer 4's -- so every record read
#: off one answers ``"*"`` and the whole table is one site.
WHOLE_MODEL_SITE = "*"

#: The provider recorded for a record read off an ``OpTable``: the binding names a callable and an
#: impl id, and the module that holds the statement is the most a table can say about where it came
#: from. Nothing hashes it.
TABLE_PROVIDER = "core.bindings"

#: The provider of the plain-torch statement of an op id (``nn/_resolve.py`` names the same string;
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

#: How ``nn/_slots.py::Unbound.fill_verb`` spells "nothing fills this slot, and that is the answer"
#: -- an ungated row's ``gate``, a GDN row whose core absorbs the convolution. Any other verb is one
#: somebody still owes, which :func:`records_from_tree` refuses rather than folds.
SETTLED_SLOT = "nothing does:"

#: ``per_site`` stays short: ``runtimes/sglang/wrapper.py`` refuses a metadata message longer than
#: its ``truncate_size``, and one site per placed component is many more entries than one op id per
#: op. ``per_op`` is a full digest, because under a pipeline deployment the two peers hold different
#: subsets of sites and the per-op map stops being diagnosis and becomes the compared evidence.
SITE_DIGEST_HEX = 12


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


def records_from_table(table: OpTable, *, provider: str = TABLE_PROVIDER) -> list[Record]:
    """The records an ``OpTable`` states: one per binding, then one per op each binding owns.

    The adapter from the shipped source to the folded one. It emits the pairs in the order the fold
    used to read them off the table -- every ``op_id`` in sorted order, the binding itself before the
    ops it owns -- so the single-owner rule sees the same "previous" owner it always did.

    ``provider`` defaults to :data:`TABLE_PROVIDER` and every shipped host leaves it there, because
    an ``OpBinding`` carries no provider and the module that holds the statement is the most a table
    can say about where it came from. It is a parameter because the ASSEMBLER of a table sometimes
    knows more: ``ops/reference.py`` builds one whose every impl is that module's own plain-torch
    statement, and a caller who states :data:`REFERENCE_PROVIDER` is naming a fact about the table it
    just built, not widening the fold -- the undeclared-reference admission already admits exactly
    those impl ids as classes of one.
    """
    out: list[Record] = []
    for op_id in table.op_ids():
        binding = table[op_id]
        out.append(Record(WHOLE_MODEL_SITE, op_id, binding.impl_id, None, provider, binding.pins))
        for owned_op, owned_impl in sorted(binding.owns.items()):
            out.append(Record(WHOLE_MODEL_SITE, owned_op, owned_impl, None, provider, None))
    return out


def _owned_impl(resolved: Any, op: str, *, site: str, slot: str) -> str:
    """The impl ``resolved``'s callable computes ``op`` with, where ``op`` is not its own op id.

    ``ResolvedOp.ops`` reads the KEYS of ``fn.owns``; this reads the values, which is the part a
    reader cannot derive. Which conv the engine's fused GDN core computes decides the twin class
    ``conv.short`` digests as, and only the stage that was built knows it.
    """
    owns = getattr(resolved.fn, "owns", None)
    if not isinstance(owns, Mapping) or op not in owns:
        raise Refusal(
            f"digests.execution: {site}.{slot}: the stage lists {op!r} among the ops it computes and its "
            f"callable's owns names no impl for it; an owned op with no impl id has no twin class"
        )
    return owns[op]


def records_from_tree(model: Any) -> list[Record]:
    """The records a PLACED component tree states: one per op id each resolved slot owns.

    The site is the module path ``place`` stamped on the component, which is the half of the
    diagnosis an ``OpTable`` cannot give. Within one site a slot that resolves op ``O`` is the OWNER
    record for ``O`` -- it holds the caller-supplied inputs -- and a neighbouring stage that also
    lists ``O`` among the ops it computes is the SAME resolution named a second time, so it is
    checked for agreement and then dropped rather than emitted as an owned record that would state
    an empty input set over the top of the real one. (Qwen3.5's softmax row is the shipped case: the
    ``qk_norm`` slot resolves ``norms.qk`` with its ``eps``, and the ``qk_rope`` stage that runs the
    norm and the rotation as one callable lists it again. A rope package whose kernel spans both
    halves leaves ``qk_norm`` unfilled, and then the owned record is the only one and is correct.)

    TWO STATEMENTS A TABLE NEVER MAKES, and what this adapter does with each.

    1. ``impl="none"`` -- ``nn/_seams.py`` fills a seam slot with the identity and the impl id
       :data:`NO_MOVEMENT` where the placement asks for no movement at all (``tp_copy`` at TP=1).
       It is recorded rather than left empty on purpose, and the fold keeps it a statement: ``"none"``
       is admitted as a DISTINGUISHED NON-IMPL (:func:`_declared` looks up no declaration for it,
       because there is no kernel and a registry entry would put "no movement" in the same
       vocabulary as the movements) and folds to the class of one ``"{op}:none"``. So a peer that
       ran a seam and a peer that did not can never read as equal -- the singleton class of the
       identity is not the class of any kernel. What makes the QUALIFIED trainer-TP=4/engine-TP=8
       pair still compare equal is not the impl id but :data:`PLACEMENT_SCOPED`, which takes the op
       out of the shared digest on BOTH sides, so the two are equal by the scope rule rather than
       by a collision between "moved nothing" and "moved bytes".

    2. an ``Unbound`` slot. ``verify_placed`` reports the slots nothing has filled and the verb that
       fills each, and the distinction it draws is the one that matters here: a verb that begins
       :data:`SETTLED_SLOT` says the configuration leaves the slot empty for good (an ungated row's
       ``gate``, a shared expert's ``row_parallel`` at TP=1), and that site simply runs one op fewer.
       Any other verb -- ``attach_core``, ``apply_placement`` -- names something somebody still owes,
       and folding then would digest a half-installed model and compare it to a peer as though it
       were the composition. So it refuses, by site and slot, before any digest exists.
    """
    from ..nn.inspect import resolved_ops, verify_placed

    for site, unfilled in verify_placed(model).items():
        for slot, verb in unfilled.items():
            if not verb.startswith(SETTLED_SLOT):
                raise UnfilledSlot(
                    f"digests.execution: {site}.{slot} is still unbound and {verb}. A composition is folded "
                    f"after it is installed: an unfilled slot that names a verb is a stage nobody has "
                    f"supplied, and its digest would claim this peer runs an op it cannot call"
                )
    out: list[Record] = []
    for site, slots in resolved_ops(model).items():
        owner_of_op = {resolved.op: (slot, resolved.impl) for slot, resolved in slots.items()}
        for slot, resolved in slots.items():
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
                    # owner. ``version`` is None for the same reason ``records_from_table`` states
                    # none -- it describes the impl id the OWNER names, not this one.
                    out.append(Record(site, op, impl, None, resolved.provider, None))
                elif held[1] != impl:
                    raise Refusal(
                        f"digests.execution: {site}: slot {held[0]!r} resolves {op!r} to impl {held[1]!r} and "
                        f"slot {slot!r}'s stage computes it as {impl!r}; one site computes one op one way"
                    )
    return out


def _records(source: Sequence[Record] | OpTable) -> Sequence[Record]:
    """The records of ``source``. An ``OpTable`` is admitted and adapted, because it is still what
    every shipped host assembles; the placed-tree walk hands in records directly."""
    return records_from_table(source) if isinstance(source, OpTable) else source


def twin_class_of(op_id: str, spec: ImplSpec) -> str:
    """The impl's proven-equal class, or its own singleton class ``"{op}:{impl_id}"``."""
    return spec.twin_class or f"{op_id}:{spec.impl_id}"


def _where(record: Record) -> str:
    """``"{site}: "``, or ``""`` when the source states no site.

    A table is one composition for the whole model, so prefixing every refusal it raises with the
    ``"*"`` placeholder would be noise in front of the only site there is. A tree names the module
    path, and that is precisely the half of the diagnosis the table cannot give, so it is said.
    """
    return "" if record.site == WHOLE_MODEL_SITE else f"{record.site}: "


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
    return {
        key: _plain(record.inputs[key], where=f"{record.op}:{record.impl}.{key}") for key in sorted(record.inputs)
    }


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


def _fold(records: Sequence[Record], registry: Registry) -> tuple[dict[str, dict], dict[str, dict]]:
    """``(the whole view, {site: that site's half of it})`` over ``records``.

    ONE loop, because an owned op is not a special case: a record states an ``(op, impl)`` pair and
    every pair is looked up in the registry the same way. The two results are built in lockstep, so
    a site's digest covers exactly the entries of the whole-model digest that came from it -- a site
    contributing only placement-scoped movement contributes no entry and reports none.

    The whole-model view is ONE entry per op, so two sites that fold to different entries for one op
    are not a view this function can state: the second would silently overwrite the first and the
    digest would report whichever the walk reached last. It refuses instead, naming both sites.
    (This is invisible to an ``OpTable``: every record read off one answers ``"*"``, a dict has one
    binding per op, and ``OpTable``'s constructor already refuses an owned op that is also bound.)
    """
    view: dict[str, dict] = {}
    per_site: dict[str, dict] = {}
    owner_of: dict[str, str] = {}
    site_of: dict[str, str] = {}
    for record in records:
        if record.provider == TEST_PROVIDER:
            raise SubstitutedImpl(
                f"digests.execution: {_where(record)}{record.op} is served by {record.impl!r} under provider "
                f"{TEST_PROVIDER!r}, which is what a slot filled with a bare callable records. A substitution "
                f"is never a production composition, and a digest that carried one would certify a stand-in"
            )
        if record.op in PLACEMENT_SCOPED:
            # Out of the digest, still judged where it exists: a placement's own byte movement is
            # not a fact the two peers must share, but an illegal value is still illegal. An owned
            # one is judged on the record that owns it, which is the record that has the inputs.
            if not record.owned:
                spec = _declared(registry, record)
                if spec is not None:
                    for key, value in _digested_inputs(record, spec).items():
                        reason = _input_refusal(spec.inputs[key], value)
                        if reason is not None:
                            raise IllegalInput(
                                f"digests.execution: {_where(record)}{record.op}.{key}={value!r}: {reason}"
                            )
            continue
        if record.owned:
            # A source's own shape already refuses an owned op that is also bound (``OpTable``'s
            # constructor does), so the only way two owners can collide here is two callables each
            # naming the same op as one it also computes.
            previous = owner_of.get(record.op)
            if previous is not None and previous != record.impl:
                raise Refusal(
                    f"digests.execution: {record.op!r} is owned by two bindings naming different impls "
                    f"({previous!r} and {record.impl!r}); a stage has exactly one owner"
                )
            owner_of[record.op] = record.impl
            spec = _declared(registry, record)
            # An owned op carries no inputs: the caller supplies them to the owner.
            inputs: dict[str, Any] = {}
        else:
            spec = _declared(registry, record)
            inputs = (
                _digested_inputs(record, spec) if spec is not None else _undeclared_inputs(record)
            )
        entry = {
            "twin_class": twin_class_of(record.op, spec) if spec is not None else f"{record.op}:{record.impl}",
            "inputs": inputs,
        }
        first = site_of.get(record.op)
        if first is not None and view[record.op] != entry:
            raise Refusal(
                f"digests.execution: {record.op!r} folds to different records at site {first!r} and site "
                f"{record.site!r} ({view[record.op]} vs {entry}); the whole-model view states one entry "
                f"per op, so two sites that disagree about one op have no single entry to state"
            )
        site_of.setdefault(record.op, record.site)
        view[record.op] = entry
        per_site.setdefault(record.site, {})[record.op] = entry
    return view, per_site


def execution_view(source: Sequence[Record] | OpTable, registry: Registry) -> dict[str, dict]:
    """Describe registered operator equivalence classes and supplied inputs, including fused operations.

    ``{op: {"twin_class", "inputs"}}``, in op-id order. The twin class is what makes a trainer's
    standalone binding and an engine's fused one compare equal when a battery proved they are, and
    the declared inputs are the decisions a caller made that the other side must have made too.
    """
    view, _ = _fold(_records(source), registry)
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


def _digest(doc: Any) -> str:
    """The one canonical hash every digest in this module is: sorted keys, no separator padding."""
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _registry(registry: Registry | None) -> Registry:
    if registry is None:
        from ..core.registry_build import build_registry

        return build_registry()
    return registry


def per_op_digests(source: Sequence[Record] | OpTable, registry: Registry | None = None) -> dict[str, str]:
    """A digest per operator, so an execution mismatch can name the ops it is about.

    A FULL digest rather than a short one. Under a pipeline deployment the two peers hold different
    subsets of sites, so their whole-model digests cannot be equal and this map -- compared on the
    ops both sides actually run -- is the evidence rather than the diagnosis beside it. Evidence is
    not truncated.
    """
    view, _ = _fold(_records(source), _registry(registry))
    return {op: _digest(entry) for op, entry in sorted(view.items())}


def per_op_precision_digests(precision: Mapping[str, Any]) -> dict[str, str]:
    """A digest per operator of the PRECISION block, for the same reason :func:`per_op_digests` exists.

    ``execution_digest`` hashes the ops and the precision together, so under a pipeline deployment --
    where the two peers hold different subsets of sites and that one number cannot be equal -- the
    precision half needs the same per-op breakdown the op half already had, or half the execution
    comparison would simply stop happening. The entries are exactly the rows :func:`_precision_view`
    contributes to ``execution_digest``, hashed one at a time; nothing about the whole-model digest
    moves.
    """
    return {op_id: _digest(entry) for op_id, entry in sorted(_precision_view(precision).items())}


def per_site_digests(source: Sequence[Record] | OpTable, registry: Registry | None = None) -> dict[str, str]:
    """A short digest per site, so an execution mismatch can name WHERE it is, not only which op.

    From an ``OpTable`` this is one entry, ``"*"``: a table states one composition for the whole
    model. It becomes the other half of the diagnosis when the records come off the placed tree,
    where a site is a module path and "layer 37's norm differs" is a sentence a reader can act on.
    """
    _, per_site = _fold(_records(source), _registry(registry))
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


def execution_digest(
    source: Sequence[Record] | OpTable, precision: Mapping[str, Any], registry: Registry | None = None
) -> str:
    """Hash the resolved operators and precision settings."""
    doc = {"ops": execution_view(source, _registry(registry)), "precision": _precision_view(precision)}
    return _digest(doc)


def check_inputs(source: Sequence[Record] | OpTable, registry: Registry) -> None:
    """Install-time: every declared input is supplied, and supplied inside the impl's domain.

    Owned ops are checked too: an owned record names an ``(op, impl)`` pair the registry must
    declare, and an owned impl that does not exist is a claim about a kernel nothing can say
    anything about. What this adds over the digest's own fold is the DOMAIN: the digest hashes the
    value a caller supplied, and this judges it, here, where the host is still installing rather
    than at the seam where the peer is waiting.
    """
    for record in _records(source):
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
    "SETTLED_SLOT",
    "SITE_DIGEST_HEX",
    "TABLE_PROVIDER",
    "TEST_PROVIDER",
    "WHOLE_MODEL_SITE",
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
    "records_from_table",
    "records_from_tree",
    "twin_class_of",
]
