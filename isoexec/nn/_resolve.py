"""Where a component's STATELESS arithmetic comes from, and when that question is asked.

:func:`resolve` and :class:`OpResolutionError` are re-exported from ``isoexec.nn`` and are public:
an author writing a component this tier does not ship needs one honest way to fill a slot, and the
package docstring says what the alternatives to giving them one turned out to be. The rest of this
module -- the arch question, the two providers, their caching -- is the implementation of that one
call and stays private.

Arch selection happens HERE -- at ``apply_placement`` -- and nowhere earlier. Construction registers
parameters on meta and resolves nothing, so a plugin that only needs a model's shapes, and vLLM's
pre-instance cache planning, can build a component without importing a kernel package or touching a
device. Every entry point in this module is reached through a function call, and the imports it
needs are function-local for the same reason: importing ``isoexec.nn`` must not import ``isoexec.ops``.

TWO ARMS, ONE CALL
==================

What serves an op is a property of the live arch, never of the host. ``ops/_dispatch.py`` already
states that per family, including the refusal for an arch a family has no proof on, and this module
asks it rather than keeping a second table.

On a NON-ACCELERATOR host no kernel package is selected and the provider is ``ops/reference.py``
-- the plain-torch statement of each op id, assembled from the same nine families the accelerator
arm asks (each states its own in ``ops/<family>/reference.py``). It is what the L0/L1 CPU tests
compare against and the only thing that can run there.

On an ACCELERATOR the question goes to the family that owns the op id: ``ops/<family>/resolve.py``,
through ``ops/_resolve.resolve``. That module's docstring states the four properties the answer has
(arch selection at the call, the impl id read off what was selected, the version read off the
declaration, a refusal by name for facts nothing serves). This module's job is the seam: it decides
WHICH arm answers, hands the family the facts that SELECT, and keeps the record of what the caller
SUPPLIED on its own side.

This is migration step 2 of ``docs/nn-component-api.md`` section 9. Before it landed the accelerator
arm was a refusal by name, because silently handing a CPU reference to a machine that has a proven
kernel is exactly the "silent production fallback" the slot mechanism exists to make impossible.
The refusal is still there -- it is now the family's, for a set of facts nothing implements, and it
still names the op, what was asked and what is on offer.

FACTS SELECT; INPUTS ARE RECORDED
=================================

``facts`` are what a family needs to choose an implementation -- a norm's width, a rope's constants,
a router's mechanics. ``inputs`` are the CALLER-SUPPLIED values the chosen callable was built with.
Of those, what a peer comparison actually reads is the subset the SELECTED IMPL DECLARES (the rest
rides along for diagnosis, and ``nn/_slots.py`` says which is which and why the difference is
sound); an undeclared pair is read whole, which is what keeps a reference a class of one. They are
separate arguments from ``facts`` because they are separate questions, and a value that is both
(``convention``) is passed as both, on purpose.

The one place the resolution writes into the record is :attr:`OpResolution.inputs`: the declared
inputs whose VALUE is a property of the selected kernel rather than of the model. ``moe.expert_mlp``
declares ``act`` and its value names the activation the fused fc1 epilogue runs, which no caller can
know without naming the kernel -- so the kernel says it, for the same reason the impl id is read off
the selected package rather than written down beside it. Those keys win over a caller's copy of the
same key, and there is nothing else in this module that overrides a caller.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from ._slots import ResolvedOp

#: The provider of the plain-torch statement of an op id.
REFERENCE_PROVIDER = "ops.reference"


class OpResolutionError(RuntimeError):
    """An op id the nn tier cannot resolve on the live arch."""


def live_arch() -> str:
    """The arch this tier resolves against: ``ops/_dispatch.ARCH``, read off that module.

    ONE seam, deliberately. ``ops/_dispatch`` binds ``core.arch.ARCH`` into its own namespace and
    every arch-dispatched family already asks it, so a caller that needs to state which arch a
    composition is being resolved for -- a CPU-reference test on a GPU host, most of all -- has one
    attribute to pin instead of two that can part. Reading ``core.arch.ARCH`` here as well would
    make ``selected()`` and this function answer differently under exactly that pin, which is the
    silent half-pinned composition the seam exists to prevent.
    """
    from ..ops import _dispatch

    return _dispatch.ARCH


def accelerator_provider(op: str) -> str | None:
    """The kernel package that serves ``op`` on the live arch, or ``None`` on a non-accelerator host.

    This is the arch-selection call, and the answer is which ARM of :func:`resolve` runs. For an
    arch-dispatched family it is ``ops/_dispatch.selected``, which also refuses a package whose own
    declarations do not list the live arch -- a proof does not travel between archs, and neither
    does this answer. For a family with no arch table (``mm``, ``attention.*``, ``residual.*``,
    ``embed.*``, ``mlp.*``) there is one implementation and the question is only whether this host
    can run it.

    The string it returns is DIAGNOSIS, not the record: the provider a resolution carries is the
    package the family actually selected, which the family states and this function cannot know for
    a seam that ships several (gdn's scan and conv answer to different rows).
    """
    from ..core.arch import is_accelerator_arch
    from ..ops import _dispatch

    family = op.split(".", 1)[0]
    if family in _dispatch.FAMILIES:
        package = _dispatch.selected(family)
        return None if package is None else f"ops.{package}"
    return f"ops.{family}" if is_accelerator_arch(live_arch()) else None


@lru_cache(maxsize=1)
def _reference():
    """The plain-torch bindings, built once. ``ops/reference.py`` is pure and stateless.

    ``reference_bindings`` and not ``reference_table``: what this tier needs is a mapping of op id
    to the family's own :class:`~isoexec.ops.binding.ReferenceBinding`, and an ``OpTable`` is the
    HOST TABLE's type -- the flat mapping a ``common/Stack`` module looks its ops up in, with a
    single-ownership invariant and a ``require`` lookup a component has no use for. Taking the table
    made this tier a consumer of ``core/bindings.py``, the carrier the refactor exists to delete,
    for a ``dict`` with a nicer ``__getitem__``. ``ops/reference.py::reference_table`` still builds
    one, by conversion, for the tiers still on the Stack.
    """
    from ..ops.reference import ReferencePlan, reference_bindings

    return reference_bindings(ReferencePlan())


def reference_binding(op: str, *, site: str, convention: str | None = None):
    """The :class:`~isoexec.ops.binding.ReferenceBinding` the arm declares for ``op``, in ``convention``.

    A convention SELECTS. ``ops/norms/reference.py`` states one implementation per convention under
    a norm op id -- ``ref_rms`` and ``ref_rms_zero_centered`` are two functions of the same gamma
    bytes, not one function with a flag -- so the binding that serves a component is the one whose
    own declaration matches what the component holds, and picking it is a lookup rather than a test
    of the single entry that happened to be in the flat table.

    Selection is not a fallback. An op id that states conventions and states none of them as the one
    asked for refuses HERE, naming the op, the convention asked for and the ones on offer, because
    the alternative is running a different function over weights that do not mean what it reads them
    to mean -- the +-1 checkpoint-mapping bug class, which produces plausible numbers. An op id that
    states no conventions at all is looked up in the flat table as before, and ``resolve``'s
    post-condition still compares whatever comes back against what was asked for.
    """
    from ..ops.norms.reference import NORM_CONVENTIONS

    if convention is not None and op in NORM_CONVENTIONS:
        variants = NORM_CONVENTIONS[op]
        if convention not in variants:
            raise OpResolutionError(
                f"{site}: op id {op!r} has no reference binding in norm convention {convention!r} "
                f"(on offer: {tuple(variants)}). ops/norms/reference.py states one implementation per "
                f"convention and isoexec.nn.resolve selects between them; a convention nothing "
                f"states is a different function, not a fallback to the one that is bound."
            )
        return variants[convention]
    bound = _reference()
    if op not in bound:
        raise OpResolutionError(f"{site}: no reference binding for op id {op!r} (bound: {tuple(sorted(bound))})")
    return bound[op]


def _binding_declares_convention(binding, op: str, convention: str, *, site: str) -> None:
    """The reference arm's post-condition: the SELECTED binding declares ``convention`` itself.

    Asked of the BINDING, which is the whole point. It used to be asked of
    ``common/norms.py::check_convention``, whose signature takes an ``OpTable`` and reads one entry
    out of it -- so this tier wrapped the single binding it was already holding in a throwaway
    ``OpTable({op: binding})`` to satisfy a shape, importing the package it replaces and the carrier
    the refactor exists to delete in order to compare one string against another. Two sentences were
    hiding in one function. ``common/``'s is a CONSTRUCTION-TIME guard over a flat table nobody
    selected from, where "this op is unbound" is a legitimate pass; this one is the post-condition of
    a selection that already refused an unknown convention by name, so an absent declaration here is
    a binding that states nothing, not a table with a hole in it. They are stated separately now,
    each where its mechanism is, and ``common/norms.py`` is untouched for its own four callers.

    The refusal is the same one, in the same words, for the same reason: ``rms`` weights read by an
    ``rms_zero_centered`` kernel is the +-1 checkpoint-mapping bug class, which produces plausible
    numbers and so has to refuse at construction rather than diverge at step 300.
    """
    declared = binding.declares.get("convention") if binding.declares else None
    if declared is not None and declared != convention:
        raise OpResolutionError(
            f"{site}: {op}: binding convention {declared!r} != model convention {convention!r}"
        )


def _declaration_admits_convention(op: str, impl: str, convention: str, *, site: str) -> None:
    """The accelerator arm's post-condition: the SELECTED impl's own declaration states ``convention``.

    :func:`_binding_declares_convention` is what the reference arm runs, and it compares the
    constructor's value against what the binding declares. There is nothing declared on the
    accelerator arm -- a resolution carries a callable and an id, not a table entry -- so the thing
    to compare against is the DECLARATION, which is where an impl states the conventions it serves
    (``ops/*/spec.py``, ``inputs``). It is not vacuous even though the family selected on the same
    value: the family's domain is written out in its ``resolve.py`` and the declaration is written
    out in its ``spec.py``, and this is the line that refuses if the two ever part.
    """
    from ..core.registry import OneOf
    from ..ops._resolve import registry

    reg = registry()
    if not reg.has_op(op):
        return
    spec = reg.get_op(op).impls.get(impl)
    declared = None if spec is None else spec.inputs.get("convention")
    if isinstance(declared, OneOf) and convention not in declared:
        raise OpResolutionError(
            f"{site}: {op}:{impl} was selected for norm convention {convention!r} and its declaration "
            f"states {declared!r}; the family's resolver and its spec.py disagree about which "
            f"conventions this kernel serves, and a gamma read under the wrong one produces plausible "
            f"numbers rather than an error"
        )


def _owning(fn: Any, owns: Mapping[str, str]) -> Any:
    """``fn``, carrying the resolver's ``{op id: impl id}`` statement about what it computes.

    :attr:`ResolvedOp.owns` is a property over ``fn.owns`` because the callable is the ONE home for
    that sentence -- it is where the digest reads it (``checks/execution.py::_owned_impl``) -- so
    the two resolvers that have something to say (the GDN scan's in-kernel norm and gate, the fused
    q/k-norm-plus-rope kernel's rotation) must say it there rather than on a second field beside it.

    A SHIM and not an attribute written onto the family's own module-level function: a resolution is
    a per-site answer and must not leave state on a callable the whole process shares. The shim is
    built only where a family states ownership at all, so the ordinary op -- which is every op whose
    tree binding and host binding are literally the same object -- is handed back untouched.
    """
    if not owns or getattr(fn, "owns", None) == owns:
        return fn

    @functools.wraps(fn)
    def stage(*args: Any, **kwargs: Any):
        return fn(*args, **kwargs)

    # ``wraps`` carries the wrapped function's own attributes and its ``__wrapped__`` link, so the
    # two questions this tier asks OF A CALLABLE still reach the real one: ``inspect.signature``
    # (``_seams.accepts_kw``, which decides whether a binding exposes a seam) and the per-kernel
    # flags a component reads off it (``positions_only``, ``supports_compact_root``).
    stage.owns = dict(owns)
    return stage


def _accelerator(
    op: str, *, site: str, recorded: dict[str, Any], convention: str | None, facts: Mapping[str, Any] | None
) -> ResolvedOp:
    """The family's answer, turned into this tier's record. See the module docstring."""
    from ..ops import _resolve as ops_resolve

    selectors = dict(facts or {})
    if convention is not None:
        selectors["convention"] = convention
    try:
        resolved = ops_resolve.resolve(op, site=site, **selectors)
    except ops_resolve.ResolutionError as exc:
        raise OpResolutionError(str(exc)) from None
    if convention is not None:
        _declaration_admits_convention(resolved.op, resolved.impl, convention, site=site)
        recorded["convention"] = convention
    # The implementation's own statement of a declared input it FIXES, over the caller's copy of
    # the same key. Nothing else in this module overrides a caller; see the module docstring.
    recorded.update(resolved.inputs)
    fn = _owning(resolved.fn, resolved.owns)
    return ResolvedOp(resolved.op, resolved.impl, resolved.version, resolved.provider, recorded, fn)


def resolve(
    op: str,
    *,
    site: str,
    inputs: Mapping[str, Any] | None = None,
    convention: str | None = None,
    facts: Mapping[str, Any] | None = None,
) -> ResolvedOp:
    """The stateless op ``op``, resolved for the live arch, recorded with the values it was built with.

    ``inputs`` are the CALLER-SUPPLIED values -- the component's own constructor arguments that
    reached this callable. A kernel-fixed property belongs in the family's ``spec.py`` and is implied
    by ``(impl, version)``; restating one here is how a declaration and the thing it describes part.

    ``facts`` are what the family needs to CHOOSE, and they are named per family in that family's
    ``resolve.py`` -- a norm's ``width``, a rope's ``style`` / ``rotary_dim`` / ``theta``, a
    router's ``routing``. They are a separate argument from ``inputs`` because they answer a
    different question, and because a fact that is not also a caller-supplied value must not reach
    the digest: a component's ``hidden`` selects the norm recipe and is not a decision the peer has
    to have made the same way, it is a shape both sides already agree on through the config.

    ``convention`` is the model's norm convention, and it is both. It SELECTS the implementation --
    the one whose own declaration states that convention, on either arm -- and is then recorded with
    the rest of the inputs. Selecting rather than checking one fixed entry is the shape this tier
    owes the contract: the convention is already an ``inputs`` key the peer comparison reads
    (``ResolvedOp.inputs`` carries it, ``checks/execution.py`` digests it as a declared input), and
    a value the contract already treats as a selector should select.

    Selection cannot become a silent fallback on either arm: a convention no implementation states
    refuses by name, naming the op, the convention asked for and the ones on offer -- in
    :func:`reference_binding` on the reference arm, in the family's ``resolve.py`` on the
    accelerator arm. ``rms`` weights read by an ``rms_zero_centered`` kernel (or the reverse) is the
    +-1 checkpoint-mapping bug class; it produces plausible numbers, so it has to refuse here rather
    than diverge at step 300.

    The post-condition survives the selection, and it is a different sentence on each arm.
    :func:`_binding_declares_convention` compares the constructor's value against what the reference
    binding DECLARES; :func:`_declaration_admits_convention` compares it against the selected
    kernel's own declaration.
    Both are satisfied by construction when the resolver and the declaration agree, and both exist
    because that agreement is a thing two files state and can lose.

    Checking it is not the same as recording it, and both are needed. The check is LOCAL -- it
    compares this rank's constructor value against this rank's implementation -- and every
    ``norms.*`` impl declares ``convention`` an input precisely because the peer must have made the
    same choice: two hosts that each hold a self-consistent gamma under DIFFERENT conventions each
    pass their own check and disagree by a factor the weights do not carry. So the value goes into
    ``inputs``, where the execution fold reads it; a record that omitted it would refuse as a
    ``MissingInput`` against any impl that declares it, and that refusal is the composition saying
    the decision was skipped.
    """
    recorded = dict(inputs or {})
    if accelerator_provider(op) is not None:
        return _accelerator(op, site=site, recorded=recorded, convention=convention, facts=facts)
    binding = reference_binding(op, site=site, convention=convention)
    if convention is not None:
        # The POST-condition of the selection above, not a second selection. See the docstring.
        _binding_declares_convention(binding, op, convention, site=site)
        recorded["convention"] = convention
    # ``ReferenceBinding.owns`` lists the OTHER ops the callable computes; a resolution states the
    # whole set, its own included, so both arms answer the same shape. See ``ResolvedOp.owns``.
    owns = {op: binding.impl_id, **dict(binding.owns)} if binding.owns else {}
    return ResolvedOp(op, binding.impl_id, None, REFERENCE_PROVIDER, recorded, _owning(binding.fn, owns))


__all__ = [
    "REFERENCE_PROVIDER",
    "OpResolutionError",
    "accelerator_provider",
    "live_arch",
    "reference_binding",
    "resolve",
]
