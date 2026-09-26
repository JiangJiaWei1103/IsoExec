"""Where a component's STATELESS arithmetic comes from, and when that question is asked.

:func:`resolve` and :class:`OpResolutionError` are re-exported from ``isoexec.nn`` and are public;
the rest of this module -- the arch question, the two providers, their caching -- is the
implementation of that one call and stays private.

Arch selection happens HERE, at ``apply_placement``, and nowhere earlier. Construction registers
parameters on meta and resolves nothing, so a plugin that only needs a model's shapes, and vLLM's
pre-instance cache planning, can build a component without importing a kernel package or touching a
device. Every import in this module is function-local for the same reason: importing
``isoexec.nn`` must not import ``isoexec.ops``.

TWO ARMS, ONE CALL. What serves an op is a property of the live arch, never of the host.
``ops/_dispatch.py`` already states that per family, including the refusal for an arch a family has
no proof on, and this module asks it rather than keeping a second table. Off an accelerator the
provider is ``ops/reference.py``, the plain-torch statement of each op id and the only thing that
can run there; on one, the question goes to ``ops/<family>/resolve.py`` through
``ops/_resolve.resolve``, whose docstring states the four properties the answer has. This module's
job is the seam: which arm answers, what SELECTS, and what is RECORDED.

FACTS SELECT; INPUTS ARE RECORDED. ``facts`` are what a family needs to choose an implementation --
a norm's width, a rope's constants, a router's mechanics. ``inputs`` are the CALLER-SUPPLIED values
the chosen callable was built with, of which a peer comparison reads the subset the SELECTED IMPL
DECLARES (``nn/_slots.py`` says why the rest riding along for diagnosis is sound); an undeclared
pair is read whole, which is what keeps a reference a class of one. A value that is both
(``convention``) is passed as both, on purpose.

The one place the resolution writes into the record is :attr:`OpResolution.inputs`: a declared
input whose VALUE is a property of the selected kernel rather than of the model. ``moe.expert_mlp``
declares ``act`` and its value names the activation the fused fc1 epilogue runs, which no caller
can know without naming the kernel. Those keys win over a caller's copy of the same key, and
nothing else in this module overrides a caller.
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

    ONE seam, deliberately. Every arch-dispatched family already asks ``_dispatch``, so a caller that
    needs to state which arch a composition is being resolved for -- a CPU-reference test on a GPU host,
    most of all -- has one attribute to pin instead of two that can part. Reading ``core.arch.ARCH``
    here as well would make ``selected()`` and this function answer differently under exactly that pin.
    """
    from ..ops import _dispatch

    return _dispatch.ARCH


def accelerator_provider(op: str) -> str | None:
    """The kernel package that serves ``op`` on the live arch, or ``None`` on a non-accelerator host.

    This is the arch-selection call, and the answer is which ARM of :func:`resolve` runs. For an
    arch-dispatched family it is ``ops/_dispatch.selected``, which also refuses a package whose own
    declarations do not list the live arch -- a proof does not travel between archs, and neither does
    this answer. For a family with no arch table there is one implementation and the question is only
    whether this host can run it.

    The string it returns is DIAGNOSIS, not the record: the provider a resolution carries is the
    package the family actually selected, which this function cannot know for a seam that ships several
    (gdn's scan and conv answer to different rows).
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

    ``reference_bindings`` and not ``reference_table``: what this tier needs is a mapping of op id to
    the family's own :class:`~isoexec.ops.binding.ReferenceBinding`. An ``OpTable`` is the HOST TABLE's
    type, and taking it made this tier a consumer of ``core/bindings.py`` -- the carrier the refactor
    exists to delete -- for a ``dict`` with a nicer ``__getitem__``.
    """
    from ..ops.reference import ReferencePlan, reference_bindings

    return reference_bindings(ReferencePlan())


def reference_binding(op: str, *, site: str, convention: str | None = None):
    """The :class:`~isoexec.ops.binding.ReferenceBinding` the arm declares for ``op``, in ``convention``.

    A convention SELECTS. ``ops/norms/reference.py`` states one implementation per convention under a
    norm op id -- ``ref_rms`` and ``ref_rms_zero_centered`` are two functions of the same gamma bytes,
    not one function with a flag -- so the binding that serves a component is the one whose own
    declaration matches what the component holds.

    Selection is not a fallback: a convention nothing states refuses HERE, naming the op, the
    convention asked for and the ones on offer. :func:`resolve` says why that must refuse.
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

    Asked of the BINDING, which is the whole point. ``common/norms.py::check_convention`` asks a
    different question of a different thing -- a CONSTRUCTION-TIME guard over a flat table nobody
    selected from, where "this op is unbound" is a legitimate pass. This one is the post-condition of a
    selection that already refused an unknown convention by name, so an absent declaration here is a
    binding that states nothing, not a table with a hole in it.
    """
    declared = binding.declares.get("convention") if binding.declares else None
    if declared is not None and declared != convention:
        raise OpResolutionError(
            f"{site}: {op}: binding convention {declared!r} != model convention {convention!r}"
        )


def _declaration_admits_convention(op: str, impl: str, convention: str, *, site: str) -> None:
    """The accelerator arm's post-condition: the SELECTED impl's own declaration states ``convention``.

    There is nothing declared on this arm -- a resolution carries a callable and an id, not a table
    entry -- so the thing to compare against is the DECLARATION, which is where an impl states the
    conventions it serves (``ops/*/spec.py``, ``inputs``). Not vacuous even though the family selected
    on the same value: the family's domain is written out in its ``resolve.py`` and the declaration in
    its ``spec.py``, and this is the line that refuses if the two ever part.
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
    that sentence -- it is where the digest reads it (``checks/execution.py::_owned_impl``).

    A SHIM and not an attribute written onto the family's own module-level function: a resolution is a
    per-site answer and must not leave state on a callable the whole process shares. Built only where a
    family states ownership at all, so the ordinary op is handed back untouched.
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

    ``inputs`` are the CALLER-SUPPLIED values -- the component's own constructor arguments that reached
    this callable. A kernel-fixed property belongs in the family's ``spec.py`` and is implied by
    ``(impl, version)``; restating one here is how a declaration and the thing it describes part.

    ``facts`` are what the family needs to CHOOSE, named per family in that family's ``resolve.py``.
    They are a separate argument because a fact that is not also a caller-supplied value must not reach
    the digest: a component's ``hidden`` selects the norm recipe and is not a decision the peer has to
    have made the same way, it is a shape both sides already agree on through the config.

    ``convention`` is both. It SELECTS the implementation -- the one whose own declaration states that
    convention, on either arm -- and is then recorded with the rest of the inputs. Selection cannot
    become a silent fallback: a convention no implementation states refuses by name, in
    :func:`reference_binding` on the reference arm and in the family's ``resolve.py`` on the
    accelerator arm. ``rms`` weights read by an ``rms_zero_centered`` kernel (or the reverse) is the
    +-1 checkpoint-mapping bug class; it produces plausible numbers, so it has to refuse here rather
    than diverge at step 300.

    The post-condition survives the selection and is a different sentence on each arm
    (:func:`_binding_declares_convention`, :func:`_declaration_admits_convention`); both exist because
    the agreement they check is a thing two files state and can lose.

    Checking is not recording, and both are needed. The check is LOCAL, and every ``norms.*`` impl
    declares ``convention`` an input precisely because the peer must have made the same choice: two
    hosts each holding a self-consistent gamma under DIFFERENT conventions each pass their own check
    and disagree by a factor the weights do not carry. So the value goes into ``inputs``, where the
    execution fold reads it.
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
