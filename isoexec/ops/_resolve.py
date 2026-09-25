"""Which KERNEL serves an op id on the live arch, asked of the family that owns the op id.

This is the accelerator half of ``isoexec.nn``'s one resolution call. ``nn/_resolve.py`` answers for
a NON-accelerator host out of ``ops/reference.py``; on an arch that has proven kernels it asks
here, and the family answers with the implementation it actually selected.

Four properties, and each one is a defect this tier has already paid for.

**Arch selection happens at the CALL, never at import.** Every entry point below reaches
``ops/_dispatch.selected`` through a function call, and the family modules it imports are imported
inside :func:`resolve`. Importing ``isoexec.ops.norms`` -- or its ``spec.py``, or this module --
selects nothing, loads no kernel and touches no device, which is what keeps the vLLM plugin path and
pre-instance cache planning import-light (``docs/nn-component-api.md`` section 7).

**The impl id is READ OFF what was selected.** Never a literal in a resolver. Where a kernel package
already states its own id -- ``norms_sm90.integration.RMS_IMPL``, ``moe_sm90.integration.IMPL`` --
the resolver reads that attribute, so the id and the callable come out of the same module; where the
process INSTALLS one of several providers, the resolver reads the id back off the installed object
(``ops/mm/trainer.py::mm_impl_id``). That readback is the pattern the whole tier is built on: a
recorded id that was written down beside a callable can drift from it, and one that was read off it
cannot. The ``provider`` field died of exactly that drift.

**The version is READ OFF the declaration.** :func:`declared_version` looks ``(op, impl)`` up in the
built registry. An impl id this tier invented would not be refused by the digest -- it would reach a
peer comparison as a per-op DIFFERENCE -- so a pair nothing declares refuses here, by name, before
anything runs.

**A fact nothing serves REFUSES, by name.** :class:`ResolutionError` names the op, what was asked
and what is on offer -- the same shape ``nn/_resolve.reference_binding`` uses for a norm convention
nothing states. Falling back to a neighbouring implementation is how a model runs plausible numbers
for a different function; the whole slot mechanism exists to make that impossible.

WHAT THIS RETURNS, and why it is not a ``ResolvedOp``. ``ops -> nn`` is a forbidden edge with no
exemption (``checks/lint.py``), so a family cannot name the component tier's record type.
:class:`OpResolution` is the neutral statement of the same four things, and ``nn/_resolve`` is the
one place that turns it into a ``ResolvedOp`` with the caller's own inputs beside it.

WHAT HAPPENS TO ``integration.bind``. The retaggers in ``ops/*/integration.py`` rewrite impl ids on
a host TABLE; the resolvers answer for a component TREE. Both are live and both are the same
statement about the same kernels, which is why every resolver below reads its id from the very
attribute the retagger writes -- ``bind`` and ``resolve`` cannot name different impls for one
selected package without the shared constant changing under both. The retaggers stay for as long as
``runtimes/*/`` assembles an ``OpTable``, and they go with the host tables in migration step 8.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cache
from types import MappingProxyType
from typing import Any


class ResolutionError(RuntimeError):
    """No implementation of an op id serves the facts it was asked for, on the live arch."""


#: ``op-id family prefix -> the ops package whose ``resolve.py`` answers for it``.
#:
#: Not every key is a package of its own, and that is the same statement ``_dispatch.FAMILIES``
#: makes one level down: ``rope.apply`` and ``norms.qk`` are consumed by attention rows and nothing
#: else, and ``conv.short`` by GDN rows and nothing else, so each is answered by the family whose
#: configuration facts its kernels read. ``collectives.*`` is deliberately absent: a collective is a
#: function of a ``Placement``, so ``nn/_seams.py`` builds it from the placement it was handed
#: rather than asking an arch table for a closure somebody else's degree built.
FAMILY_PACKAGES: Mapping[str, str] = MappingProxyType(
    {
        "attention": "attention",
        "conv": "gdn",
        "embed": "embed",
        "gdn": "gdn",
        "logprobs": "logprobs",
        "mlp": "mlp",
        "mm": "mm",
        "moe": "moe",
        "norms": "norms",
        "residual": "residual",
        "rope": "attention",
    }
)


@dataclass(frozen=True)
class OpResolution:
    """One op id, resolved: the implementation, where it came from, and what it also computes.

    ``owns`` is ``{op id: impl id}`` for the OTHER ops this one callable computes -- the GDN core's
    in-kernel l2 norm and gate, the fused q/k-norm-plus-rope kernel's rotation. It is the same
    statement ``OpBinding.owns`` makes on a table binding, and it is on the RESOLUTION rather than
    on the declaration because it is a property of the callable that was selected: the engine's GDN
    core absorbs the convolution and the trainer's does not, and no per-op declaration can be true
    of both (``docs/nn-component-api.md`` section 10).

    ``inputs`` is what the IMPLEMENTATION states about itself, for the declared inputs whose value
    is a property of the kernel rather than of the model -- ``moe.expert_mlp``'s ``act``, which
    names the activation the fused fc1 epilogue runs and which the host table pins as
    ``cuda_silu_mul_v1``. A caller cannot know it without naming the kernel, so the kernel says it,
    for the same reason the impl id is read off the selected package. It is empty for every
    implementation that fixes nothing its declaration calls an input.
    """

    op: str
    impl: str
    version: int | None
    provider: str
    fn: Callable[..., Any]
    owns: Mapping[str, str] = field(default_factory=dict)
    inputs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise TypeError(f"OpResolution({self.op!r}, {self.impl!r}).fn is not callable")
        if not self.op or not self.impl:
            raise ValueError(f"OpResolution needs an op id and an impl id, got {self.op!r}/{self.impl!r}")
        object.__setattr__(self, "owns", MappingProxyType(dict(self.owns)))
        object.__setattr__(self, "inputs", MappingProxyType(dict(self.inputs)))


@cache
def _registry(arch: str):
    """The built registry, per ARCH. Keyed on the arch because that is what it is a function of:
    every family's ``IMPLS`` is the SELECTED package's, so a registry cached across a change of arch
    would answer for declarations the live arch never selected."""
    del arch  # the key, not an argument: `build_registry` reads ARCH through `_dispatch`
    from ..core.registry_build import build_registry

    return build_registry()


def registry():
    """The declarations of the live arch."""
    from . import _dispatch

    return _registry(_dispatch.ARCH)


def declared_version(op: str, impl: str, *, site: str) -> int:
    """The version ``ops/*/spec.py`` declares for ``(op, impl)``, or a refusal naming the pair.

    Read from the declaration rather than restated at the resolver, for the reason
    ``nn/_seams._declared_version`` states: an impl id this tier invented would not be refused by
    the registry, it would reach the peer digest as a per-op DIFFERENCE at a site nobody was looking
    at. A pair nothing declares has no twin class and no battery, so it refuses here.
    """
    reg = registry()
    if reg.has_op(op):
        spec = reg.get_op(op).impls.get(impl)
        if spec is not None:
            return spec.version
    on_offer = sorted(reg.get_op(op).impls) if reg.has_op(op) else []
    raise ResolutionError(
        f"{site}: no ops/*/spec.py declares {op}:{impl} on this arch (declared for {op!r}: {on_offer}); "
        f"an impl id with no declaration behind it has no twin class and no battery, so it would reach "
        f"the peer digest as a difference rather than as a refusal"
    )


def kernel_package(seam: str, *, op: str, site: str) -> str:
    """The ops package ``_dispatch`` selects for ``seam`` on the live arch.

    Refuses the legacy arm (``selected() is None``) rather than answering for it: a seam whose arch
    row names no package has no kernel here, and the caller that reached this module did so because
    the arch says one exists.
    """
    from . import _dispatch

    package = _dispatch.selected(seam)
    if package is None:
        raise ResolutionError(
            f"{site}: seam {seam!r} selects no kernel package on arch {_dispatch.ARCH!r}, so {op!r} has no "
            f"accelerator implementation to resolve; the plain-torch statement of it is "
            f"ops/reference.py, which is what a non-accelerator host resolves"
        )
    return package


def package_module(package: str, module: str):
    """One module of a selected kernel package, imported by the ops root this file lives under.

    Anchored on ``__package__`` rather than spelled ``isoexec.ops.``: a family resolver that wrote
    the root out would be a second statement of where this tree is, and it would be wrong first in
    exactly the case that matters -- a vendored or renamed copy.
    """
    return importlib.import_module(f"{__package__}.{package}.{module}")


def integration(package: str):
    """The selected package's ``integration`` module -- the one that also states the table ids."""
    return package_module(package, "integration")


def provider_of(package: str) -> str:
    """``ops.<package>`` -- the same spelling ``nn/_resolve.accelerator_provider`` answers with."""
    return f"ops.{package}"


def resolution(
    op: str,
    impl: str,
    fn: Callable[..., Any],
    *,
    provider: str,
    site: str,
    owns: Mapping[str, str] | None = None,
    inputs: Mapping[str, Any] | None = None,
) -> OpResolution:
    """An :class:`OpResolution` with its version read off the declaration. The one constructor."""
    return OpResolution(
        op=op,
        impl=impl,
        version=declared_version(op, impl, site=site),
        provider=provider,
        fn=fn,
        owns=owns or {},
        inputs=inputs or {},
    )


def refuse(op: str, *, site: str, asked: Mapping[str, Any], on_offer: Any, why: str = "") -> ResolutionError:
    """The refusal every family raises: the op, what was asked, what is on offer.

    A resolver that answered with a neighbouring implementation instead would run a different
    function over weights that do not mean what it reads them to mean -- plausible numbers, found at
    step 300 rather than at placement. So the shape of a miss is a named refusal, and it is built
    here so every family's reads the same.
    """
    detail = f" {why}" if why else ""
    return ResolutionError(
        f"{site}: op id {op!r} has no implementation for {dict(asked)!r} on this arch "
        f"(on offer: {on_offer!r}).{detail}"
    )


def resolve(op: str, *, site: str, **facts: Any) -> OpResolution:
    """The implementation of ``op`` on the live arch, for ``facts``.

    ``facts`` are what the family needs to SELECT -- a norm's gamma convention and its width, a
    rope's constants, a router's mechanics -- and they are named per family in that family's
    ``resolve.py``. They are not the record: what a component supplies and a peer compares is
    ``ResolvedOp.inputs``, which ``nn/_resolve`` keeps on its own side. A fact that selects and is
    also recorded (``convention``) is passed twice on purpose, because it is doing two jobs.
    """
    family = op.split(".", 1)[0]
    package = FAMILY_PACKAGES.get(family)
    if package is None:
        raise ResolutionError(
            f"{site}: no ops family resolves op id {op!r} (families that do: {sorted(FAMILY_PACKAGES)}); "
            f"a collective is resolved by nn/_seams.py from the placement, not from an arch table"
        )
    module = importlib.import_module(f"{__package__}.{package}.resolve")
    return module.resolve(op, site=site, **facts)


__all__ = [
    "FAMILY_PACKAGES",
    "OpResolution",
    "ResolutionError",
    "declared_version",
    "integration",
    "kernel_package",
    "package_module",
    "provider_of",
    "refuse",
    "registry",
    "resolution",
    "resolve",
]
