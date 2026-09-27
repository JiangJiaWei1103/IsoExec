"""Family-owned production implementation resolution.

Architecture dispatch and kernel imports happen only when a binding is requested.
Each family returns the shared BoundOp carrier, with implementation identity read
from its selected package and recipe version checked against the registry.
OpTable adds the component's validated numerical settings to that same carrier.
Unsupported requests fail rather than selecting reference arithmetic.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from functools import cache
from types import MappingProxyType
from typing import Any

from ..core.bindings import BoundOp


class ResolutionError(RuntimeError):
    """No implementation of an op id serves the facts it was asked for, on the live arch."""


from ._families import FAMILIES

FAMILY_PACKAGES: Mapping[str, str] = MappingProxyType(
    {prefix: family.package for family in FAMILIES if not family.placement_owned for prefix in family.prefixes}
)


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
            f"ops/reference.py and requires an explicitly selected OpTable(mode='reference')"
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
    """The selected package's callable factories and implementation identities."""
    return package_module(package, "integration")


def provider_of(package: str) -> str:
    """``ops.<package>`` -- the same spelling ``ops/table.accelerator_provider`` answers with."""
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
) -> BoundOp:
    """An :class:`BoundOp` with its version read off the declaration. The one constructor."""
    return BoundOp(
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
        f"{site}: op id {op!r} has no implementation for {dict(asked)!r} on this arch (on offer: {on_offer!r}).{detail}"
    )


def resolve(op: str, *, site: str, **facts: Any) -> BoundOp:
    """The implementation of ``op`` on the live arch, for ``facts``.

    ``facts`` are what the family needs to SELECT -- a norm's gamma convention and its width, a
    rope's constants, a router's mechanics -- and they are named per family in that family's
    ``resolve.py``. They are not the record: what a component supplies and a peer compares is
    ``BoundOp.inputs``, which ``ops/table`` keeps on its own side. A fact that selects and is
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
    "BoundOp",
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
