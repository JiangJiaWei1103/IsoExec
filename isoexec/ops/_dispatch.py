"""Arch selects which kernel package serves each seam; an arch with no row REFUSES.

A proof is arch-scoped (``ImplSpec.supported_archs``), so unproven hardware gets a refusal naming
the arch, never a downgrade to a kernel proved somewhere else. Adding an SM100 seam is one row
in :data:`FAMILIES` plus the package -- the hosts do not change.

A row is a SEAM, not a registry family: one registry family may ship several kernel packages (gdn
ships the scan and the conv; attention ships rope), and a :class:`Family` names one package per
arch. The op ids stay the family's; only the code that computes them is selected here.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from functools import cache

from ..core.arch import ARCH


class ArchSelectionError(RuntimeError):
    """No implementation of a family is proven on the live arch."""


@dataclass(frozen=True)
class Family:
    """One seam's arch table.

    ``verbs`` is how the seam applies the selected package: ``bind`` rebinds host-table entries and
    ``install`` rebinds module attributes process-wide. ``archs`` maps arch ->
    ops package, ``None`` being this tree's legacy/reference impls.
    """

    verbs: tuple[str, ...]
    archs: dict[str, str | None]
    reference_package: str


# One row per SEAM -- per kernel package with a host-facing bind/install verb -- not per registry
# family. The two are no longer the same set: `conv` lives in `ops/gdn/` and `rope` in
# `ops/attention/`, because the ops their kernels consume are gdn's and attention's configuration
# facts. A `Family` names ONE package per arch, so a registry family that ships two kernel packages
# (gdn: the scan and the conv; attention: rope) keeps one row each. The key is the seam's name and
# the value says where that seam's kernels live.
FAMILIES: dict[str, Family] = {
    "conv": Family(("bind", "install"), {"sm90": "gdn.conv_sm90", "cpu": None}, "gdn.conv_sm90"),
    "gdn": Family(("bind",), {"sm90": "gdn.gdn_sm90", "cpu": None}, "gdn.gdn_sm90"),
    "logprobs": Family(("bind",), {"sm90": "logprobs.logprobs_sm90", "cpu": None}, "logprobs.logprobs_sm90"),
    "moe": Family(("bind",), {"sm90": "moe.moe_sm90", "cpu": None}, "moe.moe_sm90"),
    "norms": Family(("bind",), {"sm90": "norms.norms_sm90", "cpu": None}, "norms.norms_sm90"),
    "rope": Family(("bind",), {"sm90": "attention.rope_sm90", "cpu": None}, "attention.rope_sm90"),
}


@cache
def _assert_proven(pkg: str, arch: str) -> None:
    """Refuse a package whose own declarations do not list ``arch``, or declare nothing at all."""
    from ..core.registry import Registry
    from ..core.registry_build import declare_into

    # ONE package's declarations, so this registry is deliberately incomplete -- `conv_sm90`
    # declares one impl of `conv.short`, an op `gdn_sm90` also serves with three more. Scanning
    # `supported_archs` needs no whole-registry view, but `lint` would judge a twin class on the
    # members one package happens to contribute. Lint the BUILT registry.
    reg = declare_into(Registry(), importlib.import_module(f"{__package__}.{pkg}.spec"))
    impls = [(op, impl) for op, spec in reg.ops.items() for impl in spec.impls.values()]
    # Fail closed on nothing to scan. A package that declares no impl of its own would otherwise
    # pass this gate vacuously and run on any arch -- which is what kept the arch-bearing
    # `conv_sm90.short` alive after `conv.short:sm90_cuda_v1` already said the same thing. A kernel
    # package that runs owes one declaration naming the arch it was proved on.
    if not impls:
        raise ArchSelectionError(
            f"ops/{pkg} is selected on arch {arch!r} but its spec.py declares no impl, so nothing "
            f"states which arch its kernels were proved on; declare the impls this package owns"
        )
    unproven = sorted(f"{op}:{impl.impl_id}" for op, impl in impls if arch not in impl.supported_archs)
    if unproven:
        raise ArchSelectionError(
            f"ops/{pkg} is selected on arch {arch!r} but {unproven} declare supported_archs without it; "
            f"rerun the battery on {arch} and widen the declaration -- a proof does not travel between archs"
        )


def selected(family: str) -> str | None:
    """The ops package serving seam ``family`` on the live arch, or ``None`` for the legacy impls."""
    archs = FAMILIES[family].archs
    if ARCH not in archs:
        raise ArchSelectionError(
            f"seam {family!r} has no implementation proven on arch {ARCH!r} (rows: {sorted(archs)}); "
            f"IsoExec refuses rather than running a kernel proved on another arch"
        )
    pkg = archs[ARCH]
    if pkg is not None:
        _assert_proven(pkg, ARCH)
    return pkg


def declarations(family: str):
    """Import declaration metadata without claiming that this CPU/GPU can execute it."""
    pkg = selected(family) or FAMILIES[family].reference_package
    return importlib.import_module(f"{__package__}.{pkg}.spec")


def backend_module(family: str, module: str, *, reference: bool = False):
    """Resolve a seam's module through the architecture table.

    CPU inspection and reference helpers may import the declaration package, just as callers could
    before nesting it. This does not select a GPU implementation on CPU: ``selected`` still returns
    None, and bind/install remain inactive. Unsupported accelerator architectures always refuse.
    """
    pkg = selected(family)
    if pkg is None:
        if not reference:
            raise ArchSelectionError(f"seam {family!r} has no accelerator implementation on arch {ARCH!r}")
        pkg = FAMILIES[family].reference_package
    suffix = f".{module}" if module else ""
    return importlib.import_module(f"{__package__}.{pkg}{suffix}")


def exported(family: str, name: str, exports: dict):
    """Resolve an explicitly declared facade name without importing unrelated kernel modules."""
    if name not in exports:
        raise AttributeError(f"seam {family!r} has no public export {name!r}")
    module, symbol = exports[name]
    provider = backend_module(family, module, reference=True)
    return provider if symbol is None else getattr(provider, symbol)


def facade(family: str, exports: dict, namespace: dict):
    """The ``(__getattr__, __dir__)`` pair an arch-neutral family facade installs.

    Every facade is the same two functions over its own ``_EXPORTS``: a lazy attribute read that
    resolves ONE provider module through the arch table, and a ``dir()`` that lists the declared
    names without resolving any of them. That laziness is the whole point of a facade -- importing
    ``ops.norms`` must select no architecture and touch no device -- and it lives in `exported`,
    which is why this returns closures over it rather than pre-binding anything.

    ``namespace`` is the facade module's own ``globals()``, so ``dir()`` also lists the functions a
    facade defines itself (``ops.gdn.gdn_core`` and friends) as it did when each module spelled the
    pair out.
    """

    def __getattr__(name):
        return exported(family, name, exports)

    def __dir__():
        return sorted(set(namespace) | set(exports))

    return __getattr__, __dir__


def family_impls(module: str, *seams: str, own: tuple = ()):
    """The lazy ``IMPLS`` reader a family's ``spec.py`` installs as its module ``__getattr__``.

    Naming an arch package is not free: it consults :data:`ARCH` and imports that package's
    declarations to check them against it. Doing that at import time would mean that merely
    importing a family -- to read op metadata on a CPU box, or inside the vLLM plugin before a
    device is chosen -- selected an architecture. Deferring it to the first read of ``IMPLS`` keeps
    the cost on the caller who actually wants the declarations.

    ``own`` is what the family declares in its own ``spec.py``, and ``seams`` are the kernel
    packages whose declarations join it, in the order they should be presented. Declarations are
    flat -- each impl names its op and ``Registry.add`` groups them -- so concatenating is the whole
    of the merge, and a family that ships two packages (gdn: the scan and the conv) or declares
    rows of its own beside a seam's (attention: the cores, then rope) says so here in one line.
    """

    def __getattr__(name):
        if name == "IMPLS":
            impls = own
            for seam in seams:
                impls += declarations(seam).IMPLS
            return impls
        raise AttributeError(f"module {module!r} has no attribute {name!r}")

    return __getattr__


def _integration(pkg: str):
    return importlib.import_module(f"{__package__}.{pkg}.integration")


def bind_arch_impls(entries: dict, cfg) -> None:
    """Rebind the table entries the live arch selects. Both hosts call this LAST, so it retags the
    entries their own seams rebuild from scratch."""
    for family, fam in sorted(FAMILIES.items()):
        pkg = selected(family)
        if pkg is not None and "bind" in fam.verbs:
            _integration(pkg).bind(entries, cfg)


def install_arch_impls() -> dict[str, bool]:
    """``{package: active}`` for the seams applied as a module-attribute rebind, not an entry.

    One per-process install point for both runtimes (``runtimes/eager/host.install_trainer_kernels``).
    """
    out: dict[str, bool] = {}
    for family, fam in sorted(FAMILIES.items()):
        pkg = selected(family)
        if pkg is not None and "install" in fam.verbs:
            out[pkg] = bool(_integration(pkg).install())
    return out


def resolved() -> dict[str, str]:
    """``{seam: package or "legacy"}`` -- what this process resolved, COMPARED by check 3.

    The execution digest already names every bound impl; this map also catches a peer that
    resolved a seam differently by override or revision, or reports none, being older.
    """
    return {family: selected(family) or "legacy" for family in sorted(FAMILIES)}


__all__ = [
    "ARCH",
    "FAMILIES",
    "ArchSelectionError",
    "Family",
    "backend_module",
    "bind_arch_impls",
    "declarations",
    "exported",
    "facade",
    "family_impls",
    "install_arch_impls",
    "resolved",
    "selected",
]
