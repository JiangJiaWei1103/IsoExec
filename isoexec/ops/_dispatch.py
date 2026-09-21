"""Arch selects which kernel package serves each op family; an arch with no row REFUSES.

A proof is arch-scoped (``ImplSpec.supported_archs``), so unproven hardware gets a refusal naming
the arch, never a downgrade to a kernel proved somewhere else. Adding an SM100 family is one row
in :data:`FAMILIES` plus the package -- the hosts do not change.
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
    """One op family's arch table.

    ``verbs`` is how the seam applies the selected package: ``bind`` rebinds host-table entries and
    ``install`` rebinds module attributes process-wide. ``archs`` maps arch ->
    ops package, ``None`` being this tree's legacy/reference impls.
    """

    verbs: tuple[str, ...]
    archs: dict[str, str | None]
    reference_package: str


FAMILIES: dict[str, Family] = {
    "conv": Family(("bind", "install"), {"sm90": "conv.conv_sm90", "cpu": None}, "conv.conv_sm90"),
    "gdn": Family(("bind",), {"sm90": "gdn.gdn_sm90", "cpu": None}, "gdn.gdn_sm90"),
    "logprobs": Family(("bind",), {"sm90": "logprobs.logprobs_sm90", "cpu": None}, "logprobs.logprobs_sm90"),
    "moe": Family(("bind",), {"sm90": "moe.moe_sm90", "cpu": None}, "moe.moe_sm90"),
    "norms": Family(("bind",), {"sm90": "norms.norms_sm90", "cpu": None}, "norms.norms_sm90"),
    "rope": Family(("bind",), {"sm90": "rope.rope_sm90", "cpu": None}, "rope.rope_sm90"),
}


@cache
def _assert_proven(pkg: str, arch: str) -> None:
    """Refuse a package whose own declarations do not list ``arch``."""
    from ..core.registry import Registry

    reg = Registry()
    importlib.import_module(f"{__package__}.{pkg}._register").register(reg)
    unproven = sorted(
        f"{op}:{impl.impl_id}"
        for op, spec in reg.ops.items()
        for impl in spec.impls.values()
        if arch not in impl.supported_archs
    )
    if unproven:
        raise ArchSelectionError(
            f"ops/{pkg} is selected on arch {arch!r} but {unproven} declare supported_archs without it; "
            f"rerun the battery on {arch} and widen the declaration -- a proof does not travel between archs"
        )


def selected(family: str) -> str | None:
    """The ops package serving ``family`` on the live arch, or ``None`` for the legacy impls."""
    archs = FAMILIES[family].archs
    if ARCH not in archs:
        raise ArchSelectionError(
            f"op family {family!r} has no implementation proven on arch {ARCH!r} (rows: {sorted(archs)}); "
            f"IsoExec refuses rather than running a kernel proved on another arch"
        )
    pkg = archs[ARCH]
    if pkg is not None:
        _assert_proven(pkg, ARCH)
    return pkg


def declarations(family: str):
    """Import declaration metadata without claiming that this CPU/GPU can execute it."""
    pkg = selected(family) or FAMILIES[family].reference_package
    return importlib.import_module(f"{__package__}.{pkg}._register")


def backend_module(family: str, module: str, *, reference: bool = False):
    """Resolve a family module through the architecture table.

    CPU inspection and reference helpers may import the declaration package, just as callers could
    before nesting it. This does not select a GPU implementation on CPU: ``selected`` still returns
    None, and bind/install remain inactive. Unsupported accelerator architectures always refuse.
    """
    pkg = selected(family)
    if pkg is None:
        if not reference:
            raise ArchSelectionError(f"op family {family!r} has no accelerator implementation on arch {ARCH!r}")
        pkg = FAMILIES[family].reference_package
    suffix = f".{module}" if module else ""
    return importlib.import_module(f"{__package__}.{pkg}{suffix}")


def exported(family: str, name: str, exports: dict):
    """Resolve an explicitly declared facade name without importing unrelated kernel modules."""
    if name not in exports:
        raise AttributeError(f"op family {family!r} has no public export {name!r}")
    module, symbol = exports[name]
    provider = backend_module(family, module, reference=True)
    return provider if symbol is None else getattr(provider, symbol)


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
    """``{package: active}`` for the families whose seam is a module-attribute rebind, not an entry.

    One per-process install point for both runtimes (``runtimes/eager/host.install_trainer_kernels``).
    """
    out: dict[str, bool] = {}
    for family, fam in sorted(FAMILIES.items()):
        pkg = selected(family)
        if pkg is not None and "install" in fam.verbs:
            out[pkg] = bool(_integration(pkg).install())
    return out


def resolved() -> dict[str, str]:
    """``{family: package or "legacy"}`` -- what this process resolved, COMPARED by check 3.

    The execution digest already names every family's impl; this map also catches a peer that
    resolved a family differently by override or revision, or reports none, being older.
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
    "install_arch_impls",
    "resolved",
    "selected",
]
