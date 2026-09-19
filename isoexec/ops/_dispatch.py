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

    ``verbs`` is how the seam applies the selected package: ``bind`` rebinds host-table entries,
    ``install`` rebinds module attributes process-wide, and ``()`` means callers only ask
    :func:`selected` (the choice is an object they construct, not an entry). ``archs`` maps arch ->
    ops package, ``None`` being this tree's legacy/reference impls.
    """

    verbs: tuple[str, ...]
    archs: dict[str, str | None]


FAMILIES: dict[str, Family] = {
    "conv": Family(("install",), {"sm90": "conv_sm90", "cpu": None}),
    "gdn": Family((), {"sm90": "gdn_sm90", "cpu": None}),
    "logprobs": Family(("bind", "install"), {"sm90": "logprobs_sm90", "cpu": None}),
    "moe": Family(("bind",), {"sm90": "moe_sm90", "cpu": None}),
    "norms": Family(("bind",), {"sm90": "norms_sm90", "cpu": None}),
    "rope": Family(("bind",), {"sm90": "rope_sm90", "cpu": None}),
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

    The impl ids of ``gdn`` and ``conv`` do not move when their kernels do (the registry's
    single-valued ``twin_class`` cannot say "owns the conv stage, twin of nothing"), so the execution
    digest cannot tell the two compositions apart. This map can, and a peer that reports a different
    resolution -- or none, being an older revision -- refuses at the handshake.
    """
    return {family: selected(family) or "legacy" for family in sorted(FAMILIES)}


__all__ = [
    "ARCH",
    "FAMILIES",
    "ArchSelectionError",
    "Family",
    "bind_arch_impls",
    "install_arch_impls",
    "resolved",
    "selected",
]
