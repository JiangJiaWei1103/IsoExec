"""Select architecture-proven kernel packages for each operation group, refusing unsupported accelerators.
A registry family may use several packages; metadata and facade exports resolve lazily."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from functools import cache

from isoexec.core.arch import ARCH


class ArchSelectionError(RuntimeError):
    """No implementation of a family is proven on the live arch."""


@dataclass(frozen=True)
class Family:
    """One seam's arch table.

    ``verbs`` lists setup actions: ``install`` attaches process-wide kernel adapters. ``archs`` maps arch ->
    ops package, ``None`` being this tree's reference declarations.
    """

    verbs: tuple[str, ...]
    archs: dict[str, str | None]
    reference_package: str


# One row per kernel package; a registry family may have several architecture-selected packages.
FAMILIES: dict[str, Family] = {
    "conv": Family(("install",), {"sm90": "gdn.conv_sm90", "cpu": None}, "gdn.conv_sm90"),
    "gdn": Family((), {"sm90": "gdn.gdn_cpr_sm90", "cpu": None}, "gdn.gdn_cpr_sm90"),
    "logprobs": Family((), {"sm90": "logprobs.logprobs_sm90", "cpu": None}, "logprobs.logprobs_sm90"),
    "moe": Family((), {"sm90": "moe.moe_sm90", "cpu": None}, "moe.moe_sm90"),
    "norms": Family((), {"sm90": "norms.norms_sm90", "cpu": None}, "norms.norms_sm90"),
    "rope": Family((), {"sm90": "attention.rope_sm90", "cpu": None}, "attention.rope_sm90"),
}


@cache
def _assert_proven(pkg: str, arch: str) -> None:
    """Refuse a package whose own declarations do not list ``arch``, or declare nothing at all."""
    from isoexec.core.registry import Registry
    from isoexec.core.registry_build import declare_into

    # Check only this package's architecture evidence; twin-class lint needs the complete registry.
    reg = declare_into(Registry(), importlib.import_module(f"{__package__}.{pkg}.spec"))
    impls = [(op, impl) for op, spec in reg.ops.items() for impl in spec.impls.values()]
    # Require at least one declaration so an empty package cannot pass vacuously.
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
    """The ops package serving seam ``family`` on the live arch, or ``None`` without a production kernel."""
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
    None, and installation remains inactive. Unsupported accelerator architectures always refuse.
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
    """Return lazy (__getattr__, __dir__) closures for a facade's declared exports.
    Attribute access resolves one provider; dir also includes names in the facade's namespace without selecting an arch."""

    def __getattr__(name):
        return exported(family, name, exports)

    def __dir__():
        return sorted(set(namespace) | set(exports))

    return __getattr__, __dir__


def family_impls(module: str, *seams: str, own: tuple = ()):
    """Build a lazy IMPLS reader combining family declarations with the listed kernel packages in order.
    Deferring architecture resolution until the read keeps metadata imports device-independent."""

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
    "declarations",
    "exported",
    "facade",
    "family_impls",
    "install_arch_impls",
    "resolved",
    "selected",
]
