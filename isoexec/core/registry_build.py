"""Assemble the process's op Registry from the per-family ``ops/<family>/spec.py`` modules.

``build_registry`` is the single entry ``checks/execution.py`` consumes -- it is what turns an impl
id in a bound table into a twin class and a declared input set. A family's declarations reference only
registry dataclasses and string ids, never live kernels, so building a registry stays import-light
and works on CPU.

Every family exposes a module-level ``IMPLS`` tuple that ``Registry.add`` groups; that is the only
declaration shape there is.
"""

from __future__ import annotations

import importlib

from .registry import Registry, RegistryError

# Keep the catalog import independent of the installed package name.
_ISOEXEC_ROOT = __name__.rsplit(".core.", 1)[0]
_FAMILIES = tuple(f.package for f in importlib.import_module(f"{_ISOEXEC_ROOT}.ops._families").FAMILIES)


def declare_into(reg: Registry, mod) -> Registry:
    """Add one ``spec`` module's ``IMPLS`` to ``reg``.

    Reading ``IMPLS`` is what triggers a family forwarder's arch selection, so this is also the
    point at which a family resolves -- deliberately here, at build time, and not at import.

    The read is a plain attribute access, never ``getattr(mod, "IMPLS", ...)``: a forwarder
    SYNTHESISES the name through ``__getattr__``, so a default would swallow whatever the
    arch-package chain behind it raised and report the forwarder as the module with no attribute.
    """
    reg.add(*mod.IMPLS)
    return reg


def build_registry(*, strict: bool = True) -> Registry:
    """Build and validate the Registry; ``strict`` raises on a missing family instead of skipping it."""
    reg = Registry()
    missing = []
    for fam in _FAMILIES:
        try:
            mod = importlib.import_module(f"{_ISOEXEC_ROOT}.ops.{fam}.spec")
        except ModuleNotFoundError as exc:
            if exc.name not in (f"{_ISOEXEC_ROOT}.ops.{fam}", f"{_ISOEXEC_ROOT}.ops.{fam}.spec"):
                raise
            missing.append(fam)
            continue
        declare_into(reg, mod)
    if strict and missing:
        raise RegistryError(f"strict build: op families missing a spec module: {missing}")
    problems = reg.lint()
    if problems:
        raise RegistryError("registry declaration lint failed:\n  " + "\n  ".join(problems))
    return reg


# No impl carries a contract "route" any more: `route` was read only by the contract builder, which
# is gone, and no check compares it.
