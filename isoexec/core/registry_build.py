"""Assemble the process's op Registry from the per-family ``ops/<family>/_register.py`` modules.

``build_registry`` is the single entry ``checks/execution.py`` consumes -- it is what turns an impl
id in a bound table into a twin class and a declared pin set. The family ``register`` functions reference only registry dataclasses and string ids, never
live kernels, so building a registry stays import-light and works on CPU.
"""

from __future__ import annotations

import importlib

from .registry import Registry

# Families in a fixed order, for deterministic registry construction. Listing a family here makes
# its ops INSTALLED keys that every model manifest must then cover, so "quant" is deliberately
# absent: no current target model executes block-FP8, and naming an impl no fingerprint could
# confirm is worse than leaving the family out.
# Facades register the selected backend's declarations, with CPU-safe metadata inspection.
# Norms precedes rope because the fused q/k norm + rope implementation adds to norms.qk.
# Conv remains absent: it has no independent engine table seam; gdn.core subsumes it.
_FAMILIES = ("mm", "attention", "norms", "rope", "logprobs", "gdn", "moe",
             "collectives", "embed", "residual", "mlp")

# The isoexec package root, derived from this module's name so family imports are absolute: a
# relative import_module here misresolves the level, since the anchor is a module, not a package.
_ISOEXEC_ROOT = __name__.rsplit(".core.", 1)[0]


def build_registry(*, strict: bool = False) -> Registry:
    """Build and validate the Registry; ``strict`` raises on a missing family instead of skipping it."""
    reg = Registry()
    missing = []
    for fam in _FAMILIES:
        try:
            mod = importlib.import_module(f"{_ISOEXEC_ROOT}.ops.{fam}._register")
        except ModuleNotFoundError:
            missing.append(fam)
            continue
        mod.register(reg)
    if strict and missing:
        raise RegistryError_missing(missing)
    reg.assert_subsumption_closed()
    problems = reg.lint()
    if problems:
        from .registry import RegistryError

        raise RegistryError("registry declaration lint failed:\n  " + "\n  ".join(problems))
    return reg


# `_CANONICAL_IMPLS` and `_mark_canonical_routes` stood here: a list of the 22 framework-reference
# impls (eager torch / aten) that carried contract route "canonical" instead of the "protected"
# default every owned provider kept. `route` decided which impls the contract builder treated as
# reference-preserving; nothing else read it, and no check compares it. Both went with the builder
# (M6.4).


def registered_families() -> list:
    """Which families currently have a _register module."""
    present = []
    for fam in _FAMILIES:
        try:
            importlib.import_module(f"{_ISOEXEC_ROOT}.ops.{fam}._register")
            present.append(fam)
        except ModuleNotFoundError:
            pass
    return present


def RegistryError_missing(missing):
    from .registry import RegistryError

    return RegistryError(f"strict build: op families missing a _register module: {missing}")
