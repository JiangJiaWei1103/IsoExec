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

# Families in a fixed order, for deterministic registry construction. This tuple IS the set of
# `ops/<family>/spec.py` declaration modules; listing a family here makes its ops INSTALLED keys
# that every model manifest must then cover, so "quant" is deliberately absent: no current target
# model executes block-FP8, and naming an impl no fingerprint could confirm is worse than leaving
# the family out.
# Facades register the selected backend's declarations, with CPU-safe metadata inspection.
# "rope" and "conv" are absent because they are not families: `rope.apply` and `norms.qk` are
# consumed only by attention and `conv.short` only by gdn, so each is declared by the family whose
# configuration facts its kernels read (ops/attention/spec.py, ops/gdn/spec.py) and each family's
# spec unions the arch packages it ships. They remain rows in `ops/_dispatch.FAMILIES`, which
# selects kernel packages rather than declaring ops.
# Norms precedes attention so that `norms.qk` lists the eager reference before the fused q/k recipe
# rope_sm90 contributes. Flat declarations merge regardless of family order, so this fixes
# presentation, not correctness -- `Registry.add` groups on the op each impl names and extends
# whatever is there.
_FAMILIES = ("mm", "norms", "attention", "logprobs", "gdn", "moe",
             "collectives", "embed", "residual", "mlp")

# The isoexec package root, derived from this module's name so family imports are absolute: a
# relative import_module here misresolves the level, since the anchor is a module, not a package.
_ISOEXEC_ROOT = __name__.rsplit(".core.", 1)[0]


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


def build_registry(*, strict: bool = False) -> Registry:
    """Build and validate the Registry; ``strict`` raises on a missing family instead of skipping it."""
    reg = Registry()
    missing = []
    for fam in _FAMILIES:
        try:
            mod = importlib.import_module(f"{_ISOEXEC_ROOT}.ops.{fam}.spec")
        except ModuleNotFoundError:
            missing.append(fam)
            continue
        declare_into(reg, mod)
    if strict and missing:
        raise RegistryError(f"strict build: op families missing a spec module: {missing}")
    problems = reg.lint()
    if problems:
        raise RegistryError("registry declaration lint failed:\n  " + "\n  ".join(problems))
    return reg


# `_CANONICAL_IMPLS` and `_mark_canonical_routes` stood here: a list of the 22 framework-reference
# impls (eager torch / aten) that carried contract route "canonical" instead of the "protected"
# default every owned provider kept. `route` decided which impls the contract builder treated as
# reference-preserving; nothing else read it, and no check compares it. Both went with the builder
# (M6.4).

