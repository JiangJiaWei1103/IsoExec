"""Declarations for the SwiGLU stage between dense MLP GEMMs, also referenced by MoE recipes.
Unsupported reserved activations remain unregistered."""

from __future__ import annotations

from isoexec.core.registry import ImplSpec

_SM90 = frozenset({"sm90"})

IMPLS: tuple[ImplSpec, ...] = (ImplSpec(op="mlp.act", impl_id="eager", version=1, supported_archs=_SM90),)
