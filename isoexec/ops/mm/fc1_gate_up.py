"""A dense MLP's gate/up pair as one launch, on the archs that have a kernel for it.

Runtime adapters ask here, so they never name an arch package. The provider exposes ``serves(x, gate, up)``,
``launch(x, gate, up)`` for a call it has just accepted, and ``extension()``; see ``mm_sm90/ops.py`` for the arithmetic it shares with the
Triton kernel, and ``mm_sm90/spec.py`` for the impl id and twin class ``binding`` records.
"""

from __future__ import annotations


def provider():
    """The live arch's module for the pair, or ``None`` where no kernel is built for it."""
    from isoexec.ops._dispatch import current_arch

    if current_arch() != "sm90":
        return None
    from isoexec.ops.mm.mm_sm90 import ops

    return ops


def binding(bound, fn, *, site: str):
    """``bound`` with ``fn`` under the kernel's impl id, or ``None`` when ``bound`` is not the kernel's twin.

    ``fn`` runs the kernel for the calls it serves and ``bound.fn`` for the rest, so the two must compute the
    same bits: ``bound.impl`` has to be declared in the kernel's twin class (``cublaslt_pinned`` is in none).
    """
    from isoexec.ops._resolve import registry, resolution
    from isoexec.ops.mm.mm_sm90 import spec

    declared = registry().get_op(bound.op).impls.get(bound.impl) if bound.op == "mm" else None
    if declared is None or declared.twin_class != spec.TWIN_CLASS:
        return None
    return resolution(bound.op, spec.IMPL_ID, fn, provider=spec.PROVIDER, site=site, inputs=bound.inputs)


__all__ = ["binding", "provider"]
