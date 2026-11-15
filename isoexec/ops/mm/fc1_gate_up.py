"""A dense MLP's gate/up pair as one launch, on the archs that have a kernel for it.

Runtime adapters ask here, so they never name an arch package. The provider exposes ``serves(x, gate, up)``,
``launch(x, gate, up)`` for a call it has just accepted, and ``extension()``; see ``mm_sm90/ops.py`` for the arithmetic it shares with the
Triton kernel.
"""

from __future__ import annotations


def provider():
    """The live arch's module for the pair, or ``None`` where no kernel is built for it."""
    from isoexec.ops._dispatch import current_arch

    if current_arch() != "sm90":
        return None
    from isoexec.ops.mm.mm_sm90 import ops

    return ops


__all__ = ["provider"]
