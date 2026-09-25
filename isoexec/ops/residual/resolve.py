"""Which add serves ``residual.add.attn`` / ``residual.add.mlp`` on the live arch.

Two op ids and one function, split so that a future fused add-plus-RMSNorm span owns exactly its
stages. The eager reference is one bf16 ``add`` -- a single rounding -- and it is the same aten
graph Megatron's bias-dropout-add fusion produces at eval with dropout 0, which is why the trainer
and the bridge-built oracle agree at the seam.

Nothing selects: the residual add takes no caller-supplied fact and has no arch seam. The two ids
are spelled out rather than looped, because the split is the point -- they are two ops, not one op
resolved twice.
"""

from __future__ import annotations

from typing import Any

from .._resolve import refuse, resolution

#: The two stages of the S=1 residual seam, and the impl id ``spec.py`` declares for each.
STAGES: dict[str, str] = {"residual.add.attn": "eager", "residual.add.mlp": "eager"}


def resolve(op: str, *, site: str, **unused: Any):
    """The block residual add on the live arch."""
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=(),
                     why="the residual add takes no caller-supplied fact.")
    impl = STAGES.get(op)
    if impl is None:
        raise refuse(op, site=site, asked={}, on_offer=tuple(STAGES),
                     why="residual.hc_mix (S>1 hyper-connections) is reserved and unregistered.")
    from .eager import residual_add_megatron

    return resolution(op, impl, residual_add_megatron, provider="ops.residual", site=site)


__all__ = ["STAGES", "resolve"]
