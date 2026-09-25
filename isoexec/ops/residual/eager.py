"""The block residual add the trainer runs: ``residual.add.attn`` / ``residual.add.mlp:eager``.

One bf16 add, with the sublayer output cast to the residual dtype at its boundary first -- the same
aten graph Megatron's bias-dropout-add produces at p=0. Moved here verbatim from
``runtimes/eager/host.py``; see ``ops/norms/eager.py`` for why.
"""

from __future__ import annotations

import torch


def residual_add_megatron(h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """mcore ``_bias_dropout_add_func`` (unfused, no bias, p=0): ``x.to(residual.dtype)`` then
    ``residual + x``."""
    if y.dtype != h.dtype:
        y = y.to(h.dtype)
    return h + y


__all__ = ["residual_add_megatron"]
