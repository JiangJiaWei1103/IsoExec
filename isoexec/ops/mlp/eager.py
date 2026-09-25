"""The dense MLP activation the trainer runs: ``mlp.act:eager``.

``silu(gate) * (up + 0.0)``, with the zero offset kept because it maps ``-0.0`` to ``+0.0`` -- which
is a bit pattern, not a no-op. Moved here verbatim from ``runtimes/eager/host.py`` so the ``mlp``
family owns the callable its op id names; see ``ops/norms/eager.py`` for why a host could not keep it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def silu_mul_megatron(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """mcore ``MLP.forward`` glu (local spec, no fusion): ``activation_func(x_glu) * (x_linear +
    glu_linear_offset)`` with offset 0.0 -- the ``+ 0.0`` is kept (it maps -0.0 to +0.0)."""
    return F.silu(g) * (u + 0.0)


__all__ = ["silu_mul_megatron"]
