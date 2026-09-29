"""Pack projection weights and split output columns with a bit-exact backward. Read live parameters
on each call because distributed wrappers may replace their storage.
"""

from __future__ import annotations

import torch


def packed_view(*weights: torch.Tensor) -> torch.Tensor:
    """Concatenate live logical weights along dimension zero when no packed storage alias is
    installed.
    """
    return torch.cat([w for w in weights], dim=0)


class _SplitColumns(torch.autograd.Function):
    """Return column views and assemble their gradients into one buffer. Explicit addition of zero
    matches autograd slice accumulation, including conversion of negative zero to positive zero.
    """

    @staticmethod
    def forward(ctx, out, offsets):  # noqa: D102
        ctx.offsets = offsets
        return tuple(out[:, offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1))

    @staticmethod
    def backward(ctx, *grads):  # noqa: D102
        off = ctx.offsets
        g0 = grads[0]
        buf = torch.empty((g0.shape[0], off[-1]), dtype=g0.dtype, device=g0.device)
        for i, g in enumerate(grads):
            torch.add(g, 0, out=buf[:, off[i] : off[i + 1]])
        return buf, None


def split_columns(out: torch.Tensor, weights: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    """Split projected columns into adjacent storage views in weight order. With gradients enabled,
    use the shared-buffer backward to match slice-accumulation bits.
    """
    if not (torch.is_grad_enabled() and out.requires_grad):
        parts = []
        off = 0
        for w in weights:
            n = w.shape[0]
            parts.append(out[:, off : off + n])
            off += n
        return tuple(parts)
    offsets = [0]
    for w in weights:
        offsets.append(offsets[-1] + int(w.shape[0]))
    return _SplitColumns.apply(out, tuple(offsets))
