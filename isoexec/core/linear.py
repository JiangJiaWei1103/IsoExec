"""The fused-projection pair: one GEMM over concatenated weights, then per-weight column views.

WHY IT IS IN ``core/`` AND NOT IN EITHER TIER THAT RUNS IT. This is the reason ``bindings.py`` beside
it gives, applied to torch rather than to vocabulary: both model tiers hold a packed projection --
``common/attention.py`` and ``common/gdn.py`` on the Stack, ``nn/attention.py`` and ``nn/gdn.py`` in
the component tier -- and ``ops/moe/eager.py`` packs its experts the same way, while ``common -> ops``
and ``common -> nn`` are each forbidden with no exemption. Something all three must name belongs
UNDER all three, which is here. It lived in ``common/linear.py``, which made ``isoexec/nn`` import
the package the component tier replaces for a ``cat`` and an autograd ``Function``; the op-table half
of that module (``row_parallel_fn`` and the op ids a flat table is looked up by) stayed there,
because a table is what goes with the Stack.

Nothing here resolves anything, and nothing here is arch-dispatched: ``ops/mm/packed_proj.py`` is
what makes the ``cat`` unnecessary where a build path installed its alias hook, and
:func:`packed_view` is the fallback every packed site keeps, because it is always correct.

Weights are NEVER cached here: a caller reads ``param`` (or a packed view of several params) at call
time and hands it to the op (A41 -- DDP may re-map ``param.data`` after wrap).
"""

from __future__ import annotations

import torch


def packed_view(*weights: torch.Tensor) -> torch.Tensor:
    """A bind-time PHYSICAL view of several logical weights (concat along dim 0), derived from the
    live parameters per call (A41). Used only where a host executes a fused projection.

    This is the FALLBACK spelling. It re-materializes the whole operand on every call (at the 9B GDN
    in_proj, 96.5 MiB per layer per forward), which is what ``ops/mm/packed_proj.py`` exists to make
    unnecessary -- but it is also always correct, which is why every packed site falls back to it.
    """
    return torch.cat([w for w in weights], dim=0)


class _SplitColumns(torch.autograd.Function):
    """``out`` in, its column blocks out (free views); backward assembles ONE ``[T, N]`` cotangent.

    Autograd's own VJP for ``out[:, a:b]`` allocates a full zero-filled ``[T, N]`` per block and
    copies the block into it, then the engine's input buffer ADDS the blocks together: at the 9B that
    is 248 ``aten::slice_backward`` + ``aten::copy_`` launches and 5.70 ms per step, all of it to
    move bytes that never overlap. This writes each block once, into one buffer.

    Bit-exact, and the spelling matters. Autograd's assembly evaluates ``0.0 + g`` for every element
    (the zero fill, then the add), and ``(+0.0) + (-0.0)`` is ``+0.0`` in round-to-nearest -- so a
    negative zero in a cotangent comes out POSITIVE. ``torch.cat`` and a plain ``copy_`` would
    preserve it and thereby differ:

        autograd slice-accumulate  ->  0x00000000
        torch.add(g, 0, out=block) ->  0x00000000     <- what this uses
        block.copy_(g) / cat       ->  0x80000000

    So each block is written with an explicit ``add`` of zero, which is one kernel per block, reads
    and writes each element exactly once, and reproduces the incumbent bit for bit. (Blocks tile the
    full width and never overlap, so no element is added twice and the buffer needs no zero fill.)

    Engaged only under grad: with ``torch.is_grad_enabled()`` false -- every engine forward -- the
    caller returns the plain views and this class is not on the path at all.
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
    """The per-weight column VIEWS of ``out = mm(x, packed_view(*weights))``: ``out[:, off:off+n]`` with
    ``n = w.shape[0]``, in ``weights`` order. Views of one storage, never copies -- an engine's fused
    core relies on adjacent views to rebuild the ``[T, q|k|v]`` layout without moving bytes.

    Under grad the split routes through :class:`_SplitColumns`, whose backward assembles the six
    column cotangents into ONE buffer instead of leaving autograd to zero-fill and add six. The
    forward outputs are the same views either way.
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
