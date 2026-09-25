"""The projection helpers the kinds share (design 06 section 1: ``common/linear.py``).

No math and no state: ``row_parallel_fn`` picks the callable a ROW-parallel site runs, and
``packed_view`` / ``split_columns`` are the fused-projection pair (one GEMM over concatenated
weights, then per-weight column views of its output).

Weights are NEVER cached HERE: a module reads ``param`` (or a packed view of several params) at call
time and hands it to the op (A41 -- DDP may re-map ``param.data`` after wrap). The fused sites take
their operand from ``ops/mm/packed_proj.py`` when a build path installed its hook -- that is an
ALIAS whose bytes are the parameters' own storage, verified before every read and abandoned the
moment it cannot be trusted, not a cache of their values -- and fall back to :func:`packed_view`,
which is this literal ``cat``, whenever it cannot be.
"""

from __future__ import annotations

from typing import Callable

import torch

from ..core.bindings import OpTable

MM = "mm"
ROW_PARALLEL = "collectives.row_parallel"
# The K-reduction ROW_PARALLEL folds its leaf partials with; a contracted region of its own.
TREE_ALL_REDUCE = "collectives.tree_all_reduce"


def row_parallel_fn(table: OpTable) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """The callable a ROW-parallel projection site (o_proj, fc2) runs: ``collectives.row_parallel``,
    and nothing else.

    This used to fall through to ``mm`` when the table bound no ``collectives.row_parallel``. The two
    are DIFFERENT FUNCTIONS -- ``mm`` is one fp32 accumulation over the whole K, the row-parallel
    reduction is the placement's fixed leaf tree with a rounding at every leaf boundary; measured on
    an H100 at the 9B o_proj they disagree in 41.4% of bf16 elements (see
    ``ops/collectives/reference.py::ref_row_parallel``). The fallback therefore substituted one
    function for another with no record anywhere that it had happened, which is exactly the silent arithmetic
    swap this project refuses everywhere else. An unbound op id is a composition that has not been
    stated; it raises ``UnboundOpError`` here rather than being guessed.
    """
    return table[ROW_PARALLEL].fn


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


__all__ = ["MM", "ROW_PARALLEL", "TREE_ALL_REDUCE", "row_parallel_fn", "packed_view", "split_columns"]
