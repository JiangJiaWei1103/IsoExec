"""Strict SM100 dense forward with the trainer's established GEMM backward."""

from isoexec.ops.mm.trainer import _MmFn


class _SM100Mm(_MmFn):
    @staticmethod
    def forward(ctx, x, w):
        from isoexec.ops.mm.mm_sm100.ops import mm_sm100
        ctx.save_for_backward(x, w)
        return mm_sm100(x, w.t())


def mm_linear(x, w):
    """Unsupported shapes refuse; they never change the recorded forward provider."""
    return _SM100Mm.apply(x.contiguous(), w)
