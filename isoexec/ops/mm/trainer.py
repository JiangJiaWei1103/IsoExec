"""Trainer GEMM dispatch and identity readback from the installed provider.
Recorded bindings pin that provider object so later installs cannot silently change their arithmetic."""

from __future__ import annotations

import torch


def _mm():
    """Return the vendored batch-invariant matrix multiplication implementation."""
    from isoexec.ops.mm import mm_batch_invariant as V

    return V


class _MmFn(torch.autograd.Function):
    """Use the installed trainer GEMM for forward and matching deterministic gradient operations."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return _mm().matmul_persistent(x, w.t())

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        dx = torch.ops.aten.mm.out(dy, w, out=torch.empty(dy.shape[0], w.shape[1], dtype=dy.dtype, device=dy.device))
        dw = torch.ops.aten.mm.out(
            dy.t(), x, out=torch.empty(dy.shape[1], x.shape[1], dtype=dy.dtype, device=dy.device)
        )
        return dx, dw


def mm_trainer(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``mm``: y[T,N] = x[T,K] @ w[N,K]^T through ``bi.matmul_persistent(x, w.t())`` (the callable
    ``aten::mm`` -> ``mm_fwd_scope.mm_impl`` -> ``bi.mm_batch_invariant`` reaches on the trainer)."""
    _refuse_stale_record(_mm().matmul_persistent)
    x = x.contiguous()
    if x.requires_grad or w.requires_grad:
        return _MmFn.apply(x, w)
    return _mm().matmul_persistent(x, w.t())


def mm_impl_id() -> str:
    """The REGISTERED `mm` impl this process actually resolved, read off the installed object."""
    try:
        installed = getattr(_mm().matmul_persistent, "_isoexec_cublaslt", False)
        return "cublaslt_pinned" if installed else "triton_batch_invariant"
    except Exception:  # pragma: no cover - the vendored module unimportable: nothing was installed
        return "triton_batch_invariant"


# The latest recorded (provider object, impl ID); later placement supersedes earlier plan-only resolution.
_RECORDED: list[tuple[object, str]] = []


def pin_recorded_impl() -> str:
    """Read the installed implementation ID and pin its provider object for the record.
    Resolution may precede installation; the first GEMM refuses if the provider has changed since that record."""
    provider = _mm().matmul_persistent
    impl = mm_impl_id()
    _RECORDED[:] = [(provider, impl)]
    return impl


def _refuse_stale_record(provider) -> None:
    """Refuse a GEMM whose provider is not the one the last record named.

    The fast path is one list index and one ``is``: after the ordinary
    install-then-``apply_placement`` order the object is the very one the record was taken off, and
    a re-wrap that leaves the provider KIND unchanged (``install_mm_cublaslt`` re-asserts on top of
    anything that wrapped over it) is not a divergence and is not refused.
    """
    if not _RECORDED or _RECORDED[0][0] is provider:
        return
    live = "cublaslt_pinned" if getattr(provider, "_isoexec_cublaslt", False) else "triton_batch_invariant"
    if live == _RECORDED[0][1]:
        return
    raise RuntimeError(
        f"mm was recorded as {_RECORDED[0][1]!r} and this call reaches {live!r}: the provider changed "
        f"after the composition was resolved, so the record a peer compares names a kernel this "
        f"forward does not run, and the two mm impls are not twins. Run install_trainer_kernels() "
        f"BEFORE apply_placement, as every shipped host does, or re-resolve after installing."
    )


__all__ = ["mm_impl_id", "mm_trainer", "pin_recorded_impl"]
