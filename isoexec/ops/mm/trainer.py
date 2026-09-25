"""The trainer's ``mm``: the installed batch-invariant GEMM, and the id read off what installed.

:func:`mm_impl_id` is the pattern the whole resolver tier is built on. The two ``mm`` impls are not
twins -- the pinned cuBLASLt provider is admitted per (K, N) shape on a per-machine self-check, so
"cuBLASLt here, Triton there" is a real bit divergence -- and which of them serves is therefore not
something a caller supplies but something the PROCESS installed. So the id is read back off the
installed object rather than written down beside it: a literal can drift from what runs, and a
readback cannot.

Moved here verbatim from ``runtimes/eager/host.py``; see ``ops/norms/eager.py`` for why. The one
line that changed is the function-local import of the vendored kernel, which is now a sibling.
"""

from __future__ import annotations

import torch


def _mm():
    """Return the vendored batch-invariant matrix multiplication implementation."""
    from . import mm_batch_invariant as V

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


#: ``[(the provider object :func:`pin_recorded_impl` read an id off, that id)]``, or empty.
#:
#: A list of at most one, holding the LAST record taken, because that is the one a forward can still
#: belong to: a plan-only walk that resolved ``mm`` before the install is superseded by the
#: resolution that placed the model this process actually runs.
_RECORDED: list[tuple[object, str]] = []


def pin_recorded_impl() -> str:
    """The id for a RECORD, pinned to the provider object it was read off.

    A readback is only as honest as the moment it is taken, and :func:`mm_trainer` dispatches
    through the vendored ``matmul_persistent`` when it is CALLED -- so an id read before
    ``install_mm_cublaslt`` names ``triton_batch_invariant`` for a callable that will go on to reach
    the pinned cuBLASLt provider. The two impls are deliberately NOT twins (the provider is admitted
    per (K, N) shape on a per-machine self-check, so "cuBLASLt here, Triton there" is a real bit
    divergence rather than a member swap), so such a record digests EQUAL to a Triton peer while the
    bits differ -- which is the one thing a record may never do.

    Refusing to answer until the install has run would be the wrong shape: whether one will run is
    not something this module can know, and the honest states -- the flag off, the install already
    done, the self-check permanently declined -- are the common ones. So the id is ANSWERED and
    PINNED, and the divergence is caught where it becomes real, at the first GEMM whose provider is
    not the one the record names. That is the same readback done twice with an ``is`` between it,
    which is what the resolver tier means by an id that cannot drift from what runs.
    """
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
