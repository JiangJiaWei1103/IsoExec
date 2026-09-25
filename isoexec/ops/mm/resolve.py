"""Which GEMM serves ``mm`` on the live arch -- read back off what the process installed.

``mm`` is the one op whose implementation is not chosen by an arch table and not supplied by a
caller: it is whatever ``install_mm_cublaslt`` admitted in THIS process. The two impls are
deliberately not twins -- the pinned cuBLASLt provider is admitted per (K, N) shape on a per-machine
self-check, so "cuBLASLt here, Triton there" is a real bit divergence rather than a member swap --
so reporting the wrong one is a peer comparison that passes while the bits differ.

:func:`~isoexec.ops.mm.trainer.mm_impl_id` therefore reads the id back off the installed object, and
this resolver returns exactly what it answers. It is the pattern every other resolver in this tier
follows at one remove: an id read off what was installed cannot drift from what runs, and an id
written down beside a callable can.

A READBACK IS ONLY AS HONEST AS THE MOMENT IT IS TAKEN, and this resolver used to take it and walk
away. ``mm_trainer`` dispatches through the vendored ``matmul_persistent`` when it is CALLED, so a
resolution taken before the install recorded ``triton_batch_invariant`` for a callable that would go
on to reach the pinned cuBLASLt provider -- a ``ResolvedOp`` stating one impl and a forward running
the other, with no twin class between them to make the difference survivable. The old docstring
called that "the truth at that moment", which it was, and which is not the same thing as the truth
about the composition being recorded.

So the id is taken through :func:`~isoexec.ops.mm.trainer.pin_recorded_impl`, which answers the same
readback and PINS the provider object it read it off. The first GEMM whose provider is not that one,
and not the same kind, refuses by name. It is the call and not the resolution that refuses because
the resolution cannot know whether an install is still coming: the ordinary order is
``install_trainer_kernels`` then ``apply_placement`` and then forwards, a plan-only walk legitimately
resolves ``mm`` on a host that installs nothing, and only a forward can say which provider the
record's own callable actually reached.
"""

from __future__ import annotations

from typing import Any

from .._resolve import refuse, resolution


def resolve(op: str, *, site: str, **unused: Any):
    """The installed batch-invariant GEMM, under the impl id read off the installed object."""
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=(),
                     why="which provider serves mm is not something a caller supplies; it IS the op.")
    if op != "mm":
        raise refuse(op, site=site, asked={}, on_offer=("mm",), why="the mm family states one op id.")
    from .trainer import mm_trainer, pin_recorded_impl

    return resolution(op, pin_recorded_impl(), mm_trainer, provider="ops.mm", site=site)


__all__ = ["resolve"]
