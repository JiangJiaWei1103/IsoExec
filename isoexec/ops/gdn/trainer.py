"""The trainer's ``gdn.core`` and ``conv.short``, beside the family that owns both op ids.

Each is one line over the family facade, and that is the point: the facade already selects the
recurrence and the convolution for the live arch (``ops/_dispatch``), and ``conv_sm90``'s
``install()`` rebinds the conv call site process-wide, so both callables resolve what was installed
at the moment they are CALLED rather than at the moment they were bound.

Moved here verbatim from ``runtimes/eager/host.py``; see ``ops/norms/eager.py`` for why. The two
lines that changed are the function-local imports of this family's facade, now a sibling.
"""

from __future__ import annotations

from functools import cache

import torch


def conv_short_native(x: torch.Tensor, w: torch.Tensor, cu_seqlens) -> torch.Tensor:
    """``ops/gdn/gdn_sm90/gdn_ops.gdn_native_conv`` (vLLM ``causal_conv1d_fn``, silu, varlen) -- what the fla
    shim's ``causal_conv1d`` runs for mcore's conv1d under GDN_NATIVE_KERNELS/cpr.

    THIS IS A DISPATCHING WRAPPER, and the kernel behind it is a module attribute
    ``conv_sm90/integration.install()`` rebinds process-wide. Both paths that bind ``conv.short``
    -- ``ops/gdn/resolve.py`` for a placed tree, ``integration.bind`` for a host table -- record the
    selected package's ``IMPL``, and before ``install()`` has run this same object reaches vLLM's
    ``causal_conv1d_fn`` instead: a different recipe, a different twin class, under the sm90 kernel's
    impl id. That the two paths bind the identical object proves they agree with each other and says
    nothing about what either one calls, so the identity is checked HERE, of the kernel rather than
    of the wrapper, at the moment the call would otherwise run the wrong one.

    A REFUSAL and not a retag: the record has already been made and compared by the time a forward
    runs, so there is nothing left to correct -- installing on the fly would make the numbers match
    a record whose peer handshake already passed under the other assumption. The refusal names the
    verb, and no shipped host meets it (``install_trainer_kernels`` runs ``install_arch_impls`` for
    every selected package with an ``install`` verb).
    """
    from . import gdn_native_conv

    _refuse_uninstalled_conv(gdn_native_conv)
    return gdn_native_conv(x.contiguous(), w.squeeze(1), None, cu_seqlens=cu_seqlens.to(torch.int32), activation="silu")


@cache
def _conv_kernel(arch: str) -> tuple[str, object] | None:
    """``(package, the kernel its impl id names)`` for the conv seam on ``arch``, or ``None``.

    Asked of ``_dispatch`` rather than of a flag, because "which package serves the convolution" is
    a per-arch answer that module already owns, and it is the same question ``ops/gdn/resolve.py``
    asks to get the impl id it records. An arch that selects no conv package rebinds nothing, and
    then ``conv_short_native`` IS its own kernel and there is nothing to compare.

    Cached on the ARCH and on nothing else, for the reason ``ops/_resolve._registry`` gives: the
    answer is a function of the arch, and a cache that outlived a change of arch would answer for a
    package the live arch never selected -- which is the drift the guard below exists to catch, one
    level up. What the guard re-reads on every call is the live module ATTRIBUTE, which is the only
    part ``install()`` can change.
    """
    from .._dispatch import selected
    from .._resolve import integration

    package = selected("conv")
    if package is None:
        return None
    kernel = getattr(integration(package), "gdn_native_conv", None)
    return None if kernel is None else (package, kernel)


def _refuse_uninstalled_conv(live) -> None:
    """Refuse when ``live`` is not the kernel the selected conv package's impl id names."""
    from .._dispatch import ARCH

    named = _conv_kernel(ARCH)
    if named is None or live is named[1]:
        return
    package = named[0]
    raise RuntimeError(
        f"conv.short is bound under {package}'s impl id and this process has not run "
        f"{package}.integration.install(), so the call would reach {getattr(live, '__module__', '?')}."
        f"{getattr(live, '__qualname__', live)!r} instead -- a different recipe under the kernel's "
        f"impl id, which a peer comparison reads as agreement. Call install_trainer_kernels() "
        f"(or ops/_dispatch.install_arch_impls()) before running a forward."
    )


def gdn_core_native_cpr(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size: int) -> torch.Tensor:
    """Delegate the trainer recurrence and input-layout contract to the GDN family."""
    from . import gdn_core

    return gdn_core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size)


__all__ = ["conv_short_native", "gdn_core_native_cpr"]
