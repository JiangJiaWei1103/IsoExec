"""Which GDN kernel serves ``gdn.core`` and ``conv.short`` on the live arch.

Two SEAMS, one family. ``ops/_dispatch.FAMILIES`` keeps a row for the delta-rule scan and a row for
the short causal convolution because a ``Family`` names one package per arch and this family ships
two; the op ids stay gdn's either way, which is why both are resolved here.

NEITHER TAKES A FACT. The recurrence's chunk length is the cpr kernel's ``FLA_CHUNK_SIZE`` -- a
kernel pin wearing model clothes (``docs/nn-component-api.md`` section 10) -- and the convolution's
window, carried state and activation come off the GDN row's own weights. Nothing here is a caller's
to choose, so nothing here selects.

WHAT THE CORE OWNS is the one statement this resolver makes that a declaration could not. The scan
computes the q/k l2 norm and the gate IN KERNEL, so a site that binds it has no separate owner for
those two op ids -- and the ENGINE's core owns the convolution as well, because it is the thing
holding the paged conv window, while the trainer's does not. That is a property of the callable at
a site, not of the op, which is why it rides on :attr:`OpResolution.owns` and why the op ids are
read off ``gdn_sm90/integration._OWNED`` rather than written out again here.

WHAT THE CONVOLUTION RESOLVES TO is the op's callable, and the process names the kernel behind it.
``conv_sm90.install()`` rebinds ``gdn_ops.gdn_native_conv`` process-wide and ``conv_short_native``
reaches that attribute at CALL time, which is the same split ``integration.bind`` describes when it
says the callable is unchanged and only the impl id is retagged. The split is sound in one
direction only: the impl id recorded here names ``conv_sm90``'s kernel, and before ``install()`` the
attribute is still vLLM's ``causal_conv1d_fn`` -- a different recipe and a different twin class
under the sm90 kernel's id. So the identity of the KERNEL, not of the dispatching wrapper, is
checked where the call happens (``trainer.conv_short_native``), which is the only place that can
see what the attribute became; this resolver reads the impl id off the selected package exactly as
``gdn.core`` does, and a resolution on a host that never installs is a PLAN whose forward refuses
rather than a record that quietly describes another kernel.
"""

from __future__ import annotations

from typing import Any

from .._resolve import integration, kernel_package, provider_of, refuse, resolution


def resolve(op: str, *, site: str, **unused: Any):
    """The GDN scan or the short convolution, on the live arch."""
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=(),
                     why="neither the recurrence nor the convolution takes a caller-supplied fact.")

    if op == "gdn.core":
        package = kernel_package("gdn", op=op, site=site)
        integ = integration(package)
        from .trainer import gdn_core_native_cpr

        impl = integ.IMPL
        # `_OWNED` is the package's own list of the ops its one kernel also computes. Read rather
        # than restated: a second copy of it is how a stage and its declaration part company.
        owns = {op: impl, **{owned: impl for owned in integ._OWNED}}
        return resolution(op, impl, gdn_core_native_cpr, provider=provider_of(package), site=site, owns=owns)

    if op == "conv.short":
        package = kernel_package("conv", op=op, site=site)
        integ = integration(package)
        from .trainer import conv_short_native

        return resolution(op, integ.IMPL, conv_short_native, provider=provider_of(package), site=site)

    raise refuse(op, site=site, asked={}, on_offer=("gdn.core", "conv.short"),
                 why="the gdn family states these op ids and no others; l2norm and gating are OWNED by the core.")


__all__ = ["resolve"]
