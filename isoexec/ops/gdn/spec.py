"""Architecture-neutral declarations for the gdn family: the selected packages' flat ``IMPLS``.

The family ships TWO kernel packages -- ``gdn_sm90`` (the delta-rule scan and its fused cores) and
``conv_sm90`` (the short causal conv the scan folds in) -- so ``IMPLS`` is their union. The conv
belongs here rather than in a family of its own because its configuration facts are gdn's: the
window, the carried state and the activation come off the GDN row, the engine's ``gdn.core``
binding ``owns`` ``conv.short``, and ``conv_sm90/integration.py`` rebinds ``gdn_sm90``'s own conv
call sites. Each package still declares its own kernels, so ``_dispatch._assert_proven`` sees a row
per package and neither can run on an arch it was not proved on.

Reading ``IMPLS`` is what resolves the seam's architecture, and it is deferred to that read;
``_dispatch.family_impls``, which installs this module's ``__getattr__``, says why.
"""

from typing import TYPE_CHECKING

from .._dispatch import family_impls

if TYPE_CHECKING:  # never executed: it names what the lazy ``__getattr__`` below otherwise hides.
    from ...core.registry import ImplSpec

    IMPLS: tuple[ImplSpec, ...]

__all__ = ("IMPLS",)


# Scan first, then conv: `conv.short` lists the vendored varlen form the twin class is written
# against before the SM90 recipe that replaces it. Flat declarations merge whatever the order, so
# this fixes presentation, not correctness.
__getattr__ = family_impls(__name__, "gdn", "conv")
