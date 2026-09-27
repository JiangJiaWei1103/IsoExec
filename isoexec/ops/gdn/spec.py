"""Architecture-neutral GDN declarations combining the selected recurrence and short-convolution packages.
IMPLS resolves the architecture lazily when read."""

from typing import TYPE_CHECKING

from isoexec.ops._dispatch import family_impls

if TYPE_CHECKING:  # never executed: it names what the lazy ``__getattr__`` below otherwise hides.
    from isoexec.core.registry import ImplSpec

    IMPLS: tuple[ImplSpec, ...]

__all__ = ("IMPLS",)


# Scan first, then conv: `conv.short` lists the vendored varlen form the twin class is written
# against before the SM90 recipe that replaces it. Flat declarations merge whatever the order, so
# this fixes presentation, not correctness.
__getattr__ = family_impls(__name__, "gdn", "conv")
