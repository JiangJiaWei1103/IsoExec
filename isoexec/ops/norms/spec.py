"""Architecture-neutral declarations for the norms family: the selected package's flat ``IMPLS``.

Reading ``IMPLS`` is what resolves the seam's architecture, and it is deferred to that read;
``_dispatch.family_impls``, which installs this module's ``__getattr__``, says why.
"""

from typing import TYPE_CHECKING

from .._dispatch import family_impls

if TYPE_CHECKING:  # never executed: it names what the lazy ``__getattr__`` below otherwise hides.
    from ...core.registry import ImplSpec

    IMPLS: tuple[ImplSpec, ...]

__all__ = ("IMPLS",)


__getattr__ = family_impls(__name__, "norms")
