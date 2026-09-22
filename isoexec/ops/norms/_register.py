"""Architecture-neutral registration of the norms family's unchanged declarations."""

from .._dispatch import declarations


def register(reg):
    declarations("norms").register(reg)
