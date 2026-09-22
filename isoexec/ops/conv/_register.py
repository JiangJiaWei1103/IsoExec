"""Architecture-neutral registration of the conv family's unchanged declarations."""

from .._dispatch import declarations


def register(reg):
    declarations("conv").register(reg)
