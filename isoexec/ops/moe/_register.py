"""Architecture-neutral registration of the moe family's unchanged declarations."""

from .._dispatch import declarations


def register(reg):
    declarations("moe").register(reg)
