"""Architecture-neutral registration of the rope family's unchanged declarations."""

from .._dispatch import declarations


def register(reg):
    declarations("rope").register(reg)
