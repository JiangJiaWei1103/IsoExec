"""Architecture-neutral registration of the gdn family's unchanged declarations."""

from .._dispatch import declarations


def register(reg):
    declarations("gdn").register(reg)
