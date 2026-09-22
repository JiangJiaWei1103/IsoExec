"""Architecture-neutral registration of the logprobs family's unchanged declarations."""

from .._dispatch import declarations


def register(reg):
    declarations("logprobs").register(reg)
