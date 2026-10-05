"""Exact storage-provider admission for transparent Parameter wrappers."""

from torch import nn


_INPLACE_COPY_WRAPPERS: dict[type, type] = {}


def _register_inplace_copy_wrapper(wrapper: type, original: type) -> None:
    """Provider-only contract: storage observation preserves ordinary copy_.

    Register the actual generated class, not a name or an attribute on an
    instance. Custom/quantized original Parameter classes gain no admission.
    """
    if original is not nn.Parameter:
        return
    if wrapper is original or not issubclass(wrapper, original):
        raise TypeError("Transparent storage wrappers must derive from ordinary Parameter")
    _INPLACE_COPY_WRAPPERS[wrapper] = original


def supports_inplace_parameter_copy(parameter: nn.Parameter) -> bool:
    """Ordinary storage or an exact provider-registered transparent wrapper."""
    kind = type(parameter)
    return kind is nn.Parameter or _INPLACE_COPY_WRAPPERS.get(kind) is nn.Parameter


__all__ = ["supports_inplace_parameter_copy"]
