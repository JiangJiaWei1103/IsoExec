"""Architecture-neutral conv API; importing the facade does not load kernel providers."""

from .._dispatch import exported as _exported

_EXPORTS = {
    "RECIPE_VERSION": ("ops", "RECIPE_VERSION"),
    "bwd_plan": ("ops", "bwd_plan"),
    "conv": ("ops", "conv"),
    "fwd_plan": ("ops", "fwd_plan"),
    "integration": ("integration", None),
    "ops": ("ops", None),
    "update": ("ops", "update"),
    "varlen": ("ops", "varlen"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    return _exported("conv", name, _EXPORTS)


def __dir__():
    return sorted(set(globals()) | set(__all__))
