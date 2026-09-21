"""Architecture-neutral rope API; importing the facade does not load kernel providers."""

from .._dispatch import exported as _exported

_EXPORTS = {
    "RECIPE_VERSION": ("ops", "RECIPE_VERSION"),
    "RopeTable": ("ops", "RopeTable"),
    "build_table": ("ops", "build_table"),
    "integration": ("integration", None),
    "ops": ("ops", None),
    "qk_norm_rope": ("ops", "qk_norm_rope"),
    "reference": ("reference", None),
    "rope": ("ops", "rope"),
    "rope_apply_eager": ("rope_reference", "rope_apply_eager"),
    "rope_reference": ("rope_reference", None),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    return _exported("rope", name, _EXPORTS)


def __dir__():
    return sorted(set(globals()) | set(__all__))
