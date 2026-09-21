"""Architecture-neutral norms API; importing the facade does not load kernel providers."""

from .._dispatch import exported as _exported

_EXPORTS = {
    "RECIPE_VERSION": ("ops", "RECIPE_VERSION"),
    "add_rms_norm": ("ops", "add_rms_norm"),
    "gated_rms_norm": ("ops", "gated_rms_norm"),
    "install_native_rmsnorm_memo": ("native_rmsnorm_memo", "install_native_rmsnorm_memo"),
    "integration": ("integration", None),
    "native_rmsnorm_memo": ("native_rmsnorm_memo", None),
    "ops": ("ops", None),
    "recipe": ("ops", "recipe"),
    "reference": ("reference", None),
    "rms_norm": ("ops", "rms_norm"),
    "supported_width": ("ops", "supported_width"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    return _exported("norms", name, _EXPORTS)


def __dir__():
    return sorted(set(globals()) | set(__all__))
