"""Architecture-neutral logprobs API; importing the facade does not load kernel providers."""

from .._dispatch import exported as _exported

_EXPORTS = {
    "LANES": ("ops", "LANES"),
    "LEAVES": ("ops", "LEAVES"),
    "RECIPE_VERSION": ("ops", "RECIPE_VERSION"),
    "STRIP": ("ops", "STRIP"),
    "TEMPERATURE_FUSION_POLICY": ("integration", "TEMPERATURE_FUSION_POLICY"),
    "full_logprobs_for_check": ("integration", "full_logprobs_for_check"),
    "full_logprobs_for_check_sharded": ("integration", "full_logprobs_for_check_sharded"),
    "full_logprobs": ("integration", "full_logprobs"),
    "integration": ("integration", None),
    "leaf_states": ("ops", "leaf_states"),
    "ops": ("ops", None),
    "sampled_logprobs": ("integration", "sampled_logprobs"),
    "stats": ("integration", "stats"),
    "supports": ("ops", "supports"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    return _exported("logprobs", name, _EXPORTS)


def __dir__():
    return sorted(set(globals()) | set(__all__))
