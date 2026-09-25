"""Architecture-neutral conv API; importing the facade does not load kernel providers.

The conv lives under ``ops/gdn/`` because ``conv.short``'s configuration facts are the GDN
row's: the engine's ``gdn.core`` binding ``owns`` it and ``conv_sm90/integration.install``
rebinds ``gdn_sm90``'s own call sites. ``_dispatch`` still keeps a ``conv`` SEAM row, since a
seam names one kernel package per arch and gdn ships two.
"""

from .._dispatch import facade as _facade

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

__getattr__, __dir__ = _facade("conv", _EXPORTS, globals())
