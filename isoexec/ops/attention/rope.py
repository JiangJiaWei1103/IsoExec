"""Architecture-neutral rope API; importing the facade does not load kernel providers.

Rope lives under ``ops/attention/`` because ``rope.apply`` and ``norms.qk`` are consumed by
the GQA and MLA rows and by nothing else. ``_dispatch`` still keeps a ``rope`` SEAM row, since
a seam names one kernel package per arch and attention ships more than one.
"""

from .._dispatch import facade as _facade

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
}

__all__ = list(_EXPORTS)

__getattr__, __dir__ = _facade("rope", _EXPORTS, globals())
