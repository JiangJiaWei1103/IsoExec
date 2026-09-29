"""Import-light declarations for the SM90 chunk-parallel GDN core and its owned stages.
Decode, prefill and trainer forward share the recipe in csrc/recipe.cuh.
Convolution is declared separately by conv_sm90.
"""

from isoexec.core.registry import ImplSpec

_SM90 = frozenset({"sm90"})
_FUSED_OPS = ("gdn.core", "gdn.l2norm", "gdn.gating")

IMPLS: tuple[ImplSpec, ...] = tuple(
    ImplSpec(op=op, impl_id="cuda_cpr_v1", version=1, supported_archs=_SM90)
    for op in _FUSED_OPS
)
