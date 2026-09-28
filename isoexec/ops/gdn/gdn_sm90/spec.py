"""Import-light declarations for the SM90 fused GDN core and its owned stages."""

from isoexec.core.registry import ImplSpec

_SM90 = frozenset({"sm90"})
_FUSED_OPS = ("gdn.core", "gdn.l2norm", "gdn.gating")

IMPLS: tuple[ImplSpec, ...] = tuple(
    ImplSpec(op=op, impl_id="cuda_recurrence_v1", version=1, supported_archs=_SM90)
    for op in _FUSED_OPS
)
