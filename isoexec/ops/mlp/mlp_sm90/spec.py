"""The BF16 activation and its eager implementation evaluate the same expression."""
from isoexec.core.registry import ImplSpec

ACT_IMPL='sm90_fused_v1'
TWIN_CLASS='mlp.act.silu_mul'
IMPLS=(ImplSpec(op='mlp.act',impl_id=ACT_IMPL,version=1,
                supported_archs=frozenset({'sm90'}),twin_class=TWIN_CLASS),)
