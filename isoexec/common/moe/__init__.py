"""MoE: the routing function (``routing.py``) and the ``MoE`` layer with its two
expert-output carriers (``layer.py``). Logical (unsharded) expert sets; the combine rule is the
region's definition (design 03 section 2.3): fp32 k-order sum, ONE bf16 round -- applied by the
residual seam."""

from .layer import ExpertOutputs, MoE, SharedExpertPartial
from .routing import ROUTING_FUNCTIONS, RoutingResult, route, softmax_renorm

__all__ = [
    "ExpertOutputs",
    "SharedExpertPartial",
    "MoE",
    "ROUTING_FUNCTIONS",
    "RoutingResult",
    "route",
    "softmax_renorm",
]
