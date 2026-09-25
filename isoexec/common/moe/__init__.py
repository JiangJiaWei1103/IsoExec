"""MoE: the ``MoE`` layer, composed of the mixture ops its table binds.

The routing function and the three expert-output carriers moved to the family that owns the op ids
they belong to (``ops/moe/routing.py``, ``ops/moe/carriers.py``); ``common/`` may not import
``ops/``, so this package names neither.

Logical (unsharded) expert sets; the combine rule is the region's definition (design 03 section
2.3): fp32 k-order sum, ONE bf16 round -- applied by the residual seam.
"""

from .layer import MoE

__all__ = ["MoE"]
