"""Incumbent top-k MoE composition for parity tests. Expert outputs combine in fp32; the residual
seam performs the bf16 rounding.
"""

from isoexec.tests.incumbent.moe.layer import MoE

__all__ = ["MoE"]
