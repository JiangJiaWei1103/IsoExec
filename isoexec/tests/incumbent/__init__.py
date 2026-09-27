"""Independent flat-table model interpreter used only by numerical parity tests.

This oracle keeps its own block and stack composition, with reference or qualified
trainer kernels selected through test-local binding adapters. Production model
construction and validation must not import this package.
"""

from isoexec.tests.incumbent.bindings import OpBinding, OpTable, UnboundOpError
from .attention import Attention
from .block import Block
from isoexec.schema import make_sequence_context
from .gdn import GDN
from .mlp import Mlp
from .moe.layer import MoE
from .stack import Stack, build_unified_model

__all__ = [
    "OpBinding",
    "OpTable",
    "UnboundOpError",
    "make_sequence_context",
    "Attention",
    "Block",
    "GDN",
    "Mlp",
    "MoE",
    "Stack",
    "build_unified_model",
]
