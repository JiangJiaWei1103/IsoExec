"""Independent flat-table model interpreter used only by numerical parity tests.

This oracle keeps its own block and stack composition, with reference or qualified
trainer kernels selected through test-local binding adapters. Production model
construction and validation must not import this package.
"""

from isoexec.tests.incumbent.bindings import OpBinding, OpTable, UnboundOpError
from isoexec.tests.incumbent.attention import Attention
from isoexec.tests.incumbent.block import Block
from isoexec.schema import make_sequence_context
from isoexec.tests.incumbent.gdn import GDN
from isoexec.tests.incumbent.mlp import Mlp
from isoexec.tests.incumbent.moe.layer import MoE
from isoexec.tests.incumbent.stack import Stack, build_unified_model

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
