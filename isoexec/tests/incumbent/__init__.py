"""The shared, layout-free layer library of the unified model (design 06 section 1, lint L2).

``common/`` is torch-only: it imports the schema, never a runtime, never a kernel. One
``nn.Module`` per kind (``Attention``, ``GDN``, ``Mlp``, ``MoE``) with a written-out forward,
composed by ``Block`` and ``Stack``; every module delegates its arithmetic to callables resolved
from an ``OpTable`` (``core/bindings.py``) in ``bind()`` -- at construction, and again after ``shard()``
installs a placement's collectives. The host fills the table (``runtimes/eager`` binds the
trainer's existing kernels; ``ops/reference.py`` assembles the plain-torch references for L0/L1
tests out of the families that state them).

Importing this package has no side effects (A20): pytree registration of ``SequenceContext`` is an
explicit call (``context.register_pytrees``) made by ``build_unified_model``.
"""

from isoexec.core.bindings import OpBinding, OpTable, UnboundOpError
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
