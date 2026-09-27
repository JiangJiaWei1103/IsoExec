"""Composable model components backed by a private per-build implementation table.

Constructors register parameters and configuration without resolving kernels.
place() supplies placement and an OpTable; Component.bind_op() binds operations
through family-owned selectors. Forward invokes the retained slot callables.
Runtime adapters finish resource-dependent bindings before execution validation.

Component authors declare tensor_axes(), state_specs(), facts() and SLOT_OPS,
then fill their slots in _place(). resolved_ops() inspects the exact bindings
forward uses. Supported components are listed in COMPONENTS; model-specific
compositions may subclass Component through the same public protocol.
"""

from ._seams import NO_MOVEMENT, SeamError, Seams, bind_seam
from ._slots import BoundOp, OpSlots, SlotError, Unbound, UnfilledSlotError
from .attention import Attention
from .block import DecoderBlock
from .component import Component, PlacementError
from .embed import Embedding
from .gdn import GDN
from .head import LMHead
from .inspect import Inventory, InventoryError, executed_modules, inventory, place, resolved_ops, verify_placed
from .mla import LatentAttention
from .mlp import MLP
from .moe import MoE
from .norm import RMSNorm
from .unexecuted import Unexecuted, is_unexecuted_subtree

#: The components a model author composes. Everything else exported here is the machinery they
#: compose against -- slots, the placement protocol, and the walks a host runs.
COMPONENTS = ("Attention", "DecoderBlock", "Embedding", "GDN", "LMHead", "LatentAttention", "MLP", "MoE", "RMSNorm")

#: NOT components, and exported beside them because a model folder needs them: ``Unexecuted`` holds
#: a tensor that is loaded, sharded and synced and that nothing executes; ``is_unexecuted_subtree``
#: is the same statement asked of a subtree ROOT, which the three execution walks skip and the
#: weight-facing walks still read. See ``unexecuted.py`` for why claiming a component's site for
#: either would be a false report, and ``inspect.py::NARROW_HELD`` for why ``place`` still narrows
#: what a skipped subtree HOLDS.

__all__ = [
    "COMPONENTS",
    "GDN",
    "MLP",
    "NO_MOVEMENT",
    "Attention",
    "BoundOp",
    "Component",
    "DecoderBlock",
    "Embedding",
    "Inventory",
    "InventoryError",
    "LMHead",
    "LatentAttention",
    "MoE",
    "OpSlots",
    "PlacementError",
    "RMSNorm",
    "SeamError",
    "Seams",
    "SlotError",
    "Unbound",
    "Unexecuted",
    "UnfilledSlotError",
    "bind_seam",
    "executed_modules",
    "inventory",
    "is_unexecuted_subtree",
    "place",
    "resolved_ops",
    "verify_placed",
]
