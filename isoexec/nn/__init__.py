"""The component tier: the model a host composes, above the ops and beside ``common/``.

A model author writes ``isoexec.nn.Attention(hidden=..., heads=...)`` and a ``forward``. There is no
op table, no ``cfg`` row and no namespace string: a component declares what it holds
(``tensor_axes``, ``state_specs``, ``facts``) and fills a closed set of op slots at exactly one
moment, ``apply_placement``.

Four tiers, each importing only to its right, and the edges are linted (``checks/lint.py``,
``docs/nn-component-api.md`` section 7):

    nn  ->  ops  ->  common  ->  schema

``nn -> ops`` and ``nn -> common`` are permitted; ``ops -> nn`` and ``nn -> runtimes`` are not, and
neither has an exemption mechanism. ``common -> ops`` stays forbidden exactly as it was. Importing
this package therefore touches no kernel, no runtime and no device: the family facades are
import-light and arch-lazy, and the ops they front are reached only from ``apply_placement``.

Two of the names below are public because a model folder cannot do its job without them, and the
alternatives on offer were all worse than exporting them:

``place(model, placement)``  the one resolution walk. A model author who cannot run the walk cannot
                             run their own model, and four lines copied into every caller is three
                             more chances than there should be to copy them differently.
``resolve(op, site=...)``    fills a slot with a REAL resolution. Without it, an author writing a
                             genuinely novel component -- one this tier does not ship -- has only
                             bad options: a bare callable, which ``OpSlots`` correctly stamps
                             ``provider="test"`` and which must never become production; inline
                             arithmetic, which leaves the op id with no owner in the identity
                             report; or reaching into a private module, which is the same thing
                             with a lint waiver. A tier that makes the honest option unavailable is
                             a tier that gets the dishonest one. The guardrails are unchanged: it
                             still resolves through the family facades -- ``ops/reference.py`` on
                             a non-accelerator host, ``ops/<family>/resolve.py`` on an arch with
                             proven kernels -- still refuses BY NAME any set of facts nothing
                             implements, and still records what it built.
"""

from ._resolve import OpResolutionError, resolve
from ._slots import OpSlots, ResolvedOp, SlotError, Unbound, UnfilledSlotError
from .attention import Attention
from .block import DecoderBlock
from .component import Component, PlacementError
from .embed import Embedding
from .gdn import GDN
from .head import LMHead
from .inspect import Inventory, InventoryError, executed_modules, inventory, place, resolved_ops, verify_placed
from .mlp import MLP
from .moe import MoE
from .norm import RMSNorm
from .unexecuted import Unexecuted, is_unexecuted_subtree

#: The components a model author composes. Everything else exported here is the machinery they
#: compose against -- slots, the placement protocol, and the walks a host runs.
COMPONENTS = ("Attention", "DecoderBlock", "Embedding", "GDN", "LMHead", "MLP", "MoE", "RMSNorm")

#: NOT a component, and exported beside them because a model folder needs it: ``Unexecuted`` holds a
#: tensor that is loaded, sharded and synced and that nothing executes, so it declares an axis and
#: no ops. See ``unexecuted.py`` for why claiming a component's site for one would be a false report.
#: ``is_unexecuted_subtree`` is the same statement one level up, asked of a subtree ROOT: a model
#: folder answers it with a method and the three execution walks skip what it covers, while the
#: weight-facing walks still read every tensor under it -- and ``place`` still narrows what it
#: HOLDS there, because an EP rank owns its slice of an unexecuted mixture exactly as it owns its
#: slice of one that runs (``inspect.py::NARROW_HELD``).

__all__ = [
    "COMPONENTS",
    "GDN",
    "MLP",
    "Attention",
    "Component",
    "DecoderBlock",
    "Embedding",
    "Inventory",
    "InventoryError",
    "LMHead",
    "MoE",
    "OpResolutionError",
    "OpSlots",
    "PlacementError",
    "RMSNorm",
    "ResolvedOp",
    "SlotError",
    "Unbound",
    "Unexecuted",
    "UnfilledSlotError",
    "executed_modules",
    "inventory",
    "is_unexecuted_subtree",
    "place",
    "resolve",
    "resolved_ops",
    "verify_placed",
]
