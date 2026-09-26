"""The component tier: the model a host composes, above the ops and in place of ``common/``.

A model author writes ``isoexec.nn.Attention(hidden=..., heads=...)`` and a ``forward``. There is no
op table, no ``cfg`` row and no namespace string: a component declares what it holds
(``tensor_axes``, ``state_specs``, ``facts``) and fills a closed set of op slots at exactly one
moment, ``apply_placement``.

Four tiers, each importing only to its right, and the edges are linted (``checks/lint.py``,
``docs/nn-component-api.md`` section 7):

    nn  ->  ops  ->  common  ->  schema

This tier uses exactly one of those arrows. ``ops -> nn``, ``nn -> runtimes``, ``nn -> common`` and
``common -> ops`` are forbidden with no exemption mechanism -- a component tier that imports the
package it REPLACES is a refactor half done -- and what this tier would reach ``common`` for lives
in ``schema/params.py``, ``core/linear.py``, ``core/rope.py`` and ``_resolve.py`` instead. The rule
is linted for production source and not for a parity PROOF, which has to build the incumbent beside
the component to compare them (``checks/lint.py::PRODUCTION_ONLY_LAYER_EDGES``). Importing this
package therefore touches no kernel, no runtime and no device.

Three of the names below are public because a model folder cannot do its job without them, and a
tier that makes the honest option unavailable is a tier that gets the dishonest one -- a bare
callable stamped ``provider="test"``, inline arithmetic with no owner in the identity report, or a
private import with a lint waiver:

``place(model, placement)``  the one resolution walk.
``resolve(op, site=...)``    fills a slot with a REAL resolution, through the family facades,
                             refusing BY NAME any set of facts nothing implements.
``Seams(placement, site=)``  builds the placement MOVEMENT -- the column-parallel input wire, the
                             row-parallel K-reduction, the kv gather, the sequence-parallel pair.
                             ``bind_seam`` hands a resolved binding its collective;
                             ``NO_MOVEMENT`` is the impl id a seam records where the placement
                             asks for no movement.

:data:`COMPONENTS` is not a closed set with a folder-local escape hatch; it is the set of kinds the
fleet has more than one checkpoint for. A kind the fleet holds one checkpoint of stays in that
checkpoint's folder; a kind two would copy belongs here (``MLA``, the worked example, is GLM's row
and every DeepSeek-lineage model's).
"""

from ._resolve import OpResolutionError, resolve
from ._seams import NO_MOVEMENT, SeamError, Seams, bind_seam
from ._slots import OpSlots, ResolvedOp, SlotError, Unbound, UnfilledSlotError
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
    "Component",
    "DecoderBlock",
    "Embedding",
    "Inventory",
    "InventoryError",
    "LMHead",
    "LatentAttention",
    "MoE",
    "OpResolutionError",
    "OpSlots",
    "PlacementError",
    "RMSNorm",
    "ResolvedOp",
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
    "resolve",
    "resolved_ops",
    "verify_placed",
]
