"""The component tier: the model a host composes, above the ops and in place of ``common/``.

A model author writes ``isoexec.nn.Attention(hidden=..., heads=...)`` and a ``forward``. There is no
op table, no ``cfg`` row and no namespace string: a component declares what it holds
(``tensor_axes``, ``state_specs``, ``facts``) and fills a closed set of op slots at exactly one
moment, ``apply_placement``.

Four tiers, each importing only to its right, and the edges are linted (``checks/lint.py``,
``docs/nn-component-api.md`` section 7):

    nn  ->  ops  ->  common  ->  schema

This tier uses exactly one of those arrows. It reaches ``ops`` for kernels and ``schema`` for the
vocabulary a model is described in, and it does not reach ``common`` at all -- see below.

``nn -> ops`` is permitted; ``ops -> nn``, ``nn -> runtimes`` and ``nn -> common`` are not, and none
of them has an exemption mechanism. ``common -> ops`` stays forbidden exactly as it was. Importing
this package therefore touches no kernel, no runtime and no device: the family facades are
import-light and arch-lazy, and the ops they front are reached only from ``apply_placement``.

``nn -> common`` used to be permitted, and the tier used it in nine modules for five small things:
the held-dtype names, ``LogicalTensor``, the fused-projection pair, the rope tables and the
norm-convention guard. A component tier that imports the package it REPLACES is a refactor half
done, and each of those had a home it belonged in rather than a tier it was nearest to. The
declarations went DOWN to ``schema/params.py``, where ``StateSpec`` already states a held dtype and
where the logical tensor both walks produce is now one type; the torch went to ``core/linear.py``
and ``core/rope.py``, under BOTH model tiers, for the reason ``core/bindings.py`` states about
itself -- something two tiers on either side of a forbidden edge must name belongs under both of
them; and the convention post-condition turned out to be this tier's own sentence, stated in
``_resolve.py`` beside the accelerator arm's. The rule is linted for production source and not for a
parity PROOF, which has to build the incumbent beside the component to compare them
(``checks/lint.py::PRODUCTION_ONLY_LAYER_EDGES``).

Three of the names below are public because a model folder cannot do its job without them, and the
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
``Seams(placement, site=)``  builds the placement MOVEMENT -- the column-parallel input wire, the
                             row-parallel K-reduction, the kv gather, the sequence-parallel pair --
                             and is reached on a placed component as ``self.seams``. It is here
                             because the paragraph above was only two thirds true while it was not.
                             ``resolve`` published one of the three fill paths of
                             ``docs/nn-component-api.md`` section 1 and ``attach_core`` is the
                             adapter's own; placement movement had no public name, so the author
                             this package spent a paragraph giving an honest option could fill
                             ``mm`` honestly and then had to reach into ``_seams`` for ``tp_copy``
                             -- the same lint waiver, one fill path over, reached by the component
                             this tier was arguing it welcomed. ``bind_seam`` and ``NO_MOVEMENT``
                             come with it: the first is how a resolved binding that reduces over a
                             sharded contraction is handed its collective, and the second is the
                             impl id a seam records where the placement asks for no movement, which
                             a component reads to decide whether a seam moved anything at all.

WHAT IS IN THIS TIER AND WHAT IS IN A MODEL FOLDER
==================================================
:data:`COMPONENTS` is not a closed set with a folder-local escape hatch; it is the set of kinds the
fleet has more than one checkpoint for. ``MLA`` is the worked example: it arrived in a model folder,
its own header argued it was one architecture's row and several checkpoints' -- GLM, and every
DeepSeek-lineage model -- and the engine adapter had already grown a row kind and a ``LatentLive``
record for it, which is infrastructure knowing about the kind. A kind the fleet holds one checkpoint
of stays in that checkpoint's folder; a kind two would copy belongs here, and the public surface
above is what makes the first of those a real option rather than a private import.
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
