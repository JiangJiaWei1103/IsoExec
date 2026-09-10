"""The unified-model schema: what a model IS, stated once.

Five modules, and each answers one question:

* ``model.py`` -- the ``ModelConfig``: ``Attn`` / ``GDN`` / ``Mlp`` / ``Mtp`` and the materialized
  ``(mixer, mlp)`` layer table, plus the layout helpers that map a row index to its namespace.
* ``digest.py`` -- the config's JSON form and its sha256. The JSON is the format; the dataclasses
  are its typed view. There is no second serializer.
* ``params.py`` -- what a model's tensors declare: ``ShardAxis``, ``TieDecl``, ``PackingRecipe``,
  ``DialectMap``, ``StateSpec``.
* ``sequence.py`` -- ``SequenceContext``: what a host hands the model about the packed batch.
* ``kinds.py`` / ``validate.py`` -- the site fold and census, and the arithmetic every config must
  satisfy.

``run.py`` holds the placement and ``RunConfig`` types the contract layer and the hosts pass around.

Importing this package has no side effects and needs only the standard library; torch is touched
only inside ``register_pytrees()``, which ``common/`` calls explicitly.
"""

from .digest import (
    ConfigFormatError,
    config_digest,
    config_from_json,
    config_json,
)
from .kinds import (
    REGION_IDS,
    STACK_SITES,
    KindError,
    RegionDecl,
    census,
    mixer_sites,
    mlp_sites,
    record_sites,
    region_ids_used,
    regions,
    row_sites,
    sites,
    spans,
)
from .model import (
    GDN,
    MLA,
    MIXER_KINDS,
    Attn,
    Mlp,
    ModelConfig,
    Mtp,
    Row,
    decoder_rows,
    layer_ns,
    mtp_depths,
    mtp_rows,
    n_decoder,
)
from .params import (
    SHARD_KINDS,
    DialectMap,
    PackingRecipe,
    ShardAxis,
    StateSpec,
    TieDecl,
    col,
    expert,
    replicated,
    row,
)
from .run import SIDES, Axis, Placement, PlacementSpec, RunConfig
from .sequence import SequenceContext, register_pytrees
from .validate import SchemaValidationError, validate_config

__all__ = [
    "MLA",
    # model
    "Attn",
    "GDN",
    "Mlp",
    "Mtp",
    "ModelConfig",
    "Row",
    "MIXER_KINDS",
    "n_decoder",
    "decoder_rows",
    "mtp_rows",
    "mtp_depths",
    "layer_ns",
    # digest
    "ConfigFormatError",
    "config_json",
    "config_digest",
    "config_from_json",
    # params
    "SHARD_KINDS",
    "ShardAxis",
    "col",
    "row",
    "replicated",
    "expert",
    "StateSpec",
    "TieDecl",
    "PackingRecipe",
    "DialectMap",
    # sequence
    "SequenceContext",
    "register_pytrees",
    # run / placement
    "Axis",
    "Placement",
    "PlacementSpec",
    "RunConfig",
    "SIDES",
    # kinds / census
    "REGION_IDS",
    "STACK_SITES",
    "RegionDecl",
    "KindError",
    "mixer_sites",
    "mlp_sites",
    "row_sites",
    "record_sites",
    "sites",
    "census",
    "region_ids_used",
    "regions",
    "spans",
    # validate
    "SchemaValidationError",
    "validate_config",
]
