"""The unified-model schema: what a model IS, stated once.

Each module answers one question:

* ``model.py`` -- the ``ModelConfig``: ``Attn`` / ``GDN`` / ``Mlp`` / ``Mtp`` and the materialized
  ``(mixer, mlp)`` layer table, plus the layout helpers that map a row index to its namespace.
* ``digest.py`` -- the config's JSON form and its sha256. The JSON is the format; the dataclasses
  are its typed view. There is no second serializer.
* ``params.py`` -- what a model's tensors declare: ``ShardAxis``, ``TieDecl``, ``PackingRecipe``,
  ``DialectMap``, ``StateSpec``, ``LogicalTensor``, and the held-dtype names ``TORCH_DTYPES`` /
  ``torch_dtype`` resolve.
* ``sequence.py`` -- ``SequenceContext``: what a host hands the model about the packed batch,
  and ``make_sequence_context``, the checked constructor every host builds one through.
* ``kinds.py`` / ``validate.py`` -- the site fold and census, and the arithmetic every config must
  satisfy.
* ``vocabulary.py`` -- the fold from a config to EVERY logical tensor the model holds
  (``sub_tensor_table``), which is the independent oracle a live tree's inventory is compared
  against, and ``ties_for``.
* ``state.py`` -- the fold from a config to the engine-side cache each row DECLARES
  (``state_specs``), so a host can size a paged cache before a model exists.

``run.py`` holds the placement and ``RunConfig`` types the contract layer and the hosts pass around.

The last two arrived when ``common/`` was dissolved. Neither was ever the retired ``Stack``'s:
both are folds over a ``ModelConfig``, they answer at meta stage before any model exists, and both
are compared against what a placed ``isoexec.nn`` tree reports about itself. That comparison is only
worth running while the two sides cannot reach each other, and the tier edge here is the thing that
guarantees it -- ``schema/`` imports nothing above itself.

Importing this package has no side effects and needs only the standard library. Torch is touched
only inside two functions, each called explicitly and never at import: ``register_pytrees()``, which
a host calls before it runs a model, and ``torch_dtype()``, which resolves a held-dtype name a
declaration here already states.
"""

from .digest import (
    ConfigFormatError,
    config_digest,
    config_from_json,
    config_json,
)
from .kinds import (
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
    TORCH_DTYPES,
    DialectMap,
    HeldDtypeError,
    LogicalTensor,
    PackingRecipe,
    ShardAxis,
    StateSpec,
    TieDecl,
    col,
    expert,
    replicated,
    row,
    torch_dtype,
)
from .run import SIDES, Axis, Placement, PlacementSpec, RunConfig, ShardError
from .sequence import SequenceContext, make_sequence_context, num_tokens, register_pytrees
from .state import attention_state_specs, gdn_state_specs, row_state_specs, state_specs
from .validate import SchemaValidationError, validate_config
from .vocabulary import (
    EXPERT,
    REPL,
    ROW1,
    SUM_OVER_TP,
    VocabularyError,
    attention_vocabulary,
    dense_vocabulary,
    gdn_vocabulary,
    mla_vocabulary,
    moe_vocabulary,
    mtp_glue_vocabulary,
    row_vocabulary,
    stack_vocabulary,
    sub_tensor_table,
    ties_for,
)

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
    "LogicalTensor",
    "TORCH_DTYPES",
    "torch_dtype",
    "HeldDtypeError",
    # sequence
    "SequenceContext",
    "make_sequence_context",
    "num_tokens",
    "register_pytrees",
    # vocabulary: the config -> logical tensor fold
    "VocabularyError",
    "REPL",
    "SUM_OVER_TP",
    "ROW1",
    "EXPERT",
    "attention_vocabulary",
    "mla_vocabulary",
    "gdn_vocabulary",
    "moe_vocabulary",
    "dense_vocabulary",
    "row_vocabulary",
    "stack_vocabulary",
    "mtp_glue_vocabulary",
    "sub_tensor_table",
    "ties_for",
    # state: the config -> declared cache fold
    "attention_state_specs",
    "gdn_state_specs",
    "row_state_specs",
    "state_specs",
    # run / placement
    "Axis",
    "Placement",
    "PlacementSpec",
    "RunConfig",
    "SIDES",
    "ShardError",
    # kinds / census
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
