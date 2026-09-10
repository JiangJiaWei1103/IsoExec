"""Per-model definitions and the ONE generic contract builder.

A model folder is DATA: `config.py` (the canonical `ModelConfig` + its one-way HF dialect importer),
`weights.py` (logical sub-tensor table with a `ShardAxis` each, dialect map, packing recipes),
`profile.py` (claims, evidence, published precision variants). There is no per-model `contract.py`
and no per-model composition policy: the census is a fold over the layer table, and what a host
binds is compared against what the OTHER host bound (`checks/execution.py`) rather than against a
per-model authored expectation.

"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


class ResolutionError(ValueError):
    """Raised when a model path cannot be turned into a canonical `ModelConfig`."""


#: The supported model set. A checkpoint is dispatched to the folder whose `claims` predicate
#: recognises it -- from the config's OWN architecture facts, never a path substring. Adding a model
#: is adding a folder and a row here.
SUPPORTED = ("glm4_7_flash", "mimo_7b", "qwen3_5_35b_a3b", "qwen3_5_9b", "qwen3_6_27b")


def _folder_for(raw) -> str:
    """Which model folder owns this raw `config.json`."""
    text = raw.get("text_config", raw)
    mt = str(text.get("model_type") or raw.get("model_type") or "")
    hidden = text.get("hidden_size")
    if mt == "mimo":
        return "mimo_7b"
    if mt == "glm4_moe_lite":
        return "glm4_7_flash"
    if mt in ("qwen3_5_moe", "qwen3_5_moe_text"):
        return "qwen3_5_35b_a3b"
    if mt in ("qwen3_5", "qwen3_5_text") and (text.get("output_gate_type") == "swish" or hidden == 5120):
        return "qwen3_6_27b"
    if mt in ("qwen3_5", "qwen3_5_text"):
        return "qwen3_5_9b"
    raise ResolutionError(
        f"no model folder claims this checkpoint (model_type={mt!r}, hidden_size={hidden!r}); "
        f"supported: {list(SUPPORTED)}. Add a folder under models/ rather than widening a predicate."
    )


def config_for(model_path: str):
    """The canonical `ModelConfig` for a checkpoint directory, through its own folder's importer."""
    import json

    cfg_path = os.path.join(model_path or "", "config.json")
    if not os.path.isfile(cfg_path):
        raise ResolutionError(
            f"no config.json at {model_path!r}: the unified path builds its contract from the "
            f"checkpoint's own config through models/<model>/config.py::import_hf, so a readable "
            f"config.json is the entry condition"
        )
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    import importlib

    folder = _folder_for(raw)
    mod = importlib.import_module(f"{__name__}.{folder}")
    return mod.config_from_hf(raw)


#: The published precision variants, per model family. A family with no entry has no published
#: variant and cannot be run: precision is a variant a model folder SHIPS, never one a caller invents.
def _precision_variants(config) -> dict:
    """The ``{variant name: {region -> ForwardPrecision}}`` table the config's family publishes."""
    from .qwen3_5_35b_a3b import MODEL_ID as QWEN35_ID
    from .qwen3_5_35b_a3b import precision_variants as qwen35_variants

    from .mimo_7b import precision_variants as mimo_variants
    from .glm4_7_flash import precision_variants as glm_variants
    known = {QWEN35_ID: qwen35_variants, "mimo": mimo_variants, "glm4_7_flash": glm_variants}
    family = config.model_id.split("/", 1)[0]
    for pid, variants in known.items():
        if family == pid or family.startswith(pid + "_"):
            return variants
    raise ResolutionError(
        f"no model folder publishes precision variants for model_id {config.model_id!r} "
        f"(known families: {sorted(known)}); an unknown model must never run under a guessed precision"
    )


def precision_for(config, variant: str) -> dict:
    """A PUBLISHED precision variant, materialized over this config's census.

    The one generic entry point for check 2's precision half. Precision is a mapping BESIDE the
    config (``models/precision.py``): the same model at two variants is one model, and it is the
    execution digest -- not the config digest -- that tells the two runs apart.
    """
    variants = _precision_variants(config)
    if variant not in variants:
        raise ResolutionError(
            f"precision variant {variant!r} is not published for {config.model_id!r} "
            f"(published: {sorted(variants)}); the surface never synthesizes a variant"
        )
    from .precision import expand_precision

    return expand_precision(variants[variant], config)


# `build_for` stood here: it dispatched a checkpoint to the generic contract builder, and it went
# with the builder (M6.3). What a caller wanted from it -- "give me the composition this checkpoint
# resolves to" -- is `config_for(path)` plus the host's own `api.build`, and what it is compared
# against is the OTHER SIDE's resolved table, not a second derivation from the same file.


__all__ = ["ResolutionError", "SUPPORTED", "config_for", "precision_for"]


def weight_dialect_for(config):
    """The model family's checkpoint I/O vocabulary, shared by every host."""
    import importlib
    family = config.model_id.split("/", 1)[0]
    if family == "mimo":
        folder = "mimo_7b"
    elif family == "glm4_7_flash":
        folder = "glm4_7_flash"
    elif family == "qwen3_5" or family.startswith("qwen3_5_"):
        folder = "qwen3_5_35b_a3b"
    else:
        raise ResolutionError(f"no checkpoint weight dialect for model_id {config.model_id!r}")
    return importlib.import_module(f"{__name__}.{folder}.weights")
