"""Canonical model discovery, construction and deployment metadata. Construction registers meta
tensors; placement resolves implementations later.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from types import ModuleType
from typing import TYPE_CHECKING
from .execution_profile import ExecutionProfile, execution_config

if TYPE_CHECKING:
    from torch import nn

    from isoexec.model.v2 import ModelSource
    from isoexec.models.precision import ForwardPrecision
    from isoexec.schema import ModelConfig

logger = logging.getLogger(__name__)


class ResolutionError(ValueError):
    """Raised when a model path cannot be turned into a canonical `ModelConfig`."""


#: The supported model set. A checkpoint is dispatched to the folder whose `claims` predicate
#: recognises it -- from the config's own architecture facts, never a path substring. Adding a model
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


def raw_config_for(model_path: str) -> dict[str, object]:
    """Read the checkpoint's raw ``config.json`` once. Avoid ``AutoConfig`` defaults, which would
    change the fields seen by strict importers.
    """
    import json

    cfg_path = os.path.join(model_path or "", "config.json")
    if not os.path.isfile(cfg_path):
        raise ResolutionError(
            f"no config.json at {model_path!r}: the unified path builds its contract from the "
            f"checkpoint's own config through models/<model>/config.py::import_hf, so a readable "
            f"config.json is the entry condition"
        )
    with open(cfg_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def config_for(model_path: str, *, execution_profile: ExecutionProfile | None = None) -> ModelConfig:
    """The canonical `ModelConfig` for a checkpoint directory, through its own folder's importer."""
    import importlib

    raw = raw_config_for(model_path)
    mod = importlib.import_module(f"{__name__}.{_folder_for(raw)}")
    return mod.config_from_hf(execution_config(mod.__name__, raw, execution_profile))


#: The published precision variants, per model family. A family with no entry has no published
#: variant and cannot be run: precision is a variant a model folder ships, never one a caller invents.
def _precision_variants(config: ModelConfig) -> dict[str, dict[str, ForwardPrecision]]:
    """The ``{variant name: {region -> ForwardPrecision}}`` table the config's family publishes."""
    import importlib

    folder = _folder_for_config(config)
    module = importlib.import_module(f"{__name__}.{folder}")
    variants = getattr(module, "precision_variants", None)
    if variants is None:
        raise ResolutionError(f"models/{folder}/ publishes no precision variants for {config.model_id!r}")
    return variants


def precision_for(config: ModelConfig, variant: str) -> dict[str, ForwardPrecision]:
    """Materialize a published precision variant over the model census. Precision changes execution
    identity without changing model configuration identity.
    """
    variants = _precision_variants(config)
    if variant not in variants:
        raise ResolutionError(
            f"precision variant {variant!r} is not published for {config.model_id!r} "
            f"(published: {sorted(variants)}); the surface never synthesizes a variant"
        )
    from isoexec.models.precision import expand_precision

    return expand_precision(variants[variant], config)


def _folder_for_config(config: ModelConfig) -> str:
    """Return the family package publishing metadata for this resolved config. Several
    checkpoint-specific importers may share one publishing family.
    """
    family = config.model_id.split("/", 1)[0]
    if family == "mimo":
        return "mimo_7b"
    if family == "glm4_7_flash":
        return "glm4_7_flash"
    if family == "qwen3_5" or family.startswith("qwen3_5_"):
        return "qwen3_5_35b_a3b"
    raise ResolutionError(
        f"no model folder publishes for model_id {config.model_id!r} (families with a publishing "
        f"folder: mimo, glm4_7_flash, qwen3_5*); add the folder rather than widening a predicate"
    )


def weight_dialect_for(config: ModelConfig) -> ModuleType:
    """The model family's checkpoint I/O vocabulary, shared by every host."""
    import importlib

    return importlib.import_module(f"{__name__}.{_folder_for_config(config)}.weights")


def gemm_census_for(config: ModelConfig, *, tp: int, etp: int) -> tuple[object, ...]:
    """Return the family's published dense GEMM census at the requested parallelism. Refuse when
    the package has no census, since an empty census would falsely claim no GEMMs.
    """
    import importlib

    folder = _folder_for_config(config)
    module = f"{__name__}.{folder}.profile"
    try:
        profile = importlib.import_module(module)
    except ModuleNotFoundError as e:
        if e.name != module:  # a real import failure inside the profile, not a missing profile
            raise
        raise ResolutionError(
            f"models/{folder}/ publishes no profile.py, so there is no GEMM census for model_id "
            f"{config.model_id!r}; add gemm_census(config, tp, etp) there rather than borrowing "
            f"another folder's site list"
        ) from e
    census = getattr(profile, "gemm_census", None)
    if census is None:
        raise ResolutionError(
            f"models/{folder}/profile.py publishes no gemm_census(), so there is no GEMM census for "
            f"model_id {config.model_id!r}"
        )
    return tuple(census(config, tp=int(tp), etp=int(etp)))


# The construction surface lives beside each family's schema and checkpoint metadata.
FOLDER_SURFACE = ("Model", "model_config_from_hf")


def component_folder_for(raw: Mapping[str, object]) -> str:
    """The canonical model package selected by a checkpoint's architecture facts."""
    return f"{__name__}.{_folder_for(raw)}"


def component_model_for(model_path: str, *, execution_profile: ExecutionProfile | None = None) -> nn.Module:
    """Read a checkpoint directory once and construct its unplaced model on meta."""
    raw = raw_config_for(model_path)
    folder = component_folder_for(raw)
    return build_component_model(folder, execution_config(folder, raw, execution_profile))


def build_component_model(folder: str | ModelSource, hf_config: Mapping[str, object]) -> nn.Module:
    """Construct an unplaced model from a V1 folder or an explicit V2 source.

    String folders keep the V1 exports and importer. A V2 source uses its own
    config.py and model.py without requiring V1 schema metadata or family routing.
    This preparation step does not install a runtime or admit distributed execution.
    """
    from isoexec.model.v2 import ModelSource

    if isinstance(folder, ModelSource):
        return folder.build_meta(hf_config)

    return _build_v1_component_model(folder, hf_config)


def _build_v1_component_model(folder: object, hf_config: Mapping[str, object]) -> nn.Module:
    """Keep V1 construction beside its original discovery and error contract."""
    import importlib

    if not isinstance(folder, str):
        raise ResolutionError(
            "V1 construction requires a package string; use isoexec.models.build_component_model "
            "for an explicit V2 ModelSource"
        )
    try:
        module = importlib.import_module(folder)
    except ImportError as exc:
        raise ResolutionError(
            f"{folder!r} is not importable: the component tier builds from a model folder that "
            f"ships {list(FOLDER_SURFACE)}"
        ) from exc
    missing = [name for name in FOLDER_SURFACE if not hasattr(module, name)]
    if missing:
        raise ResolutionError(f"{folder} does not export {missing}; that is the component tier's folder surface")
    return module.Model(module.model_config_from_hf(dict(hf_config)))


__all__ = [
    "FOLDER_SURFACE",
    "ResolutionError",
    "SUPPORTED",
    "build_component_model",
    "component_folder_for",
    "component_model_for",
    "config_for",
    "gemm_census_for",
    "precision_for",
    "raw_config_for",
    "weight_dialect_for",
]
