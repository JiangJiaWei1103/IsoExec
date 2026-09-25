"""Per-model definitions and the ONE generic contract builder.

A model folder is DATA: `config.py` (the canonical `ModelConfig` + its one-way HF dialect importer),
`weights.py` (logical sub-tensor table with a `ShardAxis` each, dialect map, packing recipes),
`profile.py` (claims, evidence, published precision variants). There is no per-model `contract.py`
and no per-model composition policy: the census is a fold over the layer table, and what a host
binds is compared against what the OTHER host bound (`checks/execution.py`) rather than against a
per-model authored expectation.

A folder that also ships the COMPONENT tier ships two more names beside those -- `Model` and
`import_hf` -- and :func:`build_component_model` at the bottom of this file is the one call that
turns a folder NAME into a model. Every host makes it: the vLLM engine, the SGLang engine and the
trainer launcher alike, each from the folder its own deployment door named.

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


def raw_config_for(model_path: str) -> dict:
    """The checkpoint's RAW ``config.json``, as a dict.

    The one read of that file, because it is the one file every routing answer below is a function
    of. Deliberately NOT a transformers ``AutoConfig``: ``to_dict()`` on one adds the defaults the
    strict importers refuse by name, so a folder handed that would import a checkpoint nobody wrote.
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


def config_for(model_path: str):
    """The canonical `ModelConfig` for a checkpoint directory, through its own folder's importer."""
    import importlib

    raw = raw_config_for(model_path)
    mod = importlib.import_module(f"{__name__}.{_folder_for(raw)}")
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


def _folder_for_config(config) -> str:
    """Which model folder PUBLISHES for an already-resolved `ModelConfig`.

    The family half of ``model_id`` and nothing else -- the same fact `_folder_for` reads off a raw
    `config.json`, asked of the config instead of the file. The two answers can differ, on purpose:
    `_folder_for` routes a checkpoint to the folder whose `config.py` IMPORTS it (Qwen3.5-9B has its
    own), while a folder PUBLISHES for the whole family it shares an importer and a stack with (the
    9B's importer is the 35B-A3B's), so both land on `qwen3_5_35b_a3b` here.

    One table, because there was nearly a second one: a family that publishes weights but not a
    census would otherwise be a matter of which of two lists someone remembered to add a row to.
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


def weight_dialect_for(config):
    """The model family's checkpoint I/O vocabulary, shared by every host."""
    import importlib

    return importlib.import_module(f"{__name__}.{_folder_for_config(config)}.weights")


def gemm_census_for(config, *, tp: int, etp: int) -> tuple:
    """The dense forward GEMM census the config's OWN folder publishes, at a concrete parallelism.

    The generic entry point for the install-coverage half, beside `precision_for` and for the same
    reason: a census is a claim a model folder SHIPS about the model it describes, never one a
    generic caller derives for a checkpoint nobody profiled. `ops/mm/mm_shapes.py` used to name
    `qwen3_5_35b_a3b.profile` directly, so every checkpoint -- MiMo and GLM-4.7-Flash included --
    was censused against the Qwen3.5 folder's site list and the coverage banner reported shapes for
    sites those models do not have.

    REFUSES when the folder publishes no `profile.gemm_census`. The alternative -- an empty census --
    reads to every caller as "this model runs no dense GEMMs", which is the same wrong answer with
    the evidence removed: `census_union` would admit nothing and `_admit_shapes` would record no
    reason why. A refusal names the model and the folder that owes the census.
    """
    import importlib

    folder = _folder_for_config(config)
    module = f"{__name__}.{folder}.profile"
    try:
        profile = importlib.import_module(module)
    except ModuleNotFoundError as e:
        if e.name != module:  # a real import failure INSIDE the profile, not a missing profile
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


#: What a model folder owes the COMPONENT tier: the model class and its own HF importer. The
#: incumbent tier's folder surface is `config.py`/`weights.py`/`profile.py`, above; a folder that
#: ships an ``isoexec.nn`` model ships these two beside them.
FOLDER_SURFACE = ("Model", "import_hf")

#: Which folder ships the COMPONENT model for each folder `_folder_for` routes a checkpoint to.
#: Two rows per family and not one, for as long as the two tiers live in two folders: the incumbent
#: folder owns `config.py`/`weights.py`/`profile.py` and the component folder owns `Model`. When the
#: component folders take the incumbent names this table collapses into `_folder_for` and the
#: distinction disappears -- which is the point, and why it is a table and not a suffix rule.
COMPONENT_FOLDERS = {
    "glm4_7_flash": "glm4_7_flash_experimental",
    "mimo_7b": "mimo_7b_experimental",
    "qwen3_5_35b_a3b": "qwen3_5_35b_experimental",
    "qwen3_5_9b": "qwen3_5_9b_experimental",
    "qwen3_6_27b": "qwen3_6_27b_experimental",
}


def component_folder_for(raw) -> str:
    """The importable module path of the folder whose ``Model`` this raw `config.json` builds.

    The component half of :func:`_folder_for`, and routed off the SAME fact -- the checkpoint's own
    architecture -- so a deployment cannot put the trainer and an engine on two different models by
    naming two folders. It is a routing answer rather than a deployment declaration for exactly the
    reason `config_for` is one: which model a checkpoint IS is not a thing an operator chooses.
    """
    folder = _folder_for(raw)
    component = COMPONENT_FOLDERS.get(folder)
    if component is None:
        raise ResolutionError(
            f"models/{folder}/ ships no component model, so this checkpoint has no tree to build; "
            f"add its folder and a COMPONENT_FOLDERS row rather than naming another family's"
        )
    return f"{__name__}.{component}"


def component_model_for(model_path: str):
    """The UNPLACED, meta-constructed ``isoexec.nn`` model for a checkpoint DIRECTORY.

    :func:`config_for`'s counterpart, and the one call a host makes when it holds a path: it routes
    and it builds, off one read of one file, so the carrier `ModelConfig` and the model tree are two
    answers about the same checkpoint rather than two things a caller pairs up by hand.
    """
    raw = raw_config_for(model_path)
    return build_component_model(component_folder_for(raw), raw)


def build_component_model(folder: str, hf_config):
    """The folder's ``Model``, on meta, over its own importer's config.

    Two calls into one module and no third source of truth: the family config comes from the SAME
    folder as the model, so a checkpoint field the folder reads differently from the incumbent
    importer is a difference the two tiers' own configs carry rather than one this file bridges.

    It lives here, with the rest of the model-folder contract, because it is host-neutral: a vLLM
    engine, an SGLang engine and the SkyRL trainer launcher all build their component model with
    this one call, from the folder name their own deployment door gave them
    (``runtimes/vllm/registration.COMPONENT_MODEL_KEY``, ``runtimes/sglang/entry.COMPONENT_MODEL_KEY``).
    It stood in ``runtimes/vllm/surface.py``, which made a trainer name the vLLM runtime to build
    its own model.

    The folder is usually ROUTED and not named: :func:`component_folder_for` answers it from the
    checkpoint's own architecture, and :func:`component_model_for` is this call beside that routing
    for a caller that holds a path. This one takes the folder by name because vLLM and SGLang hold a
    config their framework already read rather than a directory.
    """
    import importlib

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
    return module.Model(module.import_hf(dict(hf_config)))


# `build_for` stood here: it dispatched a checkpoint to the generic contract builder, and it went
# with the builder (M6.3). What a caller wanted from it -- "give me the composition this checkpoint
# resolves to" -- is `config_for(path)` plus the host's own `api.build`, and what it is compared
# against is the OTHER SIDE's resolved table, not a second derivation from the same file.


__all__ = [
    "COMPONENT_FOLDERS",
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
