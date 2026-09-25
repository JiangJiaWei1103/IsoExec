"""Which MODEL TIER a SkyRL run builds, stated once for both of its processes.

A SkyRL run is two processes with one model: a Megatron trainer this package constructs, and a vLLM
rollout engine vLLM constructs from its own config. Both can be built at either tier -- the
incumbent ``common.Stack`` assembled from a ``ModelConfig`` and an ``OpTable``, or an ``isoexec.nn``
component model a model folder ships -- and the two MUST be built at the same one: the tiers
compose the same numerics but state their composition through different doors, and a trainer on one
with an engine on the other fails the handshake by digest rather than by name.

So the choice is made ONCE, here, and each side is told in the vocabulary its own host already
reads:

* the TRAINER takes the tier as a constructed model (``api.build(..., component_model=)``), because
  its caller -- :func:`~isoexec.integrations.skyrl.megatron.build_module` -- constructs the model;
* the ENGINE takes it as ``additional_config["isoexec"]["component_model"]``, because its caller is
  vLLM. That key is :data:`~isoexec.runtimes.vllm.registration.COMPONENT_MODEL_KEY`, imported rather
  than respelled, and :func:`declare_to_engine` refuses to overwrite a different value a deployment
  set by hand instead of silently winning.

It names a model FOLDER and not a boolean, for the reason ``models/__init__`` states in full:
``models/__init__`` routes a checkpoint to the folder whose ``config.py`` imports it, and that
routing has not been extended to the component tier. Until it is, a deployment that wants the
component tier says which folder it means. ``None`` -- the default, and what every shipped
deployment runs -- is the incumbent ``Stack``, and it is not a fallback: nothing here resolves a
folder from a checkpoint.

Nothing here imports an IsoExec RUNTIME at module scope, deliberately. Half of what
``install_trainer_kernels`` does is ``setdefault`` the production flag set that import-time readers
-- the fla shim, the GDN kernels -- consult, so a launcher module that pulled a runtime in on
import could fix one of those answers before the launcher had applied the env.
"""

from __future__ import annotations

import json
import os
from typing import Any, MutableMapping

#: The SkyRL trainer-config field a deployment names its model folder in. Read through ``getattr``
#: (:func:`declared`) so this integration works against a SkyRL that does not ship the field yet --
#: the same way ``config.resolve`` reads ``trainer.rollout_logprob_comparison``.
CONFIG_FIELD = "isoexec_component_model"

#: The field's full path, for refusals a user has to act on.
CONFIG_PATH = f"trainer.{CONFIG_FIELD}"


def declared(trainer) -> str | None:
    """The model folder ``cfg.trainer`` names, or ``None`` for the incumbent ``Stack``.

    Refuses a folder declared beside ``enable_isoexec=false``: that configuration asks for a tier of
    a model this integration never builds, and answering it with the framework's own model would be
    the one thing a tier declaration must not do quietly.
    """
    folder = getattr(trainer, CONFIG_FIELD, None)
    if folder is None:
        return None
    if not isinstance(folder, str) or not folder.strip():
        raise ValueError(
            f"{CONFIG_PATH} names the model folder the component tier builds from (an importable "
            f"module path, e.g. 'isoexec.models.qwen3_5_35b_experimental'), got {folder!r}"
        )
    if not trainer.enable_isoexec:
        raise ValueError(
            f"{CONFIG_PATH}={folder!r} selects the IsoExec model tier, and trainer.enable_isoexec is "
            f"false, so this run builds no IsoExec model at all. Set trainer.enable_isoexec=true, or "
            f"leave {CONFIG_PATH} unset."
        )
    return folder.strip()


def name(folder: str | None) -> str:
    """``"stack"`` or ``"component"`` -- the tier, spelled as the receipts spell it."""
    from isoexec.runtimes.engine_surface import COMPONENT_TIER, STACK_TIER

    return STACK_TIER if folder is None else COMPONENT_TIER


def declare_to_engine(additional_config: MutableMapping[str, Any], folder: str | None) -> None:
    """State this run's tier at the ENGINE's own door, and refuse a hand-set one that disagrees.

    ``additional_config`` is the engine kwarg vLLM hands its wrapper; its ``"isoexec"`` sub-mapping
    is where :func:`~isoexec.runtimes.vllm.registration.component_model_folder` reads the tier. A
    deployment can also write that key directly, and one that wrote a DIFFERENT value than
    :data:`CONFIG_PATH` resolves to has configured a trainer and an engine on two tiers -- refused
    here, by name, rather than three hours later as an execution-digest mismatch.
    """
    from isoexec.runtimes.vllm.registration import COMPONENT_MODEL_KEY

    settings = additional_config.setdefault("isoexec", {})
    held = settings.get(COMPONENT_MODEL_KEY)
    if held is not None and held != folder:
        raise ValueError(
            f"generator.inference_engine.engine_init_kwargs.additional_config.isoexec."
            f"{COMPONENT_MODEL_KEY}={held!r} puts the rollout engine on the {name(held)} tier while "
            f"{CONFIG_PATH}={folder!r} puts the trainer on the {name(folder)} tier. One run is one "
            f"tier: state it once, in {CONFIG_PATH}, and leave the engine's key unset."
        )
    if folder is not None:
        settings[COMPONENT_MODEL_KEY] = folder


def trainer_model(folder: str | None, model_path: str):
    """The UNPLACED, meta-constructed ``isoexec.nn`` model ``api.build(component_model=)`` takes,
    or ``None`` for the incumbent tier.

    Built through :func:`isoexec.models.build_component_model` -- the ONE call every host makes of a
    model folder, engines included -- so a folder that reads a checkpoint field differently from the
    incumbent importer reads it the same way on both sides of the run or not at all. What differs is
    only where the raw config comes from: vLLM has already read one, and a trainer launcher has the
    checkpoint directory instead.

    MUST be called after ``install_trainer_kernels``: half of what that install does is set the
    production flag set the fla shim and the GDN kernels read at IMPORT time, and constructing a
    folder's model imports them.
    """
    if folder is None:
        return None
    from isoexec.models import build_component_model

    return build_component_model(folder, _raw_hf_config(model_path))


def _raw_hf_config(model_path: str) -> dict:
    """The checkpoint's RAW ``config.json``, which is what a folder's ``import_hf`` reads.

    The same file and the same refusal condition as ``models.config_for``; not a transformers
    ``AutoConfig``, whose ``to_dict()`` adds defaults the strict importers refuse by name.
    """
    path = os.path.join(model_path or "", "config.json")
    if not os.path.isfile(path):
        raise ValueError(
            f"no config.json at {model_path!r}: {CONFIG_PATH} builds the component model from the "
            f"checkpoint's own config through the folder's import_hf, so a readable config.json is "
            f"the entry condition"
        )
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def attested_ops(unified, *, component: bool) -> dict[str, str]:
    """``{op id: impl id}`` this stage bound -- what the worker logs and carries as its attestation.

    The two tiers hold their composition in different objects: the ``Stack``'s is the ``OpTable`` on
    ``model.unified.ops``, and a component model has no table at all -- ``nn.place`` resolved every
    slot on the tree itself. Both are read here through ``checks/execution``'s two record adapters,
    which is the SAME pair ``state_for`` folds into ``digests.execution``, so this map and the digest
    can never describe two different compositions. (It is also why this is not
    ``model.unified.ops[...]`` guarded by a ``hasattr``: the tier is a declaration the caller
    already made, not a shape to sniff.)
    """
    from isoexec.checks.execution import records_from_table, records_from_tree

    records = records_from_tree(unified) if component else records_from_table(unified.ops)
    return {record.op: record.impl for record in records}


__all__ = [
    "CONFIG_FIELD",
    "CONFIG_PATH",
    "attested_ops",
    "declare_to_engine",
    "declared",
    "name",
    "trainer_model",
]
