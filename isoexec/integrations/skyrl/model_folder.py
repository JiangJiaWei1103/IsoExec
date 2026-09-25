"""Which model FOLDER a SkyRL run builds, resolved once for both of its processes.

(This module was ``tier.py``, when a run had two model tiers to choose between. It has one, so the
choice is gone and the name went with it: what is left is the routing and the two doors.)

A SkyRL run is two processes with one model: a Megatron trainer this package constructs, and a vLLM
rollout engine vLLM constructs from its own config. Both build an ``isoexec.nn`` component model a
model folder ships, and both MUST build it out of the SAME folder -- two folders are two models, and
that disagreement surfaces as an execution-digest mismatch three hours in rather than as a name.

So the folder is resolved ONCE, here, from the checkpoint's own architecture
(:func:`~isoexec.models.component_folder_for`), and each side is told in the vocabulary its own host
already reads:

* the TRAINER takes it as a constructed model (``api.build(..., component_model=)``), because its
  caller -- :func:`~isoexec.integrations.skyrl.megatron.build_module` -- constructs the model;
* the ENGINE is told NOTHING, because it is pointed at the same checkpoint and routes it through
  the same :func:`~isoexec.models.component_folder_for`
  (``runtimes/vllm/registration.component_model_folder``). A launcher that restated the folder at
  the engine's door would be a second place for one answer to be wrong; both engines still honour
  an explicitly-set key, and refuse one that disagrees with the routing.

There is no configuration field, deliberately. One used to stand here --
:data:`RETIRED_FIELD` -- and it named the folder because the run had two model TIERS to choose
between and the routing below had not been extended to the second one. With one tier there is
nothing to choose: which model a checkpoint IS is a fact about the checkpoint, exactly as
``models.config_for`` treats it, and an operator who could name a different folder could only name a
wrong one. The field is still read, once, by :func:`refuse_retired_field` -- to REFUSE it. SkyRL
still ships it, and a setting this package silently stopped honouring is the one thing a retired
knob must not be.

Nothing here imports an IsoExec RUNTIME at module scope, deliberately. Half of what
``install_trainer_kernels`` does is ``setdefault`` the production flag set that import-time readers
-- the fla shim, the GDN kernels -- consult, so a launcher module that pulled a runtime in on
import could fix one of those answers before the launcher had applied the env.
"""

from __future__ import annotations

from typing import Any, MutableMapping


#: The SkyRL trainer-config field that used to select the model tier. Read through ``getattr``
#: (:func:`refuse_retired_field`) so this integration works against a SkyRL that has already dropped
#: it, the same way ``config.resolve`` reads ``trainer.rollout_logprob_comparison``.
RETIRED_FIELD = "isoexec_component_model"

#: The field's full path, for a refusal a user has to act on.
RETIRED_PATH = f"trainer.{RETIRED_FIELD}"


def refuse_retired_field(trainer) -> None:
    """Refuse a deployment that still SETS the retired tier field.

    Ignoring it would be the defect the field was created to prevent: an operator who wrote a folder
    name and saw the run start would reasonably believe the run built that folder. It no longer
    selects anything -- not even when it happens to name the folder the checkpoint routes to, since
    agreeing today is not the same as being read.
    """
    held = getattr(trainer, RETIRED_FIELD, None)
    if held is None:
        return
    raise ValueError(
        f"{RETIRED_PATH}={held!r} selects a model tier, and this build has one: the model folder is "
        f"routed from the checkpoint's own architecture (models.component_folder_for), exactly as "
        f"the carrier config already is. Remove the setting; there is nothing for it to select."
    )


def resolve(model_path: str) -> str:
    """The importable model folder this checkpoint's trainer and engine both build from."""
    from isoexec.models import component_folder_for, raw_config_for

    return component_folder_for(raw_config_for(model_path))


def build(model_path: str):
    """The UNPLACED, meta-constructed ``isoexec.nn`` model ``api.build(component_model=)`` takes.

    Built through :func:`isoexec.models.component_model_for` -- the ONE call a host with a checkpoint
    DIRECTORY makes of a model folder -- so a folder that reads a checkpoint field differently from
    the carrier importer reads it the same way on both sides of the run or not at all. What differs
    between the two sides is only where the raw config comes from: vLLM has already read one, and a
    trainer launcher has the directory instead.

    MUST be called after ``install_trainer_kernels``: half of what that install does is set the
    production flag set the fla shim and the GDN kernels read at IMPORT time, and constructing a
    folder's model imports them.
    """
    from isoexec.models import component_model_for

    return component_model_for(model_path)


def attested_ops(placed) -> dict[str, str]:
    """``{op id: impl id}`` this stage bound -- what the worker logs and carries as its attestation.

    Read off the placed TREE through ``checks/execution``'s record adapter, which is the same one
    ``state_for`` folds into ``digests.execution``, so this map and the digest can never describe
    two different compositions.

    It lives here, beside the module that resolved which model to build, rather than in
    ``megatron.py`` beside its one caller: that module imports SkyRL at module scope, and a reader
    the gate cannot import is a guarantee the gate cannot check.
    """
    from isoexec.checks.execution import records_from_tree

    return {record.op: record.impl for record in records_from_tree(placed)}


__all__ = [
    "RETIRED_FIELD",
    "RETIRED_PATH",
    "attested_ops",
    "build",
    "refuse_retired_field",
    "resolve",
]
