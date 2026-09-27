"""Single-process trainer using component bindings and the trivial placement.

Process-wide kernel installation lives in ``runtimes/trainer_installs.py``.
This host places, loads and executes the supplied canonical model.
"""

from __future__ import annotations

from typing import Mapping

import torch
from torch import nn

from ...schema import ModelConfig
from ..trainer_installs import _INSTALLED, pik_leaves


def _build_eager_model(
    cfg: ModelConfig,
    weights: str | Mapping[str, torch.Tensor],
    device,
    *,
    placement=None,
    precision_variant: str = "",
    scoring: str = "contracted",
    checks: bool = True,
    component_model: nn.Module,
    op_table=None,
) -> nn.Module:
    """Place and load the model at the trivial placement, against the installed trainer kernels.

    ``component_model`` is the model: an UNPLACED, meta-constructed ``isoexec.nn`` tree a model
    folder ships. ``cfg`` beside it is the CARRIER ``ModelConfig``, which is what the published
    precision variant resolves against.

    Process-wide kernels must already be installed. The build's OpTable selects
    bindings for each component, which retains the callable and its identity.
    Reference arithmetic requires an explicitly supplied reference table.
    """
    if not _INSTALLED:
        raise RuntimeError("call install_trainer_kernels(model_path) before _build_eager_model")
    from ...checks.config import config_snapshot as _snapshot
    from ..parallel import shard_component, trivial_placement

    # Before `shard_component` places the tree: placement prunes what other EP ranks own.
    config_snapshot = _snapshot(component_model)
    model = shard_component(
        component_model,
        # The default placement follows the live plan for the same reason the pins do: a trivial
        # placement carrying 8 against an install pinning 16 is a refusal about nothing.
        placement if placement is not None else trivial_placement(side="trainer", leaves=pik_leaves()),
        device=device,
        weights=weights,
        op_table=op_table,
    )
    model.load_report = model.shard_report
    # Attach checks after placement: `nn.place` has resolved every slot on the tree by now.
    from ...checks.handshake import attach, state_for
    from ...models import precision_for
    from ...models.precision import DEFAULT_VARIANT

    variant = precision_variant or DEFAULT_VARIANT
    if checks:
        attach(
            model,
            state_for(
                host="eager",
                model=model,
                config=config_snapshot,
                precision=precision_for(cfg, variant),
                scoring=scoring,
                placement=model.placement if getattr(model, "placement", None) is not None else placement,
                precision_variant=variant,
            ),
        )
    return model


__all__ = ["_build_eager_model"]
