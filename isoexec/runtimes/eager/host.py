"""Single-process trainer using component bindings and the trivial placement.

Process-wide kernel installation lives in ``runtimes/trainer_installs.py``.
This host places, loads and executes the supplied canonical model.
"""

from __future__ import annotations

from typing import Mapping

import torch
from torch import nn

from isoexec.schema import ModelConfig
from isoexec.runtimes.trainer_installs import _INSTALLED, pik_leaves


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
    """Place and load an unplaced meta component model at the trivial placement. ``cfg`` supplies
    schema metadata for published precision; process-wide kernels must already be installed, or
    the caller must supply an explicit reference table.
    """
    if not _INSTALLED:
        raise RuntimeError("call install_trainer_kernels(model_path) before _build_eager_model")
    from isoexec.checks.config import config_snapshot as _snapshot
    from isoexec.runtimes.parallel import shard_component, trivial_placement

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
    from isoexec.checks.handshake import attach, state_for
    from isoexec.models.v1.registry import precision_for
    from isoexec.models.precision import DEFAULT_VARIANT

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
