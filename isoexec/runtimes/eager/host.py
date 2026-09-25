"""The eager host: one process, the trivial placement, the production trainer's kernels.

One function, and the rest of what stood here went to the two places it belonged. The process-wide
installs are ``runtimes/trainer_installs.py`` -- both engine wrappers and three launchers reach for
them, and none of them wanted an eager host. The trainer ``OpTable`` is
``tests/incumbent/trainer_table.py`` -- no host assembles a table any more, and what that table is
still for is stating, independently, what the incumbent bound for a config so the component tier's
own resolution can be compared against it.

What is left is the host itself: the smallest trainer this build ships, the one ``api.build`` uses
for a single-process oracle run, and the reason it exists is that TP=1 with no capture and no state
pools is the arm every bitwise comparison starts from.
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
) -> nn.Module:
    """Place and load the model at the trivial placement, against the installed trainer kernels.

    ``component_model`` is the model: an UNPLACED, meta-constructed ``isoexec.nn`` tree a model
    folder ships. ``cfg`` beside it is the CARRIER ``ModelConfig``, which is what the published
    precision variant resolves against.

    There is no ``table=`` argument any more, and no table. WHICH KERNELS the production trainer
    runs is still this path's subject, and it is still decided here -- ``install_trainer_kernels``
    performs the process-wide installs (the aten overrides, the pik plan, the arch selection) and
    the components resolve against exactly those. What a caller can no longer do is substitute one
    op of a composition for another with nothing anywhere recording that it happened, which is what
    the argument allowed and what every other host on this tier already refuses.

    The ``_INSTALLED`` guard is first because every refusal below it would otherwise be a worse
    error later: a component resolving on an arch whose kernels were never installed selects the
    plain-torch reference and runs, which is a silent arithmetic substitution rather than a crash.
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
