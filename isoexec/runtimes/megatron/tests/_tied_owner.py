"""V1 canonical tied-weight owners on native stage graphs for CPU agreement tests.

The V1 host prepares ``ParameterSync.from_owners`` from its embedding/head tie
(``v1_parameter_sync._owners``) and installs it with ``install_parameter_sync``.
These fixtures build the same owners over native PP stage graphs, so the production
canonical synchronization and optimizer transactions run without a Megatron host.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
from torch import nn

from isoexec.compiler.realization.graph import clone_graph_module
from isoexec.compiler.realization.storage import allocate_tensors
from isoexec.compiler.realization.tp import local_spec, shard_parameter_shapes
from isoexec.compiler.capture.capture import capture
from isoexec.sync.ownership import CanonicalTensorOwnership, PlacementEmissionPlan
from isoexec.compiler.partition import define_stage
from isoexec.compiler.tests.test_capture_cpu import Model
from isoexec.compiler.text import text_inputs
from isoexec.runtimes.megatron.native_optimizer import MegatronOptimizerBinding, validation_resources
from isoexec.schema import Placement, ShardError
from isoexec.schema.params import TORCH_DTYPES
from isoexec.sync.parameter_sync import ParameterOwners, ParameterSync


class LegacyOwner(nn.Module):
    """A V1 stage as the optimizer and residency transactions select it."""

    model_api_version = 1

    def __init__(self, stage: nn.Module, placement: Placement, groups: Any) -> None:
        super().__init__()
        self.unified = stage
        object.__setattr__(stage, "placement", placement)
        self.pg_collection = groups
        self.parameter_sync: ParameterSync | None = None
        self._native_storage_authority = None
        self._native_model_resident = self._native_training_resident = True
        self._parked_native_gradients = ()

    @property
    def logical_model(self) -> nn.Module:
        return self.unified


def tied_owner(placement: Placement, groups: Any) -> LegacyOwner:
    """Return this rank's PP2 stage of a tied embedding/head model with V1 canonical sync.

    Every registered tensor is bf16 ones, so tied replicas agree until a test changes them.
    """
    model = Model()
    inputs = text_inputs(model, device="cpu", tokens=4, max_tokens=32, profile="trainer")
    captured = capture(model, inputs.args, inputs.kwargs, dynamic_shapes=inputs.dynamic_shapes)
    halves = [define_stage(captured, ((0, 1), (1, 2)), pp_rank=rank) for rank in range(2)]
    whole = define_stage(captured, ((0, 2),), pp_rank=0).module
    tp, tp_rank = placement.tp.size, placement.tp.rank
    stage = clone_graph_module(halves[placement.pp.rank].module)
    shard_parameter_shapes(stage, tp_size=tp, side="trainer")
    allocate_tensors(stage, device=torch.device("cpu"))
    with torch.no_grad():
        for parameter in stage.parameters():
            parameter.copy_(torch.ones_like(parameter, dtype=torch.bfloat16))
    # The V1 declared tie: the first stage's embedding emits to the last stage's head.
    owner, head = halves[0].pp_shared_parameter, halves[1].pp_shared_parameter
    record = PlacementEmissionPlan(CanonicalTensorOwnership(owner, "parameter", owner, (head,), True),
                                   (0, 1), 0, owner, "declared_tie", ((0, (owner,)), (1, (head,))))
    # Like V1 shard_plan, every logical tensor has a spec on every stage, with V1 dtype names.
    names = {getattr(torch, value): key for key, value in TORCH_DTYPES.items()}
    specs = {name: replace(local_spec(whole, name, tuple(parameter.shape), tp_size=tp, tp_rank=tp_rank,
                                      side="trainer"), dtype=names[parameter.dtype])
             for name, parameter in whole.named_parameters()}
    host = LegacyOwner(stage, placement, groups)

    def validate_authority(authority: Any) -> None:
        if authority is None or authority is not host._native_storage_authority:
            raise ShardError("Legacy storage refresh requires its active native authority")

    owners = ParameterOwners(stage, placement, placement.pp.rank, (record,), specs, validate_authority)
    validation, queries = validation_resources(placement, groups)
    host.parameter_sync = ParameterSync.from_owners(owners, MegatronOptimizerBinding(
        placement.pp.group, validation_groups=validation, query_groups=queries))
    host.parameter_sync.mark_optimizer_replicas()
    return host
