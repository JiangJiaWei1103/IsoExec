"""Canonical tied parameters on the original EngineSurface/MCore path."""

from typing import Any
import torch

from isoexec.model.v2.ownership import CanonicalTensorOwnership, PlacementEmissionPlan
from isoexec.runtimes.parallel import shard_plan
from isoexec.schema import ShardError
from isoexec.sync.parameter_sync import ParameterOwners, ParameterSync, _gather
from .native_optimizer import MegatronOptimizerBinding, validation_resources
from .optimizer_copy import require_copy_agreement


def _owners(model: Any) -> ParameterOwners:
    """Collect PP-only declarations before any native optimizer DP query."""
    placement = model.unified.placement
    if (placement.pp.group is None or not torch.distributed.is_initialized()
            or torch.distributed.get_world_size(placement.pp.group) != placement.pp.size
            or torch.distributed.get_rank(placement.pp.group) != placement.pp.rank):
        raise ShardError("Native tied PP role discovery requires the actual pipeline group")
    final = placement.pp.size - 1
    role, errors = None, []
    try:
        if model.pre_process or model.post_process:
            parameter = model.shared_embedding_or_output_weight()
            paths = [name for name, value in model.unified.named_parameters(remove_duplicate=False) if value is parameter]
            if len(paths) != 1:
                errors.append("Native embedding/head slot must own one actual local parameter path")
            else:
                role = ("embedding" if model.pre_process else "head", paths[0])
    except Exception as error:
        errors.append(f"Native tied PP role discovery: {type(error).__name__}: {error}")
    reports = _gather((role, errors), placement.pp.group)
    if any(problems for _, problems in reports):
        raise ShardError(f"Native tied PP role ownership is ambiguous: {reports}")
    if reports[0][0] is None or reports[0][0][0] != "embedding" or reports[final][0] is None or reports[final][0][0] != "head":
        raise ShardError("Native tied PP requires actual embedding/head slots on the first/last stages")
    embedding, head = reports[0][0][1], reports[final][0][1]
    ties = [tie for tie in model.surface.ties if set((tie.logical, *tie.aliases)) == {embedding, head}]
    if len(ties) != 1 or len(model.surface.ties) != 1 or placement.pp.size <= 1:
        raise ShardError("Native V1 PP synchronization supports exactly its declared embedding/head tie; "
                         "other canonical sharing requires an explicit ownership adapter")
    tie = ties[0]
    owner = tie.logical if tie.owner == "first" else tie.owner
    if owner != embedding:
        raise ShardError("Native embedding/head PP ownership must emit from the first stage embedding")
    record = PlacementEmissionPlan(CanonicalTensorOwnership(owner, "parameter", owner, (head,), True),
                                  (0, final), 0, owner, "declared_tie",
                                  ((0, (owner,)), (final, (head,))))
    specs = shard_plan(model.model_cfg, placement, table=model.table)

    def validate_authority(authority: Any) -> None:
        if authority is None or authority is not model._native_storage_authority:
            raise ShardError("V1 parameter storage refresh requires the active native residency transfer")

    return ParameterOwners(model.unified, placement, placement.pp.rank, (record,), specs, validate_authority)


def prepare(model: Any) -> ParameterSync:
    """Agree V1 declaration errors across execution owners before DDP setup."""
    placement = model.unified.placement
    validation, queries = validation_resources(placement, model.pg_collection)
    group_errors = []
    if (placement.pp.group is None or not torch.distributed.is_initialized()
            or torch.distributed.get_world_size(placement.pp.group) != placement.pp.size
            or torch.distributed.get_rank(placement.pp.group) != placement.pp.rank):
        group_errors.append("Native tied PP role discovery requires its actual pipeline group")
    require_copy_agreement(group_errors, owner_groups=validation)
    errors, context = [], None
    try:
        context = _owners(model)
    except Exception as error:
        errors.append(f"Native tied PP preparation: {type(error).__name__}: {error}")
    require_copy_agreement(errors, owner_groups=validation)
    assert context is not None
    result = ParameterSync.from_owners(context, MegatronOptimizerBinding(
        placement.pp.group, validation_groups=validation, query_groups=queries))
    result.mark_optimizer_replicas()
    return result


def install(model: Any, ddp: Any, optimizer: Any) -> None:
    from .shared_parameter_sync import install_parameter_sync

    sync = model.parameter_sync
    if sync is None or not isinstance(sync.binding, MegatronOptimizerBinding):
        raise ShardError("V1 tied synchronization needs its actual native optimizer binding")
    install_parameter_sync(sync, model, ddp, optimizer)


__all__ = ["prepare", "install"]
