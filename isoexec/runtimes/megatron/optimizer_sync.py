"""Finish pinned optimizer copies before serving or offloading a new policy."""
from __future__ import annotations

from collections.abc import Sequence
import importlib
from typing import Any

import torch

from isoexec.schema import ShardError
from .optimizer_copy import copyback_errors, native_execution_groups, require_copy_agreement


def _require_stage_agreement(errors: list[str], stages: Sequence[Any], *, owner_groups: Sequence[Any] | None = None) -> None:
    """Exchange recoverable local validation results through actual execution groups."""
    failures = sorted(set(errors))
    if torch.distributed.is_initialized():
        groups = list(owner_groups) if owner_groups is not None else []
        for stage in (() if owner_groups is not None else stages):
            placement = stage.unified.placement
            native = getattr(stage, "pg_collection", None)
            for field, axis in (("tp", placement.tp), ("pp", placement.pp), ("dp_cp", placement.dp)):
                group = getattr(native, field, None) if native is not None else None
                group = axis.group if group is None else group
                if group is None:
                    if axis.size > 1:
                        raise ShardError(f"Native validation agreement requires its actual {field} owner group")
                    continue
                if all(group is not existing for existing in groups):
                    groups.append(group)
            if native is None and placement.cp.group is not None and all(
                    placement.cp.group is not existing for existing in groups):
                groups.append(placement.cp.group)
        for group in groups:
            reports: list[Any] = [None] * torch.distributed.get_world_size(group)
            torch.distributed.all_gather_object(reports, failures, group=group)
            failures = sorted(set(error for report in reports for error in report))
    if failures:
        for stage in stages:
            if stage.parameter_sync is not None:
                stage.parameter_sync.binding.invalidate()
        raise ShardError("Native execution-owner validation failed: " + "; ".join(failures))


def _v1_tied_stages(modules: Sequence[Any]) -> tuple[Any, ...]:
    stages = []
    for module in modules:
        seen = set()
        while module is not None and id(module) not in seen:
            seen.add(id(module))
            if getattr(module, "model_api_version", None) == 1:
                if getattr(module, "parameter_sync", None) is not None:
                    stages.append(module)
                break
            module = getattr(module, "module", None)
    return tuple(stages)


def finish_native_optimizer_step(modules: Sequence[Any]) -> None:
    """Complete native writes and parameter gathers before the next model consumer."""
    for module in modules:
        for bucket in (*module.bucket_groups, *module.expert_parallel_bucket_groups):
            if bucket.ddp_config.overlap_param_gather:
                bucket.finish_param_sync(skip_next_bucket_dispatch=True)
    torch.cuda.synchronize()


def finish_optimizer_step(optimizer: Any, modules: Sequence[Any]) -> None:
    """Complete pinned optimizer copies and V1 replica checks after the step."""
    chained = getattr(importlib.import_module("megatron.core.optimizer"), "ChainedOptimizer")
    legacy = _v1_tied_stages(modules)
    try:
        _finish_copies(optimizer, modules, chained)
        if legacy:
            for module in modules:
                for bucket in (*getattr(module, "bucket_groups", ()), *getattr(module, "expert_parallel_bucket_groups", ())):
                    if bucket.ddp_config.overlap_param_gather:
                        bucket.finish_param_sync(skip_next_bucket_dispatch=True)
            require_copy_agreement([error for stage in legacy for error in copyback_errors(
                optimizer, stage.named_parameters())], owner_groups=native_execution_groups(modules))
            replica_errors = []
            for stage in legacy:
                try:
                    stage.parameter_sync.after_step()
                except Exception as exc:
                    replica_errors.append(f"Canonical optimizer post-step validation: {type(exc).__name__}: {exc}")
            _require_stage_agreement(replica_errors, legacy, owner_groups=native_execution_groups(modules))
        getattr(importlib.import_module("isoexec.ops.moe"), "bump_sync_epoch")()
    except BaseException:
        for stage in legacy:
            stage.parameter_sync.binding.invalidate()
        raise


def _finish_copies(optimizer: Any, modules: Sequence[Any], chained: type[Any]) -> None:

    # Only the pinned CPU-offload optimizer needs the copy-back repair. Native
    # GPU optimizers already copy masters and dispatch their parameter gather.
    optimizers = (
        optimizer.chained_optimizers if isinstance(optimizer, chained) else [optimizer]
    )
    foreach_copy = getattr(torch, "_foreach_copy_")
    repaired = False
    for opt in optimizers:
        inner = opt.optimizer
        if not hasattr(inner, "cpu_copys_map_gpu_param") or not inner.cpu_copys_map_gpu_param:
            continue
        torch.cuda.synchronize()
        copies = inner.cpu_copys_map_gpu_param
        foreach_copy([p.data for p in copies.values()], [p.data for p in copies])
        pairs = [(p, fp32) for p, fp32 in inner.param_to_fp32_param.items() if p not in inner.gpu_params_map_cpu_copy]
        if pairs:
            foreach_copy([p.data for p, _ in pairs], [p.data for _, p in pairs])
        torch.cuda.synchronize()
        opt._copy_main_params_to_model_params()
        repaired = True
    if repaired:
        for chunk in modules:
            chunk.start_param_sync(force_sync=True)
        torch.cuda.synchronize()
