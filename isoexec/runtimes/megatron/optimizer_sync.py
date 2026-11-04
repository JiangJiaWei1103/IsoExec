"""Finish pinned optimizer copies before serving or offloading a new policy."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import importlib
from typing import Any

import torch

from isoexec.checks.weights import tensor_digest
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


@contextmanager
def optimizer_update(optimizer: Any, modules: Sequence[Any]) -> Iterator[None]:
    """Fence the actual native step through readiness and replica checks.

    The caller quiesces execution before entering and runs
    ``finish_optimizer_step`` after the step.
    """
    legacy = _v1_tied_stages(modules)
    if not legacy:
        yield
        return
    owner_groups = native_execution_groups(modules)
    try:
        errors = []
        for stage in legacy:
            try:
                stage.parameter_sync.require_ready()
            except Exception as exc:
                errors.append(f"Optimizer pre-step readiness: {type(exc).__name__}: {exc}")
        _require_stage_agreement(errors, legacy, owner_groups=owner_groups)
        validation_errors = []
        for stage in legacy:
            try:
                stage.parameter_sync.before_step()
            except Exception as exc:
                validation_errors.append(f"Canonical optimizer pre-step validation: {type(exc).__name__}: {exc}")
        _require_stage_agreement(validation_errors, legacy, owner_groups=owner_groups)
        step_errors = []
        try:
            yield
        except Exception as exc:
            step_errors.append(f"Native optimizer step: {type(exc).__name__}: {exc}")
        _require_stage_agreement(step_errors, legacy, owner_groups=owner_groups)
    except BaseException:
        for stage in legacy:
            stage.parameter_sync.binding.invalidate()
        raise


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


def _native_buffers(module: Any) -> tuple[Any, ...]:
    return tuple(buffer for name in ("buffers", "expert_parallel_buffers")
                 if isinstance(values := getattr(module, name, None), (list, tuple)) for buffer in values)


def _parameter_image(parameter: torch.Tensor, module: Any) -> torch.Tensor:
    """Read live storage or the native owner's CPU image, never a freed view."""
    if parameter.untyped_storage().nbytes():
        return parameter
    for buffer in _native_buffers(module):
        indices = getattr(buffer, "param_index_map", {})
        if parameter in indices and buffer.param_data_cpu is not None:
            start, stop, _bucket = indices[parameter]
            return buffer.param_data_cpu[start:stop].reshape(parameter.shape)
    frozen = getattr(parameter, "_offload_cpu_data", None)
    if isinstance(frozen, torch.Tensor):
        return frozen
    raise ShardError("Native residency owner provides no CPU image for freed parameter storage")


def _residency_digest(modules: Sequence[Any], optimizer: Any) -> dict[str, bytes]:
    values: dict[str, bytes] = {}
    for index, module in enumerate(modules):
        candidates = _v1_tied_stages((module,))
        if not candidates:
            raise ShardError("Native residency requires its actual canonical model owner")
        for name, tensor in candidates[0].logical_model.named_parameters():
            image = _parameter_image(tensor, module)
            identity = f"model/{index}/{name}"
            values[identity] = tensor_digest(image, identity)
    natives = getattr(optimizer, "chained_optimizers", (optimizer,)) if optimizer is not None else ()
    for index, native in enumerate(natives):
        inner = native.optimizer
        if inner is None:
            continue
        for group_index, group in enumerate(inner.param_groups):
            for offset, parameter in enumerate(group["params"]):
                name = f"optimizer/{index}/{group_index}/{offset}"
                values[name] = tensor_digest(parameter, name)
                for key, value in sorted(inner.state.get(parameter, {}).items()):
                    if isinstance(value, torch.Tensor):
                        state_name = f"{name}/{key}"
                        values[state_name] = tensor_digest(value, state_name)
    return values


@contextmanager
def native_residency(modules: Sequence[Any], optimizer: Any, *, loading: bool,
                     move_model: bool, move_optimizer: bool) -> Iterator[None]:
    """Fence a native transfer and preserve pending gradients."""
    with _v1_native_residency(modules, optimizer, loading=loading, move_model=move_model,
                              move_optimizer=move_optimizer):
        yield


@contextmanager
def _v1_native_residency(modules: Sequence[Any], optimizer: Any, *, loading: bool,
                         move_model: bool, move_optimizer: bool) -> Iterator[None]:
    """Authorize a real legacy native transfer only after byte/storage checks."""
    owner_groups = native_execution_groups(modules, allow_bare_hosts=True)
    stages = _v1_tied_stages(modules)
    if not stages:
        yield
        return
    preparation_errors = []
    before = None
    try:
        before = _residency_digest(modules, optimizer)
    except Exception as exc:
        preparation_errors.append(f"Native V1 residency image: {type(exc).__name__}: {exc}")
    for stage in stages:
        try:
            stage.parameter_sync.require_installed()
            if stage._native_storage_authority is not None:
                raise ShardError("V1 native residency transfer is already active")
        except Exception as exc:
            preparation_errors.append(f"Native V1 residency readiness: {type(exc).__name__}: {exc}")
    _require_stage_agreement(preparation_errors, stages, owner_groups=owner_groups)
    if not loading and move_optimizer:
        try:
            for module in modules:
                for stage in _v1_tied_stages((module,)):
                    if stage._native_training_resident:
                        stage._parked_native_gradients = tuple(
                            (buffer.grad_data, buffer.grad_data.detach().to("cpu", copy=True))
                            for buffer in _native_buffers(module) if buffer.grad_data.untyped_storage().nbytes())
        except Exception as exc:
            preparation_errors.append(f"Native V1 gradient preparation: {type(exc).__name__}: {exc}")
    _require_stage_agreement(preparation_errors, stages, owner_groups=owner_groups)
    authorities = []
    try:
        for stage in stages:
            authority = object()
            stage._native_storage_authority = authority
            authorities.append(authority)
        transfer_errors = []
        try:
            yield
        except Exception as exc:
            transfer_errors.append(f"Native V1 residency transfer: {type(exc).__name__}: {exc}")
        _require_stage_agreement(transfer_errors, stages, owner_groups=owner_groups)
        errors = []
        try:
            if _residency_digest(modules, optimizer) != before:
                errors.append("Native V1 residency changed model/optimizer bytes")
        except Exception as exc:
            errors.append(f"Native V1 residency image: {type(exc).__name__}: {exc}")
        for stage in stages:
            try:
                stage.parameter_sync.require_installed()
            except Exception as exc:
                errors.append(f"Native V1 residency binding: {type(exc).__name__}: {exc}")
        if loading and move_optimizer:
            try:
                for stage in stages:
                    for gradient, saved in stage._parked_native_gradients:
                        if (not gradient.untyped_storage().nbytes() or gradient.shape != saved.shape
                                or gradient.dtype != saved.dtype):
                            errors.append("Native V1 onload did not restore the actual gradient buffer")
            except Exception as exc:
                errors.append(f"Native V1 gradient metadata: {type(exc).__name__}: {exc}")
        _require_stage_agreement(errors, stages, owner_groups=owner_groups)
        restore_errors = []
        if loading and move_optimizer:
            try:
                for stage in stages:
                    for gradient, saved in stage._parked_native_gradients:
                        gradient.copy_(saved.to(gradient.device))
            except Exception as exc:
                restore_errors.append(f"Native V1 gradient restore: {type(exc).__name__}: {exc}")
        _require_stage_agreement(restore_errors, stages, owner_groups=owner_groups)
        for stage in stages:
            if move_model:
                stage._native_model_resident = loading
            if move_optimizer:
                stage._native_training_resident = loading
        if loading and move_optimizer:
            for stage in stages:
                stage._parked_native_gradients = ()
        refresh_errors = []
        for stage, authority in zip(stages, authorities, strict=True):
            if stage._native_model_resident:
                try:
                    if stage._native_training_resident:
                        stage.parameter_sync.refresh_storage(authority)
                    else:
                        stage.parameter_sync.refresh_values(authority)
                except Exception as exc:
                    refresh_errors.append(f"Canonical residency refresh validation: {type(exc).__name__}: {exc}")
        _require_stage_agreement(refresh_errors, stages, owner_groups=owner_groups)
    except BaseException:
        for stage in stages:
            stage.parameter_sync.binding.invalidate()
        raise
    finally:
        for stage in stages:
            stage._native_storage_authority = None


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
