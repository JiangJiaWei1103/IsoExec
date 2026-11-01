"""Finish pinned optimizer copies before serving or offloading a new policy."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
import importlib
from typing import Any

import torch

from isoexec.runtimes.megatron.v2 import V2MegatronModel
from isoexec.checks.weights import tensor_digest
from isoexec.model.v2.sync_state import SyncPhase
from isoexec.schema import ShardError
from .optimizer_copy import copy_policy_errors, copyback_errors, native_execution_groups, require_copy_agreement


def _require_stage_agreement(errors: list[str], stages: Sequence[Any], *, owner_groups: Sequence[Any] | None = None) -> None:
    """Exchange recoverable local validation results through actual execution groups."""
    failures = sorted(set(errors))
    if torch.distributed.is_initialized():
        groups = list(owner_groups) if owner_groups is not None else []
        for stage in (() if owner_groups is not None else stages):
            placement = (stage.runtime.prepared.placement if isinstance(stage, V2MegatronModel)
                         else stage.unified.placement)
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
            if isinstance(stage, V2MegatronModel) and stage.runtime.prepared.synchronization is not None:
                stage.runtime.prepared.synchronization.fail("native execution-owner validation failed")
            if stage.parameter_sync is not None:
                stage.parameter_sync.binding.invalidate()
        raise ShardError("Native execution-owner validation failed: " + "; ".join(failures))


def _prepare_commits(preparations: Sequence[Callable[[], None]], stages: Sequence[Any],
                     owner_groups: Sequence[Any]) -> None:
    """Keep every owner blocked until all local rejection points have agreed."""
    errors = []
    for prepare in preparations:
        try:
            prepare()
        except Exception as error:
            errors.append(f"Native local commit preparation: {type(error).__name__}: {error}")
    _require_stage_agreement(errors, stages, owner_groups=owner_groups)


def _v2_stage(module: Any) -> V2MegatronModel | None:
    seen: set[int] = set()
    while id(module) not in seen:
        seen.add(id(module))
        if isinstance(module, V2MegatronModel):
            return module
        module = getattr(module, "module", None)
        if module is None:
            break
    return None


def _stages(modules: Sequence[Any]) -> tuple[V2MegatronModel, ...]:
    resolved = tuple(_v2_stage(module) for module in modules)
    if any(stage is not None for stage in resolved) and any(stage is None for stage in resolved):
        raise RuntimeError("Optimizer completion cannot mix V1 and V2 model owners; finish each owner's update separately")
    return tuple(dict.fromkeys(stage for stage in resolved if stage is not None))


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
def optimizer_update(optimizer: Any, modules: Sequence[Any]) -> Iterator[bool]:
    """Fence the actual native step through copies, gathers and replica checks.

    The caller quiesces execution before entering. True means V2 owns completion;
    False preserves the legacy caller's existing post-step completion callback.
    """
    stages = _stages(modules)
    if not stages:
        legacy = _v1_tied_stages(modules)
        if not legacy:
            yield False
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
                yield False
            except Exception as exc:
                step_errors.append(f"Native optimizer step: {type(exc).__name__}: {exc}")
            _require_stage_agreement(step_errors, legacy, owner_groups=owner_groups)
        except BaseException:
            for stage in legacy:
                stage.parameter_sync.binding.invalidate()
            raise
        return
    policy_errors = []
    for module in modules:
        stage = _v2_stage(module)
        assert stage is not None
        policy_errors.extend(copy_policy_errors(optimizer, stage.parameters(),
                                              ddp_config=getattr(module, "ddp_config", None)))
    owner_groups = native_execution_groups(modules)
    require_copy_agreement(policy_errors, owner_groups=owner_groups)
    readiness_errors = []
    for stage in stages:
        try:
            stage.require_execution_ready()
        except Exception as exc:
            readiness_errors.append(f"Optimizer pre-step readiness: {type(exc).__name__}: {exc}")
    _require_stage_agreement(readiness_errors, stages, owner_groups=owner_groups)
    validation_errors = []
    for stage in stages:
        if stage.parameter_sync is not None:
            try:
                stage.parameter_sync.before_step()
            except Exception as exc:
                validation_errors.append(f"Canonical optimizer pre-step validation: {type(exc).__name__}: {exc}")
    _require_stage_agreement(validation_errors, stages, owner_groups=owner_groups)
    with ExitStack() as updates:
        preparations = []
        for stage in stages:
            sync = stage.runtime.prepared.synchronization
            if sync is None:
                preparation = updates.enter_context(stage.runtime.storage_update())
                preparations.append(preparation.prepare)
            else:
                authority = updates.enter_context(sync.local_update())
                preparations.append(lambda sync=sync, authority=authority: sync.prepare_local_commit(authority))
        step_errors = []
        try:
            yield True
        except Exception as exc:
            step_errors.append(f"Native optimizer step: {type(exc).__name__}: {exc}")
        _require_stage_agreement(step_errors, stages)
        chained = getattr(importlib.import_module("megatron.core.optimizer"), "ChainedOptimizer")
        copy_errors = []
        try:
            _finish_copies(optimizer, modules, chained)
            for module in modules:
                # Native overlapping gather may wait for its first forward hook.
                # Drain each native bucket without dispatching a successor twice.
                for bucket in (*getattr(module, "bucket_groups", ()),
                               *getattr(module, "expert_parallel_bucket_groups", ())):
                    if bucket.ddp_config.overlap_param_gather:
                        bucket.finish_param_sync(skip_next_bucket_dispatch=True)
        except Exception as exc:
            copy_errors.append(f"Native optimizer copy completion: {type(exc).__name__}: {exc}")
        _require_stage_agreement(copy_errors, stages)
        replica_errors = []
        for stage in stages:
            if stage.parameter_sync is not None:
                try:
                    stage.parameter_sync.after_step()
                except Exception as exc:
                    replica_errors.append(f"Canonical optimizer post-step validation: {type(exc).__name__}: {exc}")
        _require_stage_agreement(replica_errors, stages, owner_groups=owner_groups)
        _prepare_commits(preparations, stages, owner_groups)


def finish_native_optimizer_step(modules: Sequence[Any]) -> None:
    """Complete native writes and parameter gathers before the next model consumer."""
    for module in modules:
        for bucket in (*module.bucket_groups, *module.expert_parallel_bucket_groups):
            if bucket.ddp_config.overlap_param_gather:
                bucket.finish_param_sync(skip_next_bucket_dispatch=True)
    torch.cuda.synchronize()


def finish_optimizer_step(optimizer: Any, modules: Sequence[Any]) -> None:
    """Preserve V1 completion; V2 must fence writes with optimizer_update()."""
    if _stages(modules):
        raise RuntimeError("V2 optimizer writes require optimizer_update() around the actual native step")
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
        stage = _v2_stage(module)
        if stage is None:
            candidates = _v1_tied_stages((module,))
            if not candidates:
                raise ShardError("Native residency requires its actual canonical model owner")
            for name, tensor in candidates[0].logical_model.named_parameters():
                image = _parameter_image(tensor, module)
                identity = f"model/{index}/{name}"
                values[identity] = tensor_digest(image, identity)
            continue
        held: set[str] = set()
        for binding in stage.runtime.prepared.bindings:
            if binding.canonical_name in held or (binding.kind != "parameter" and not binding.synced):
                continue
            held.add(binding.canonical_name)
            tensor = (stage.stage.get_parameter(binding.local_name) if binding.kind == "parameter"
                      else stage.stage.get_buffer(binding.local_name))
            image = _parameter_image(tensor, module)
            name = f"model/{index}/{binding.canonical_name}"
            values[name] = tensor_digest(image, name)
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
    """Fence a trusted native transfer and preserve pending gradients.

    V2 relies on the native owner to preserve model and optimizer values;
    residency does not audit their contents before and after each transfer.
    """
    stages = _stages(modules)
    if not stages:
        with _v1_native_residency(modules, optimizer, loading=loading, move_model=move_model,
                                 move_optimizer=move_optimizer):
            yield
        return
    owner_groups = native_execution_groups(modules, allow_bare_hosts=True)
    readiness = []
    for stage in stages:
        try:
            sync = stage.runtime.prepared.synchronization
            if sync is None:
                raise ShardError("V2 native residency requires installed owner synchronization")
            if sync.phase is not SyncPhase.READY or sync.prepared.generation != sync.generation:
                raise ShardError("V2 residency transfer requires a committed native storage generation")
            if stage.parameter_sync is not None:
                stage.parameter_sync.require_installed()
        except Exception as exc:
            readiness.append(f"Native residency readiness: {type(exc).__name__}: {exc}")
    _require_stage_agreement(readiness, stages, owner_groups=owner_groups)
    with ExitStack() as transfers:
        authorities = []
        preparations = []
        for stage in stages:
            sync = stage.runtime.prepared.synchronization
            if sync is None:
                raise ShardError("V2 native residency requires installed owner synchronization")
            target = loading if move_model else sync.resident
            authority = transfers.enter_context(sync.native_residency(resident=target))
            authorities.append(authority)
            preparations.append(lambda sync=sync, authority=authority: sync.prepare_local_commit(authority))
        preparation_errors = []
        try:
            if not loading and move_optimizer:
                for module in modules:
                    stage = _v2_stage(module)
                    assert stage is not None
                    if stage._native_training_resident:
                        stage._parked_native_gradients = tuple(
                            (buffer.grad_data, buffer.grad_data.detach().to("cpu", copy=True))
                            for buffer in _native_buffers(module) if buffer.grad_data.untyped_storage().nbytes())
        except Exception as exc:
            preparation_errors.append(f"Native gradient preparation: {type(exc).__name__}: {exc}")
        _require_stage_agreement(preparation_errors, stages, owner_groups=owner_groups)
        transfer_errors = []
        try:
            yield
        except Exception as exc:
            transfer_errors.append(f"Native residency transfer: {type(exc).__name__}: {exc}")
        _require_stage_agreement(transfer_errors, stages, owner_groups=owner_groups)
        errors = []
        for stage in stages:
            try:
                if stage.parameter_sync is not None:
                    stage.parameter_sync.require_installed()
            except Exception as exc:
                errors.append(f"Native residency binding: {type(exc).__name__}: {exc}")
        if loading and move_optimizer:
            try:
                for stage in stages:
                    for gradient, saved in getattr(stage, "_parked_native_gradients", ()):
                        if (not gradient.untyped_storage().nbytes() or gradient.shape != saved.shape
                                or gradient.dtype != saved.dtype):
                            errors.append("Native onload did not restore the parked gradient buffer")
            except Exception as exc:
                errors.append(f"Native parked gradient metadata: {type(exc).__name__}: {exc}")
        _require_stage_agreement(errors, stages, owner_groups=owner_groups)
        restore_errors = []
        if loading and move_optimizer:
            try:
                for stage in stages:
                    for gradient, saved in getattr(stage, "_parked_native_gradients", ()):
                        # Native onload already allocated this same-dtype buffer.
                        # Copy directly from CPU; staging a second complete GPU
                        # gradient buffer can exceed memory before backward.
                        gradient.copy_(saved)
            except Exception as exc:
                restore_errors.append(f"Native gradient restore: {type(exc).__name__}: {exc}")
        _require_stage_agreement(restore_errors, stages, owner_groups=owner_groups)
        if move_optimizer:
            for stage in stages:
                stage._native_training_resident = loading
                if loading:
                    stage._parked_native_gradients = ()
        refresh_errors = []
        for stage, authority in zip(stages, authorities, strict=True):
            sync = stage.runtime.prepared.synchronization
            assert sync is not None
            target = loading if move_model else sync.resident
            if target and stage._native_training_resident and stage.parameter_sync is not None:
                try:
                    stage.parameter_sync.refresh_storage(authority)
                except Exception as exc:
                    refresh_errors.append(f"Canonical residency refresh validation: {type(exc).__name__}: {exc}")
        _require_stage_agreement(refresh_errors, stages, owner_groups=owner_groups)
        _prepare_commits(preparations, stages, owner_groups)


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
