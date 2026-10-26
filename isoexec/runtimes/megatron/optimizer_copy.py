"""Attest the pinned native optimizer's deterministic model-copy contract."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch
from torch import nn

from isoexec.schema import ShardError
from isoexec.storage.parameter import supports_inplace_parameter_copy
from isoexec.sync.optimizer_binding import same_model_image


def native_optimizers(optimizer: Any) -> tuple[Any, ...]:
    children = getattr(optimizer, "chained_optimizers", None)
    return tuple(children) if children is not None else (optimizer,)


def _hybrid_precision_copy(native: Any) -> bool:
    """Native CPU FP32 masters publish through ordinary deterministic copy_."""
    inner = getattr(native, "optimizer", None)
    if (not getattr(getattr(native, "config", None), "optimizer_cpu_offload", False)
            or not getattr(inner, "param_update_in_fp32", False)):
        return False
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer

    if not isinstance(inner, HybridDeviceOptimizer):
        return False
    try:
        return all(_executing_master(native, public).device.type == "cpu"
                   for group in inner.param_groups for public in group["params"])
    except ShardError:
        return False


def copy_policy_errors(optimizer: Any, parameters: Iterable[nn.Parameter], *, ddp_config: Any = None) -> list[str]:
    """Only ordinary BF16/FP16/FP32 copy_ has an attested cast policy here.

    Native HybridDeviceOptimizer CPU FP32 masters use this same copy contract,
    including its precision-aware mode. Other precision-aware/quantized paths
    and stochastic rounding require a separate conversion contract.
    """
    errors: list[str] = []
    unsupported = ("use_precision_aware_optimizer", "use_precision_aware_optimizer_no_fp8_or_ds_fp8",
                   "fp8_param_gather", "fp4_param_gather", "reuse_grad_buf_for_mxfp8_param_ag",
                   "stochastic_rounding", "use_stochastic_rounding", "stochastic_rounding_mode")
    for native in native_optimizers(optimizer):
        inner = getattr(native, "optimizer", None)
        hybrid_precision_copy = _hybrid_precision_copy(native)
        contexts = (getattr(native, "config", None), getattr(native, "ddp_config", None), ddp_config,
                    inner, getattr(inner, "defaults", None), *getattr(inner, "param_groups", ()))
        for context in contexts:
            if context is None:
                continue
            for field in unsupported:
                value = context.get(field, False) if isinstance(context, dict) else getattr(context, field, False)
                if value and not (field in ("use_precision_aware_optimizer",
                                             "use_precision_aware_optimizer_no_fp8_or_ds_fp8")
                                  and hybrid_precision_copy):
                    errors.append(f"native optimizer {field} has no qualified deterministic model-copy policy")
            rounding = (context.get("rounding_mode") if isinstance(context, dict)
                        else getattr(context, "rounding_mode", None))
            if rounding is not None:
                errors.append("native optimizer rounding_mode requires an explicit model-copy contract")
    for parameter in parameters:
        if not supports_inplace_parameter_copy(parameter) or parameter.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            errors.append("native model-copy attestation requires ordinary BF16/FP16/FP32 Parameters")
    return sorted(set(errors))


def master_owner(optimizer: Any, parameter: nn.Parameter) -> Any:
    for native in native_optimizers(optimizer):
        mapping = getattr(native, "model_param_group_index_map", None)
        if mapping is not None:
            # Both model_param_* maps contain LOCAL owned slices. Native model
            # buffers retain every parameter, including a zero-slice DP peer.
            if any(parameter in buffer.param_index_map
                   for buffers in getattr(native, "per_model_buffers", {}).values() for buffer in buffers):
                return native
        inner = getattr(native, "optimizer", None)
        master = getattr(parameter, "main_param", parameter)
        if any(candidate is master for group in getattr(inner, "param_groups", ()) for candidate in group["params"]):
            return native
    return None


def public_master_view(optimizer: Any, parameter: nn.Parameter) -> tuple[torch.Tensor | None, int, bool]:
    """Read the native public shard carrying DP ranges and shared-statistics metadata."""
    native = master_owner(optimizer, parameter)
    if native is None:
        return None, 0, False
    mapping = getattr(native, "model_param_group_index_map", None)
    if mapping is not None:
        if parameter not in mapping:
            return None, 0, True
        group, offset = mapping[parameter]
        region = native._get_model_param_range_map(parameter)["param"]
        return native.optimizer.param_groups[group]["params"][offset], int(region.start), True
    return getattr(parameter, "main_param", parameter), 0, False


def _executing_master(native: Any, public: torch.Tensor) -> torch.Tensor:
    inner = native.optimizer
    forward = getattr(inner, "param_to_inner_param", None)
    inverse = getattr(inner, "inner_param_to_orig_param", None)
    offloaded = getattr(getattr(native, "config", None), "optimizer_cpu_offload", False)
    if not offloaded and forward is None and inverse is None:
        return public
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer

    if not isinstance(inner, HybridDeviceOptimizer):
        raise ShardError("CPU optimizer master attestation requires the actual native HybridDeviceOptimizer")
    if not isinstance(forward, Mapping) or not isinstance(inverse, Mapping) or public not in forward:
        raise ShardError("Native hybrid optimizer master mapping is missing")
    master = forward[public]
    if (not isinstance(master, torch.Tensor) or master.is_meta or master.dtype != torch.float32
            or master.shape != public.shape or (master.numel() and not master.untyped_storage().nbytes())
            or inverse.get(master) is not public):
        raise ShardError("Native hybrid optimizer master shape/dtype/storage or inverse mapping differs")
    cpu_map = getattr(inner, "gpu_params_map_cpu_copy", None)
    cpu_inverse = getattr(inner, "cpu_copys_map_gpu_param", None)
    precision_map = getattr(inner, "param_to_fp32_param", None)
    if (not isinstance(cpu_map, Mapping) or not isinstance(cpu_inverse, Mapping)
            or not isinstance(precision_map, Mapping)):
        raise ShardError("Native hybrid optimizer copy/precision mappings are missing")
    if public in cpu_map:
        if cpu_map[public] is not master or cpu_inverse.get(master) is not public or master.device.type != "cpu":
            raise ShardError("Native hybrid optimizer CPU copy owner differs from its executing master")
    elif master is not public and (precision_map.get(public) is not master or master.device != public.device):
        raise ShardError("Native hybrid optimizer executing master has no declared copy/precision owner")
    owners = sum(candidate is master for owner in inner.sub_optimizers
                 for group in owner.param_groups for candidate in group["params"])
    if owners != 1:
        raise ShardError("Native hybrid optimizer executing master must belong to exactly one suboptimizer")
    return master


def master_view(optimizer: Any, parameter: nn.Parameter) -> tuple[torch.Tensor | None, int, bool]:
    """Read the executing FP32 master, including native CPU-offloaded leaves."""
    public, offset, distributed = public_master_view(optimizer, parameter)
    return (None if public is None else _executing_master(master_owner(optimizer, parameter), public),
            offset, distributed)


def expected_model_image(master: torch.Tensor, parameter: nn.Parameter) -> torch.Tensor:
    if master.dtype != torch.float32 or parameter.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ShardError("Native model-copy attestation requires an FP32 master and BF16/FP16/FP32 model storage")
    return master.detach().to(device=parameter.device, dtype=parameter.dtype)


def full_master_image(optimizer: Any, parameter: nn.Parameter, *, owner_group: Any = None) -> torch.Tensor:
    # Canonical callers provide the admitted DP authority, so damaged live
    # metadata cannot change which peers enter the reconstruction query.
    native, distributed = None, False
    group = owner_group
    master, offset = None, 0
    error = None
    try:
        native = master_owner(optimizer, parameter)
        distributed = native is not None and getattr(native, "model_param_group_index_map", None) is not None
        if distributed:
            assert native is not None
            actual_group = native.data_parallel_group
            if group is not None and actual_group is not group:
                if (actual_group is None or torch.distributed.get_process_group_ranks(actual_group)
                        != torch.distributed.get_process_group_ranks(group)):
                    raise ShardError("Native master DP owner differs from its admitted group")
            if group is None:
                group = actual_group
        public, offset, _distributed = public_master_view(optimizer, parameter)
        if public is not None:
            master = _executing_master(native, public)
        if master is not None and (master.dtype != torch.float32 or offset < 0
                                  or offset + master.numel() > parameter.numel()):
            raise ShardError("native FP32 master dtype/range differs from model storage")
        if master is not None:
            # Native public leaves need not be contiguous. Preserve their bits
            # while staging the owner's payload before any peer broadcast.
            master = master.detach().reshape(-1).to(device=parameter.device)
    except Exception as exc:
        error = f"native master metadata: {type(exc).__name__}: {exc}"
    if owner_group is not None:
        require_copy_agreement([] if error is None else [error], owner_groups=(owner_group,))
    if not distributed:
        if master is None or error is not None or master.numel() != parameter.numel():
            raise ShardError(error or "native optimizer owns no complete master for the model parameter")
        return master.detach().to(device=parameter.device).reshape(parameter.shape)
    assert native is not None
    if group is None or not torch.distributed.is_initialized():
        raise ShardError("Native master reconstruction requires the actual optimizer DP group")
    size, rank = torch.distributed.get_world_size(group), torch.distributed.get_rank(group)
    if size < 1 or not 0 <= rank < size:
        raise ShardError("Native master reconstruction requires DP owner-group membership")
    reports: list[Any] = [None] * size
    torch.distributed.all_gather_object(reports, (offset, 0 if master is None else master.numel(), error), group=group)
    problems = [problem for _, _, problem in reports if problem is not None]
    ranges = sorted((start, start + length) for start, length, _ in reports if length)
    cursor = 0
    for start, stop in ranges:
        if start != cursor:
            problems.append("native DP master ranges overlap or leave a coverage gap")
        cursor = stop
    if cursor != parameter.numel():
        problems.append("native DP master ranges do not cover the complete model parameter")
    if problems:
        raise ShardError("; ".join(problems))
    # Transport owned ranges without floating arithmetic: adding another
    # rank's +0.0 would destroy an owner's -0.0 bit in the attested reference.
    peers = torch.distributed.get_process_group_ranks(group)
    result = None
    segments = []
    errors = []
    try:
        result = torch.empty_like(parameter, dtype=torch.float32)
        for owner, (start, length, _error) in enumerate(reports):
            if not length:
                continue
            segment = result.view(-1)[start:start + length]
            if owner == rank:
                assert master is not None
                segment.copy_(master)
            segments.append((segment, peers[owner]))
    except Exception as exc:
        errors.append(f"native master payload: {type(exc).__name__}: {exc}")
    require_copy_agreement(errors, owner_groups=(group,))
    assert result is not None
    for segment, source in segments:
        torch.distributed.broadcast(segment, src=source, group=group)
    return result


def copyback_errors(optimizer: Any, named_parameters: Iterable[tuple[str, nn.Parameter]], *,
                    owner_groups: Mapping[nn.Parameter, Any] | None = None) -> list[str]:
    """Check every full live model image after native copies/gathers have drained."""
    errors = []
    for name, parameter in named_parameters:
        if not parameter.requires_grad:
            continue
        try:
            master = full_master_image(optimizer, parameter, owner_group=None if owner_groups is None else owner_groups[parameter])
            expected = expected_model_image(master, parameter)
            if not same_model_image(parameter.detach(), expected):
                errors.append(f"{name}: native optimizer master was not copied back to model storage")
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    return errors


def native_execution_groups(modules: Sequence[Any], *, allow_bare_hosts: bool = False) -> tuple[Any, ...]:
    """Resolve native lifecycle ownership, never gradient-statistics or global groups.

    Optimizer callers require their actual DDP owner. Residency additionally
    admits the existing bare native reference/inference hosts and their explicit
    process-group collection. Role coverage and membership are checked before
    transfer, including native singleton communicators.
    """
    if not torch.distributed.is_initialized():
        return ()
    groups = []
    for module in modules:
        owner, fields, role = module, ("tp_group", "pp_group", "dp_cp_group"), "DDP"
        if allow_bare_hosts:
            from .v2 import V2MegatronModel

            bare = isinstance(module, V2MegatronModel)
            if not bare and isinstance(module, nn.Module) and getattr(module, "model_api_version", None) == 1:
                from .host import IsoExecModel

                bare = isinstance(module, IsoExecModel)
            if bare:
                owner, fields, role = module.pg_collection, ("tp", "pp", "dp_cp"), "bare host pg_collection"
        for field in fields:
            group = getattr(owner, field, None)
            if group is None:
                raise ShardError(f"Native lifecycle agreement requires its {role} {field!r} owner; "
                                 "gradient-statistics groups do not establish execution coverage")
            try:
                size, rank = torch.distributed.get_world_size(group), torch.distributed.get_rank(group)
            except (RuntimeError, ValueError, TypeError) as error:
                raise ShardError(f"Native lifecycle agreement cannot read its {role} {field!r} membership") from error
            if size < 1 or not 0 <= rank < size:
                raise ShardError(f"Native lifecycle agreement requires membership in its {role} {field!r} owner")
            if all(group is not existing for existing in groups):
                groups.append(group)
    if not groups:
        raise ShardError("Native lifecycle agreement requires explicit DDP execution owners")
    return tuple(groups)


def require_copy_agreement(errors: list[str], *, owner_groups: Sequence[Any] = ()) -> None:
    """Exchange failures across explicit lifecycle groups; do not change norm math."""
    if torch.distributed.is_initialized():
        if not owner_groups or any(group is None for group in owner_groups):
            raise ShardError("Native model-copy agreement requires explicit execution-owner groups")
        failures = errors
        for group in owner_groups:
            size, rank = torch.distributed.get_world_size(group), torch.distributed.get_rank(group)
            if size < 1 or not 0 <= rank < size:
                raise ShardError("Native model-copy agreement requires membership in its optimizer owner group")
            reports: list[Any] = [None] * size
            torch.distributed.all_gather_object(reports, failures, group=group)
            failures = sorted(set(error for report in reports for error in report))
    else:
        failures = errors
    if failures:
        raise ShardError("Native optimizer model-copy attestation failed: " + "; ".join(failures))


__all__ = ["copy_policy_errors", "master_view", "public_master_view", "expected_model_image", "copyback_errors",
           "native_execution_groups", "require_copy_agreement"]
