"""Pinned MCore optimizer/storage representation behind a neutral binding."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import nn

from isoexec.schema import ShardError
from isoexec.sync.optimizer_binding import MasterImage, NamedParameters, OptimizerOptions, same_model_image
from isoexec.sync.parameter_sync import _gather
from .optimizer_copy import (
    copy_policy_errors,
    copyback_errors,
    expected_model_image,
    full_master_image,
    public_master_view,
    native_optimizers,
    require_copy_agreement,
    native_execution_groups,
    master_owner,
)


def _signature(group: dict[str, Any]) -> OptimizerOptions:
    values = []
    for key, value in sorted(group.items()):
        if key == "params":
            continue
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ShardError(f"Native optimizer option {key!r} must be scalar")
            value = value.item()
        if not isinstance(value, (str, int, float, bool, tuple, type(None))):
            raise ShardError(f"Native optimizer option {key!r} has unsupported type {type(value).__name__}")
        values.append((key, value))
    return tuple(values)


def _storage(tensor: torch.Tensor) -> tuple[Any, ...]:
    return tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device


def validation_resources(placement: Any, collection: Any = None) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Read already-created native handles before DDP exists; never infer ranks."""
    validation, queries = [], []
    for field, axis in (("tp", placement.tp), ("pp", placement.pp), ("dp_cp", placement.dp),
                        ("ep", placement.ep), ("expt_tp", placement.etp), ("cp", placement.cp)):
        group = getattr(collection, field, axis.group) if collection is not None else axis.group
        if group is None:
            if axis.size > 1:
                raise ShardError(f"Canonical native validation requires its explicit {field} owner")
            continue
        if all(group is not value for value in validation):
            validation.append(group)
        if field == "dp_cp":
            queries.append(group)
    for field in ("expt_dp", "intra_dist_opt"):
        group = getattr(collection, field, None) if collection is not None else None
        if group is not None:
            if all(group is not value for value in validation):
                validation.append(group)
            if all(group is not value for value in queries):
                queries.append(group)
    if not validation:
        raise ShardError("Canonical native validation requires explicit runtime groups")
    return tuple(validation), tuple(queries)


class MegatronOptimizerBinding:
    def __init__(self, group: Any, *, validation_groups: Sequence[Any] = (), query_groups: Sequence[Any] = ()) -> None:
        self._group = group
        self._validation_groups = tuple(validation_groups)
        self._query_groups = tuple(query_groups)
        self._resource_errors: tuple[str, ...] = ()
        self._model: nn.Module | None = None
        self._ddp: Any = None
        self._optimizer: Any = None
        self._ready = False
        self._replicas: dict[nn.Parameter, bool] = {}
        self._parameters: tuple[tuple[str, nn.Parameter], ...] = ()
        self._gradients: tuple[tuple[nn.Parameter, torch.Tensor, tuple[Any, ...], Any, Any], ...] = ()

    @property
    def pipeline_group(self) -> Any:
        return self._group

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def validation_groups(self) -> tuple[Any, ...]:
        if not self._validation_groups:
            raise ShardError("Native canonical validation has no declared execution-owner groups")
        return self._validation_groups

    def attach(self, model: nn.Module, ddp: Any, optimizer: Any) -> None:
        # Discovery may fail locally. Agree using the already-admitted resource
        # program before publishing any newly discovered communicator handles.
        prepared = self._validation_groups
        validation, queries = list(prepared), list(self._query_groups)
        errors = []
        try:
            actual = native_execution_groups((ddp,)) if torch.distributed.is_initialized() else ()
            for group in actual:
                if all(group is not existing for existing in validation):
                    validation.append(group)
            if ddp is not None:
                for group in (ddp.dp_cp_group, getattr(ddp, "expt_dp_group", None),
                              *(getattr(native, "data_parallel_group", None) for native in native_optimizers(optimizer))):
                    if group is not None and all(group is not existing for existing in queries):
                        queries.append(group)
                for bucket in ddp.param_to_bucket_group.values():
                    field = ("intra_distributed_optimizer_instance_group" if ddp.ddp_config.use_distributed_optimizer
                             else "data_parallel_group")
                    group = getattr(bucket, field, None)
                    if group is not None and all(group is not existing for existing in queries):
                        queries.append(group)
        except Exception as error:
            errors.append(f"Native execution-owner resources: {type(error).__name__}: {error}")
        try:
            require_copy_agreement(errors, owner_groups=prepared)
        except Exception:
            self.invalidate()
            raise
        self._model, self._ddp, self._optimizer = model, ddp, optimizer
        self._validation_groups, self._query_groups = tuple(validation), tuple(queries)
        self._resource_errors = ()

    def validate_query_order(self, parameters: NamedParameters) -> None:
        """Check the actual DP collective program before options/master queries."""
        claims: dict[Any, list[tuple[Any, ...]]] = {group: [] for group in self._query_groups}
        errors = []
        try:
            for name, parameter in parameters:
                if not parameter.requires_grad:
                    continue
                _, gradient_group = self._gradient_owner(parameter)
                native = master_owner(self._optimizer, parameter)
                master_group = getattr(native, "data_parallel_group", None)
                for group, operation in ((gradient_group, "gradient_owner"), (master_group, "master_owner")):
                    if group is None:
                        continue
                    if group not in claims:
                        raise ShardError("Native DP query group is outside declared canonical query resources")
                    claims[group].append((name, operation, tuple(parameter.shape), parameter.dtype))
        except Exception as error:
            errors.append(f"Native collective query admission: {type(error).__name__}: {error}")
        require_copy_agreement(errors, owner_groups=self.validation_groups)
        failures = []
        for group, program in claims.items():
            reports = _gather(tuple(program), group)
            if any(report != reports[0] for report in reports):
                failures.append("Native canonical DP parameter query order/coverage differs across peers")
        require_copy_agreement(failures, owner_groups=self.validation_groups)

    def mark_replica(self, parameter: nn.Parameter, *, owner: bool) -> None:
        self._replicas[parameter] = not owner
        setattr(parameter, "shared", not owner)

    def _gradient_owner(self, parameter: nn.Parameter) -> tuple[Any, Any]:
        bucket = self._ddp.param_to_bucket_group.get(parameter)
        if bucket is None:
            raise ShardError("actual native gradient bucket owner is missing")
        config = self._ddp.ddp_config
        if getattr(bucket, "ddp_config", None) is not config:
            raise ShardError("native gradient bucket configuration differs from its DDP owner")
        distributed = getattr(config, "use_distributed_optimizer", None)
        if type(distributed) is not bool:
            raise ShardError("native DDP use_distributed_optimizer mode is missing")
        # Pinned MCore selects the communication group by optimizer mode, even
        # when force_all_reduce changes its reduction algorithm. The distributed
        # bucket group does not expose data_parallel_group.
        field = "intra_distributed_optimizer_instance_group" if distributed else "data_parallel_group"
        group = getattr(bucket, field, None)
        if group is None:
            raise ShardError(f"actual native gradient DP group {field!r} is missing")
        return bucket, group

    def admission_errors(self, parameters: NamedParameters) -> tuple[str, ...]:
        if self._ddp is None or self._optimizer is None:
            return ("Native DDP/optimizer owner has not been attached",)
        config = self._ddp.ddp_config
        assert self._model is not None
        errors = [*self._resource_errors,
                  *copy_policy_errors(self._optimizer, self._model.parameters(), ddp_config=config)]
        if getattr(config, "num_distributed_optimizer_instances", 1) != 1 or getattr(
            config, "use_megatron_fsdp", False
        ):
            errors.append(
                "Canonical PP gradient binding requires one native distributed optimizer instance and Megatron DDP buffers"
            )
        if self._ddp.module is not self._model:
            errors.append("Native gradient binding must attach to the actual DDP model owner")
        for name, parameter in parameters:
            if parameter.requires_grad:
                try:
                    self._gradient_owner(parameter)
                except ShardError as exc:
                    errors.append(f"{name}: {exc}")
        if not self._parameters and any(
            getattr(native.optimizer, "state", {}) for native in native_optimizers(self._optimizer)
        ):
            errors.append("Restored PP optimizer state requires a canonical state-agreement binding")
        return tuple(errors)

    def _capture_gradients(self, parameters: NamedParameters) -> None:
        gradients, errors = [], []
        for name, parameter in parameters:
            if not parameter.requires_grad:
                continue
            try:
                gradient = self.gradient(parameter)
                bucket, group = self._gradient_owner(parameter)
                if gradient is None or gradient.shape != parameter.shape:
                    raise ShardError("native DDP main_grad storage is missing or has wrong shape")
                gradients.append((parameter, gradient, _storage(gradient), bucket, group))
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        reports = _gather(errors, self.pipeline_group)
        if any(reports):
            raise ShardError(f"Native gradient storage admission failed: {reports}")
        self._parameters, self._gradients = tuple(parameters), tuple(gradients)

    def admit(self, parameters: NamedParameters) -> None:
        # Explicit full-gradient fallback: this selects DP all-reduce for the
        # whole DDP owner, including noncanonical buckets. Native optimizer
        # shards and parameter all-gathers remain unchanged. Canonical PP SUM
        # needs complete gradients; native DP reduce-scatter ranges may differ
        # between PP stages. The overlapping backward hooks read this flag
        # before finalization, so setting only the finalizer argument is unsafe.
        # A cheaper bucket-specific policy needs an isolated native layout and
        # qualification of start/finish/readiness and predecessor-drain paths;
        # this binding does not install an unproved per-bucket override.
        self._ddp.force_all_reduce = True
        self._capture_gradients(parameters)
        self._ready = True

    def invalidate(self) -> None:
        self._ready = False

    def require_installed(self) -> None:
        if (
            not self.ready
            or not torch.distributed.is_initialized()
            or self._ddp.module is not self._model
            or self._ddp.force_all_reduce is not True
        ):
            raise ShardError("Cross-stage training requires an installed native gradient/optimizer binding")
        held = {parameter for _, parameter in self._parameters}
        for parameter, shared in self._replicas.items():
            if parameter not in held or getattr(parameter, "shared", False) != shared:
                raise ShardError("Native PP parameter/gradient-statistics ownership changed")

    def require_ready(self) -> None:
        self.require_installed()
        for parameter, gradient, storage, bucket, group in self._gradients:
            actual_bucket, actual_group = self._gradient_owner(parameter)
            if (
                self.gradient(parameter) is not gradient
                or _storage(gradient) != storage
                or actual_bucket is not bucket
                or actual_group is not group
            ):
                raise ShardError("Native DDP gradient buffer ownership changed; rebuild the binding")

    def gradient(self, parameter: nn.Parameter) -> torch.Tensor | None:
        value = getattr(parameter, "main_grad", None)
        if (
            not isinstance(value, torch.Tensor)
            or value.is_meta
            or (value.numel() and not value.untyped_storage().nbytes())
        ):
            return None
        return value

    def master_image(self, parameter: nn.Parameter, *, initial: bool) -> MasterImage:
        # The admitted DP group remains the agreement authority even when a
        # rank's live range metadata is damaged. Validate before reconstruction.
        errors = []
        group = None
        try:
            master, _offset, _distributed = public_master_view(self._optimizer, parameter)
            if master is not None and getattr(master, "shared", False) != self._replicas[parameter]:
                raise ShardError("Native master lost canonical gradient-statistics ownership")
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
        if torch.distributed.is_initialized():
            group = next((group for owner, _gradient, _storage, _bucket, group in self._gradients
                          if owner is parameter), None)
            if group is None:
                raise ShardError("Native master ownership agreement requires its admitted DDP group")
            reports = _gather(errors, group)
        else:
            reports = (errors,)
        if any(reports):
            raise ShardError(f"Native master ownership admission failed: {reports}")
        image = full_master_image(self._optimizer, parameter, owner_group=group)
        if initial and not same_model_image(image, parameter.detach().float()):
            raise ShardError("Initial native master differs from loaded canonical weight")
        return MasterImage(image, expected_model_image(image, parameter))

    def optimizer_options(self, parameter: nn.Parameter) -> OptimizerOptions | None:
        if not parameter.requires_grad:
            return None
        options = []
        errors = []
        group = next((group for owner, _gradient, _storage, _bucket, group in self._gradients
                      if owner is parameter), None)
        if group is None:
            # Pre-admission inspection requires the explicit native bucket;
            # admitted execution always uses its frozen DP authority.
            _, group = self._gradient_owner(parameter)
        try:
            options = self._local_optimizer_options(parameter)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
        reports = _gather((options, errors), group)
        failures = tuple(error for _, problems in reports for error in problems)
        if failures:
            raise ShardError("Native optimizer options are invalid: " + "; ".join(failures))
        resolved = tuple(option for peer, _ in reports for option in peer)
        if not resolved or any(option != resolved[0] for option in resolved) or len(options) > 1:
            raise ShardError("Native optimizer must own its PP replica exactly once")
        return resolved[0]

    def _local_optimizer_options(self, parameter: nn.Parameter) -> list[OptimizerOptions]:
        options = []
        for native in native_optimizers(self._optimizer):
            common = {
                f"native.{key}": getattr(native.config, key, None)
                for key in (
                    "optimizer",
                    "clip_grad",
                    "grad_norm_skip_threshold",
                    "bf16",
                    "fp16",
                    "use_precision_aware_optimizer",
                    "use_precision_aware_optimizer_no_fp8_or_ds_fp8",
                )
            }
            ranges = getattr(native, "opt_group_ranges", None)
            if ranges is not None:
                # This native index contains only locally owned shards. An
                # absent entry on a zero-slice DP peer is resolved below from
                # actual owners; do not reconstruct a global map by scanning.
                location = native.model_param_group_index_map.get(parameter)
                if location is not None:
                    index, offset = location
                    groups = native.optimizer.param_groups
                    if (not 0 <= index < len(ranges) or index >= len(groups)
                            or not 0 <= offset < len(ranges[index]["params"])
                            or ranges[index]["params"][offset] is not parameter
                            or offset >= len(groups[index]["params"])):
                        raise ShardError("Native optimizer group membership differs from its model parameter map")
                    # MCore retains orig_group as construction metadata, then
                    # load_state_dict replaces actual optimizer dictionaries.
                    # Read live scheduler values, never cache mutable options.
                    options.append(_signature({**groups[index], **common}))
            else:
                for group in native.optimizer.param_groups:
                    main = getattr(parameter, "main_param", parameter)
                    if any(candidate is parameter or candidate is main for candidate in group["params"]):
                        options.append(_signature({**group, **common}))
        return options

    def refresh_storage(self, parameters: NamedParameters) -> None:
        if not self.ready or self._ddp.module is not self._model or self._ddp.force_all_reduce is not True:
            raise ShardError("Native onload cannot replace an uninstalled gradient binding")
        self._capture_gradients(parameters)

    def verify_copyback(self, parameters: NamedParameters) -> None:
        try:
            self.validate_query_order(parameters)
            groups = {parameter: group for parameter, _gradient, _storage, _bucket, group in self._gradients}
            errors = [f"{name}: Native copyback requires its admitted DP owner"
                      for name, parameter in parameters if parameter.requires_grad and parameter not in groups]
            require_copy_agreement(errors, owner_groups=self.validation_groups)
            require_copy_agreement(copyback_errors(self._optimizer, parameters, owner_groups=groups),
                                   owner_groups=self.validation_groups)
        except Exception:
            self.invalidate()
            raise

    def finalize_gradients(
        self,
        callback: Callable[..., Any],
        chunks: Sequence[Any],
        num_tokens: torch.Tensor | None,
        kwargs: Mapping[str, Any],
    ) -> Any:
        self.require_ready()
        return callback(chunks, num_tokens, **{**kwargs, "force_all_reduce": True})


__all__ = ["MegatronOptimizerBinding"]
