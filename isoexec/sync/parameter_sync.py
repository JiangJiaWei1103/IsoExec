"""Canonical replica agreement and PP gradient sums over a native optimizer port."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from isoexec.model.v2.ownership import PlacementEmissionPlan
from isoexec.runtimes.parallel import LocalSpec
from isoexec.schema import Placement, ShardError, torch_dtype
from .optimizer_binding import NativeOptimizerBinding, OptimizerOptions, same_model_image

if TYPE_CHECKING:
    from isoexec.model.v2.runtime import RuntimeStage
    from isoexec.model.v2.sync_state import UpdateAuthority


def _gather(value: Any, group: Any) -> tuple[Any, ...]:
    result: list[Any] = [None] * torch.distributed.get_world_size(group)
    torch.distributed.all_gather_object(result, value, group=group)
    return tuple(result)


@dataclass(frozen=True)
class ParameterOwners:
    """Actual logical storage and canonical holders, independent of capture backend."""

    module: nn.Module
    placement: Placement
    stage: int
    records: tuple[PlacementEmissionPlan, ...]
    specs: dict[str, LocalSpec]
    validate_storage_authority: Callable[[Any], None]


@dataclass
class ParameterSync:
    """Canonical replica agreement independent of optimizer representation."""

    runtime: RuntimeStage | None
    binding: NativeOptimizerBinding
    group: Any
    records: tuple[PlacementEmissionPlan, ...]
    specs: dict[str, LocalSpec]
    _parameters: tuple[tuple[str, nn.Parameter], ...] = field(default=(), init=False, repr=False)
    _owners: ParameterOwners | None = field(default=None, init=False, repr=False)

    @property
    def owners(self) -> ParameterOwners:
        if self._owners is None:
            raise ShardError("Canonical synchronization has no actual parameter ownership context")
        return self._owners

    @classmethod
    def prepare(cls, runtime: RuntimeStage, binding: NativeOptimizerBinding) -> ParameterSync:
        records = tuple(
            record
            for record in runtime.plan.emission_plans
            if record.kind == "parameter" and len(record.consumer_stages) > 1
        )
        def validate_authority(authority: Any) -> None:
            sync = runtime.prepared.synchronization
            if sync is None:
                raise ShardError("Native storage refresh requires owner synchronization authority")
            sync.require_authority(authority)
        owners = ParameterOwners(runtime.module, runtime.prepared.placement, runtime.plan.index, records,
                                 runtime.prepared.preparation.sharding.plan(runtime.prepared.placement), validate_authority)
        result = cls.from_owners(owners, binding)
        result.runtime = runtime
        return result

    @classmethod
    def from_owners(cls, owners: ParameterOwners, binding: NativeOptimizerBinding) -> ParameterSync:
        records, group = owners.records, binding.pipeline_group
        axis = owners.placement.pp
        result = cls(None, binding, group, records, owners.specs)
        result._owners = owners
        def validate_group() -> None:
            if (not records or not torch.distributed.is_initialized() or group is None
                    or torch.distributed.get_world_size(group) != axis.size
                    or torch.distributed.get_rank(group) != axis.rank):
                raise ShardError("Canonical replica synchronization requires its actual pipeline group")
        result._require_peer_state(validate_group)
        result._require_peer_state(result._validate_replicas)
        return result

    @property
    def ready(self) -> bool:
        return self.binding.ready

    def _held(self) -> tuple[tuple[str, nn.Parameter], ...]:
        held = []
        for record in self.records:
            parameter = self._parameter(record)
            if parameter is not None:
                held.append((record.canonical_name, parameter))
        return tuple(held)

    def _parameter(self, record: PlacementEmissionPlan) -> nn.Parameter | None:
        rank = self.owners.stage
        if rank not in record.consumer_stages or not self.specs[record.canonical_name].ep_local:
            return None
        names = record.local_names(rank)
        values = tuple(self.owners.module.get_parameter(name) for name in names)
        if not values or any(value is not values[0] for value in values):
            raise ShardError(f"{record.canonical_name}: canonical PP aliases do not share one Parameter")
        return values[0]

    def _device(self) -> torch.device:
        held = next(chain(self.owners.module.parameters(), self.owners.module.buffers()), None)
        if held is not None:
            return held.device
        return (
            torch.device("cuda", torch.cuda.current_device())
            if torch.distributed.get_backend(self.group) == "nccl"
            else torch.device("cpu")
        )

    def _validate_replicas(self) -> None:
        manifests = _gather(self.records, self.group)
        if any(manifest != self.records for manifest in manifests):
            raise ShardError("Canonical PP ownership schedules differ across native ranks")
        claims = []
        errors = []
        for record in self.records:
            try:
                spec = self.specs[record.canonical_name]
                parameter = self._parameter(record)
                if parameter is not None:
                    for name in record.local_names(self.owners.stage):
                        alias = self.specs.get(name)
                        if alias is not None and (alias.full_shape, alias.local_shape, alias.dim, alias.ranges, alias.dtype) != (
                                spec.full_shape, spec.local_shape, spec.dim, spec.ranges, spec.dtype):
                            raise ShardError(f"{record.canonical_name}: tied local holder has different shard geometry")
                if parameter is not None and (
                    tuple(parameter.shape) != spec.local_shape or parameter.dtype != torch_dtype(spec.dtype)
                ):
                    raise ShardError(f"{record.canonical_name}: local PP replica differs from its shard plan")
                claims.append(
                    (
                        record,
                        spec.local_shape,
                        spec.dtype,
                        spec.dim,
                        spec.ranges,
                        spec.ep_local,
                        None if parameter is None else parameter.requires_grad,
                    )
                )
            except Exception as exc:
                errors.append(str(exc))
        reports = _gather((claims, errors), self.group)
        failures = tuple(error for _, problems in reports for error in problems)
        if failures:
            raise ShardError("Canonical PP replica admission failed: " + "; ".join(failures))
        for offset, record in enumerate(self.records):
            entries = tuple(report[0][offset] for report in reports)
            if any(entry[:6] != entries[0][:6] for entry in entries):
                raise ShardError(f"{record.canonical_name}: PP ownership or local shard layouts differ")
            trainability = {entries[rank][6] for rank in record.consumer_stages}
            if len(trainability) != 1:
                raise ShardError(f"{record.canonical_name}: PP replicas disagree on parameter trainability")
        device = self._device()
        mismatches = []
        for record in self.records:
            spec = self.specs[record.canonical_name]
            if not spec.ep_local:
                continue
            parameter = self._parameter(record)
            value = torch.empty(spec.local_shape, dtype=torch_dtype(spec.dtype), device=device)
            if self.owners.stage == record.emitter_stage:
                assert parameter is not None
                value.copy_(parameter.detach())
            source = torch.distributed.get_process_group_ranks(self.group)[record.emitter_stage]
            torch.distributed.broadcast(value, src=source, group=self.group)
            if parameter is not None and not same_model_image(parameter.detach(), value):
                mismatches.append(record.canonical_name)
        reports = _gather(tuple(mismatches), self.group)
        if any(reports):
            raise ShardError(f"Canonical PP replicas have different initial values: {reports}")

    def mark_optimizer_replicas(self) -> None:
        def mark() -> None:
            for record in self.records:
                parameter = self._parameter(record)
                if parameter is not None:
                    self.binding.mark_replica(parameter, owner=self.owners.stage == record.emitter_stage)
        self._require_peer_state(mark)

    def admit(self) -> None:
        self._require_peer_state(self._admission)
        self._require_peer_state(lambda: self.binding.validate_query_order(self._held()))
        self._require_peer_state(self._validate_optimizer)
        try:
            self._require_peer_state(lambda: self.binding.admit(self._held()))
            self._require_peer_state(lambda: self._check_masters(initial=not self._parameters))
            self._parameters = self._held()
        except BaseException:
            self.binding.invalidate()
            raise

    def _admission(self) -> None:
        errors = self.binding.admission_errors(self._held())
        if errors:
            raise ShardError(f"Canonical native binding admission failed: {errors}")

    def _validate_optimizer(self) -> None:
        claims: dict[str, OptimizerOptions] = {}
        errors = []
        for name, parameter in self._held():
            if not parameter.requires_grad:
                continue
            try:
                options = self.binding.optimizer_options(parameter)
                if options is None:
                    raise ShardError("Native optimizer has no options for its parameter")
                claims[name] = options
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        reports = _gather((claims, errors), self.group)
        failures = tuple(error for _, problems in reports for error in problems)
        if failures:
            raise ShardError("Canonical optimizer admission failed: " + "; ".join(failures))
        for record in self.records:
            options = tuple(
                report[0][record.canonical_name] for report in reports if record.canonical_name in report[0]
            )
            if options and (
                len(options) != len(record.consumer_stages) or any(option != options[0] for option in options)
            ):
                raise ShardError(f"{record.canonical_name}: pipeline optimizer options differ across replicas")

    def require_installed(self) -> None:
        self.binding.require_installed()
        if self.group is not self.owners.placement.pp.group:
            raise ShardError("Canonical pipeline group changed; rebuild the binding")
        current = self._held()
        if len(current) != len(self._parameters) or any(
            name != old_name or parameter is not old_parameter
            for (name, parameter), (old_name, old_parameter) in zip(current, self._parameters)
        ):
            raise ShardError("Canonical parameter owner changed; rebuild the binding")

    def require_ready(self) -> None:
        self.require_installed()
        self.binding.require_ready()

    def _require_peer_state(self, *checks: Callable[[], None]) -> None:
        """Agree on recoverable local validation before entering later collectives."""
        errors = []
        for check in checks:
            try:
                check()
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
        groups = self.binding.validation_groups
        if not groups or any(group is None for group in groups):
            raise ShardError("Canonical validation requires explicit runtime execution-owner groups")
        failures = tuple(errors)
        for group in groups:
            failures = tuple(sorted(set(error for report in _gather(failures, group) for error in report)))
        if failures:
            self._invalidate("canonical execution-owner validation failed")
            raise ShardError(f"Canonical owner validation failed: {failures}")

    def _invalidate(self, reason: str) -> None:
        self.binding.invalidate()
        if self.runtime is not None and self.runtime.prepared.synchronization is not None:
            self.runtime.prepared.synchronization.fail(reason)

    def before_step(self) -> None:
        self._require_peer_state(self.require_ready, self._admission)
        self._require_peer_state(lambda: self.binding.validate_query_order(self._held()))
        self._require_peer_state(self._validate_optimizer)

    def refresh_storage(self, authority: UpdateAuthority) -> None:
        self.refresh_values(authority)
        self._require_peer_state(lambda: self.binding.refresh_storage(self._held()))
        self._require_peer_state(self.require_ready)

    def refresh_values(self, authority: Any) -> None:
        """Validate a completed native transfer without demanding resident grads."""
        self._require_peer_state(lambda: self.owners.validate_storage_authority(authority), self.require_installed)
        self._require_peer_state(self._validate_replicas, self._admission)
        self._require_peer_state(lambda: self.binding.validate_query_order(self._held()))
        self._require_peer_state(self._validate_optimizer)
        self._require_peer_state(lambda: self._check_masters(initial=False))

    def after_step(self) -> None:
        self._require_peer_state(self.require_ready)
        self._require_peer_state(self._validate_replicas, self._admission)
        self._require_peer_state(lambda: self.binding.validate_query_order(self._held()))
        self._require_peer_state(lambda: self._check_masters(initial=False))

    def _check_masters(self, *, initial: bool) -> None:
        values: dict[str, torch.Tensor] = {}
        errors = []
        for name, parameter in self._held():
            if not parameter.requires_grad:
                continue
            try:
                image = self.binding.master_image(parameter, initial=initial)
                if (
                    image.value.shape != parameter.shape
                    or image.model_value.shape != parameter.shape
                    or image.model_value.dtype != parameter.dtype
                    or image.model_value.device != parameter.device
                    or not same_model_image(image.model_value, parameter.detach())
                ):
                    raise ShardError("native optimizer master was not copied back to model storage")
                values[name] = image.value
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        reports = _gather(errors, self.group)
        if any(reports):
            raise ShardError(f"Canonical master admission failed: {reports}")
        mismatches = []
        for record in self.records:
            kinds = _gather(
                None if record.canonical_name not in values else values[record.canonical_name].dtype, self.group
            )
            dtype = next((kind for kind in kinds if kind is not None), None)
            if dtype is None:
                continue
            if any(kind is not None and kind != dtype for kind in kinds):
                raise ShardError(f"{record.canonical_name}: native master image dtypes differ")
            value = torch.zeros(self.specs[record.canonical_name].local_shape, dtype=dtype, device=self._device())
            local = values.get(record.canonical_name)
            if self.owners.stage == record.emitter_stage:
                assert local is not None
                value.copy_(local)
            source = torch.distributed.get_process_group_ranks(self.group)[record.emitter_stage]
            torch.distributed.broadcast(value, src=source, group=self.group)
            if local is not None and not same_model_image(local, value):
                mismatches.append(record.canonical_name)
        reports = _gather(mismatches, self.group)
        if any(reports):
            raise ShardError(f"Canonical optimizer masters diverged: {reports}")

    def finalizer(self, callback: Callable[..., Any]) -> Callable[..., Any]:
        if getattr(callback, "_isoexec_parameter_sync_owner", None) is not None:
            raise ShardError("Canonical PP gradient finalizer already has an installation owner")
        def finalize(chunks: Sequence[Any], num_tokens: torch.Tensor | None = None, **kwargs: Any) -> Any:
            self._require_peer_state(self.require_ready, self._admission)
            self._require_peer_state(lambda: self.binding.validate_query_order(self._held()))
            try:
                result = self.binding.finalize_gradients(callback, chunks, num_tokens, kwargs)
            except BaseException:
                # The native callback may already have entered a collective;
                # revoke local readiness without adding a recovery collective.
                self._invalidate("native gradient finalization failed")
                raise
            self._require_peer_state(self.sum_gradients)
            return result

        setattr(finalize, "_isoexec_parameter_sync_owner", self)
        return finalize

    def sum_gradients(self) -> None:
        """Sum complete DP/TP finalized canonical contributions without rebinding."""
        self._require_peer_state(self.require_ready)
        device = self._device()
        errors = []
        gradients: dict[str, torch.Tensor] = {}
        def collect() -> None:
            for record in self.records:
                parameter = self._parameter(record)
                if parameter is None or not parameter.requires_grad:
                    continue
                gradient = self.binding.gradient(parameter)
                if gradient is None or tuple(gradient.shape) != tuple(parameter.shape):
                    errors.append(f"{record.canonical_name}: native gradient storage is missing or has wrong shape")
                else:
                    gradients[record.canonical_name] = gradient
            if errors:
                raise ShardError(f"Canonical PP gradient finalization failed: {errors}")
        self._require_peer_state(collect)
        for record in self.records:
            spec = self.specs[record.canonical_name]
            if not spec.ep_local:
                continue
            gradient = gradients.get(record.canonical_name)
            # Every peer agrees on the reduction dtype, including nonconsumers.
            kinds = _gather(None if gradient is None else gradient.dtype, self.group)
            dtype = next((kind for kind in kinds if kind is not None), None)
            if dtype is None:
                continue  # The canonical parameter is frozen on every consumer.
            def validate_dtype() -> None:
                if any(kind is not None and kind != dtype for kind in kinds):
                    raise ShardError(f"{record.canonical_name}: canonical PP gradient dtypes differ")
            self._require_peer_state(validate_dtype)
            value = torch.zeros(spec.local_shape, dtype=dtype, device=device)
            if gradient is not None:
                value.copy_(gradient)
            torch.distributed.all_reduce(value, group=self.group)
            if gradient is not None:
                gradient.copy_(value)


__all__ = ["ParameterSync", "ParameterOwners"]
