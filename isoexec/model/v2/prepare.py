"""Materialize stage storage without inventing native activation layouts."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import torch
from torch import nn

from isoexec.checks.config import component_facts
from isoexec.core.bindings import BoundOp
from isoexec.nn.inspect import place, resolved_ops, verify_placed
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import LocalSpec, PlanFacts, validate_component_placement
from isoexec.schema import Placement, ShardError
from isoexec.storage import (
    attach_packed_experts,
    attach_packed_proj,
    localize_parameters,
    parameter_owner,
    refresh_packed_storage,
)

from ._clone import clone_stage
from .graph import ExecutionGraph
from .metadata import ModelMetadata, prepare_metadata
from .partition import StageModule, TensorBinding
from .sharding import stage_tensor_plan, tensor_plan_facts
from .source import ModelSource
from .weights import CheckpointMapping, WeightLoad, load_checkpoint, resolve_checkpoint_conversion_mapping

if TYPE_CHECKING:
    from .sync_state import StageSynchronization


class _TensorIdentity(NamedTuple):
    kind: Literal["parameter", "buffer"]
    name: str
    object_id: int
    data_ptr: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    stride: tuple[int, ...]

    @classmethod
    def of(cls, kind: Literal["parameter", "buffer"], name: str, t: torch.Tensor) -> "_TensorIdentity":
        return cls(kind, name, id(t), t.data_ptr(), tuple(t.shape), t.dtype, t.device, t.stride())


@dataclass(frozen=True)
class StorageSnapshot:
    """Worker-local storage identity for a future native adapter's admission.

    A snapshot describes storage, not a runnable graph. The adapter must still
    validate activation layouts, runtime resources, and the captured input guards.
    """

    owner: nn.Module = field(repr=False, compare=False)
    generation: int
    tensors: tuple[_TensorIdentity, ...]
    ops: tuple[tuple[str, str, int], ...]
    # Keep identity-bearing objects and allocations alive until the adapter
    # releases its snapshot, so IDs/addresses cannot be recycled into a match.
    _keepalive: tuple[object, ...] = field(repr=False, compare=False)


@dataclass(frozen=True)
class _LiveStorage:
    """Authoritative owner objects for a single full admission."""

    modules: Mapping[str, nn.Module]
    parameters: Mapping[str, torch.Tensor]
    buffers: Mapping[str, torch.Tensor]
    bindings: tuple[tuple[str, str, BoundOp], ...]

    @property
    def num_tensors(self) -> int:
        return len(self.parameters) + len(self.buffers)


@dataclass
class LocalStoragePreparation:
    """Attempt local commit work once while execution remains revoked.

    The native owner may prepare all participants before exchanging errors.
    A failed attempt cannot be silently retried by context-manager cleanup.
    """

    _action: Callable[[], None] = field(repr=False)
    _done: bool = field(default=False, init=False)
    _error: BaseException | None = field(default=None, init=False, repr=False)

    def prepare(self) -> None:
        if self._error is not None:
            raise self._error
        if self._done:
            return
        try:
            self._action()
        except BaseException as error:
            self._error = error
            raise
        self._done = True


def _live_storage(module: StageModule) -> _LiveStorage:
    modules = dict(module.named_modules(remove_duplicate=False))
    parameters: dict[str, torch.Tensor] = {}
    buffers: dict[str, torch.Tensor] = {}
    for path, child in modules.items():
        prefix = f"{path}." if path else ""
        parameters.update((prefix + name, value) for name, value in child._parameters.items() if value is not None)
        buffers.update((prefix + name, value) for name, value in child._buffers.items() if value is not None)
    bindings = tuple((site, slot, bound) for site, slots in resolved_ops(module).items()
                     for slot, bound in slots.items())
    return _LiveStorage(modules, parameters, buffers, bindings)


def _tensor_identity(live: _LiveStorage) -> tuple[_TensorIdentity, ...]:
    params = (_TensorIdentity.of("parameter", n, t) for n, t in live.parameters.items())
    buffers = (_TensorIdentity.of("buffer", n, t) for n, t in live.buffers.items())
    return (*params, *buffers)


def _op_identity(live: _LiveStorage) -> tuple[tuple[str, str, int], ...]:
    return tuple(sorted((site, slot, id(bound)) for site, slot, bound in live.bindings))


def _matches_snapshot(live: _LiveStorage, snapshot: StorageSnapshot) -> bool:
    if live.num_tensors != len(snapshot.tensors):
        return False
    index = 0
    for kind, named_tensors in (("parameter", live.parameters.items()), ("buffer", live.buffers.items())):
        for name, tensor in named_tensors:
            expected = snapshot.tensors[index]
            if (kind != expected.kind or name != expected.name or id(tensor) != expected.object_id
                    or tensor.data_ptr() != expected.data_ptr or tuple(tensor.shape) != expected.shape
                    or tensor.dtype != expected.dtype or tensor.device != expected.device
                    or tuple(tensor.stride()) != expected.stride):
                return False
            index += 1
    if _op_identity(live) != snapshot.ops:
        return False
    return True


@dataclass
class _ExecutionGuard:
    reason: str | None = "Checkpoint loading has not completed"

    def __call__(self, module: nn.Module, args: tuple[Any, ...]) -> None:
        if self.reason is not None:
            raise ShardError(f"V2 stage is not executable: {self.reason}")


@dataclass(frozen=True)
class ModelPreparation:
    """Whole-model facts resolved before either PP extraction or local placement."""

    metadata: ModelMetadata
    sharding: PlanFacts
    weights: CheckpointMapping
    identity: str | None = None
    identity_document: Mapping[str, Any] | None = None

    @property
    def definition_identity(self) -> Mapping[str, Any] | None:
        return None if self.identity_document is None else self.identity_document['definition_identity']


def prepare_model(source: ModelSource, model: nn.Module, captured: ExecutionGraph,
                  *, raw_config: Mapping[str, Any]) -> ModelPreparation:
    metadata = prepare_metadata(model, captured)
    from .identity import authored_identity

    identity, document = authored_identity(source, raw_config, captured, metadata.config.digest)
    config = source.build_config(raw_config)
    return ModelPreparation(metadata, tensor_plan_facts(model, metadata.inventory),
                            resolve_checkpoint_conversion_mapping(source, config, model, metadata.inventory),
                            identity, document)


@dataclass
class PreparedStage:
    """Loaded local storage plus declarations; native execution remains adapter-owned."""

    module: StageModule
    placement: Placement
    preparation: ModelPreparation
    specs: Mapping[str, LocalSpec]
    bindings: tuple[TensorBinding, ...]
    _guard: _ExecutionGuard = field(repr=False)
    _adapter_reason: str | None = field(repr=False)
    receipt: WeightLoad | None = None
    generation: int = 0
    # A static cross-stage replica cannot reset its baseline by creating another
    # RuntimeStage over this same owner after a local checkpoint reload.
    _static_cross_stage_generation: int | None = field(default=None, init=False, repr=False)
    synchronization: StageSynchronization | None = field(default=None, init=False, repr=False)

    def storage_snapshot(self) -> StorageSnapshot:
        """Issue a candidate admission token only after a complete local load."""
        if self.receipt is None:
            raise ShardError("V2 stage storage is not ready: checkpoint load or refresh is incomplete")
        live = _live_storage(self.module)
        tensors = (*live.parameters.values(), *live.buffers.values())
        storages = tuple(t.untyped_storage() for t in tensors)
        keepalive = (*tensors, *storages, *(bound for _, _, bound in live.bindings))
        return StorageSnapshot(self.module, self.generation, _tensor_identity(live), _op_identity(live), keepalive)

    def require_storage_snapshot(self, snapshot: StorageSnapshot) -> _LiveStorage:
        """Reject stale native storage assumptions, including external replacements."""
        if snapshot.owner is not self.module:
            raise ShardError("V2 stage storage admission belongs to a different stage")
        if self.receipt is None or snapshot.generation != self.generation:
            raise ShardError("V2 stage storage admission is stale: load or refresh is incomplete or changed")
        live = _live_storage(self.module)
        if not _matches_snapshot(live, snapshot):
            raise ShardError("V2 stage storage admission is stale: tensor storage or OP bindings changed")
        return live

    @property
    def bound_ops(self) -> Mapping[str, Mapping[str, BoundOp]]:
        # Read current bindings: engine attachment can fill slots after materialization.
        return resolved_ops(self.module)

    @property
    def missing_ops(self) -> Mapping[str, Mapping[str, str]]:
        return {path: slots for path, slots in verify_placed(self.module, required_only=True).items() if slots}

    def load(self, checkpoint: str | Path, *, revision: str | None = None) -> WeightLoad:
        """Resolve live storage; failures block entrypoints. The caller must quiesce
        execution first: the guard does not stop an already running forward.
        """
        # Revoke any native admission before the first checkpoint write. A failed
        # load may already have changed some tensors, so never restore the token.
        self.generation += 1
        self._guard.reason = "Checkpoint loading or packing refresh failed; discard this stage or reload it completely"
        self.receipt = None
        receipt = load_checkpoint(self.module, self.specs, self.bindings, self.preparation.weights,
                                  checkpoint, revision=revision)
        refresh_packed_storage(self.module)
        self.receipt = receipt
        self._guard.reason = self._adapter_reason
        return receipt

    @contextmanager
    def storage_update(self, *, refresh: bool = True) -> Iterator[LocalStoragePreparation]:
        """Revoke every execution view before a quiescent native storage change.

        Successful updates retain the checkpoint coverage receipt, which is not
        a weight-version acknowledgement. Failures remain blocked until reload.
        The caller must stop in-flight work and preserve complete tensor values.
        """
        if self.receipt is None:
            raise ShardError("V2 storage update requires a complete checkpoint load")
        coverage = self.receipt
        self.generation += 1
        self.receipt = None
        self._guard.reason = "Native storage update or packing refresh failed; reload this stage completely"
        def prepare() -> None:
            if refresh:
                refresh_packed_storage(self.module)
            # Candidate snapshots need coverage, but raw entrypoints remain
            # blocked by this guard until the native owner agrees to commit.
            self.receipt = coverage
        update = LocalStoragePreparation(prepare)
        yield update
        update.prepare()
        self._guard.reason = self._adapter_reason


def _allocate(stage: StageModule, bindings: tuple[TensorBinding, ...],
              specs: Mapping[str, LocalSpec], device: torch.device) -> None:
    by_name = {binding.local_name: binding for binding in bindings}
    local_params = {name: specs[by_name[name].canonical_name] for name, _ in stage.named_parameters()}
    parameter_ids = {id(value): name for name, value in stage.named_parameters()}
    aliases = localize_parameters(stage, local_params)
    # to_empty discards buffers too. Preserve initialized constants and require an
    # explicit weight declaration for meta buffers instead of leaving garbage.
    preserved: dict[int, torch.Tensor] = {}
    buffer_values: dict[str, torch.Tensor] = {}
    buffer_owners: dict[int, str] = {}
    for name, value in stage.named_buffers(remove_duplicate=False):
        binding = by_name[name]
        if id(value) in parameter_ids:
            raise ShardError(f"{name}: a buffer cannot also alias parameter {parameter_ids[id(value)]}")
        previous = buffer_owners.setdefault(id(value), name)
        if previous != name and (binding.synced or by_name[previous].synced):
            raise ShardError(f"{name}: shared buffer aliases involving {previous} need an explicit canonical "
                             "buffer contract; keep one registered synced buffer")
        if binding.synced:
            spec = specs[binding.canonical_name]
            owner, attr = parameter_owner(stage, name)
            owner._buffers[attr] = torch.empty(spec.local_shape, dtype=value.dtype, device="meta")
        else:
            if value.is_meta:
                raise ShardError(f"{name}: meta buffer has no value; declare it in synced_buffers() and weight.py "
                                 "or construct an initialized local buffer")
            if id(value) not in preserved:
                preserved[id(value)] = value.to(device=device)
            buffer_values[name] = preserved[id(value)]
    stage.to_empty(device=device)
    for alias, name in aliases.items():
        owner, attr = parameter_owner(stage, name)
        alias_owner, alias_attr = parameter_owner(stage, alias)
        alias_owner._parameters[alias_attr] = owner._parameters[attr]
    for name, value in buffer_values.items():
        owner, attr = parameter_owner(stage, name)
        owner._buffers[attr] = value


def materialize_stage(
    stage: StageModule,
    preparation: ModelPreparation,
    placement: Placement,
    *,
    device: str | torch.device,
    checkpoint: str | Path,
    revision: str | None = None,
    op_table: OpTable | None = None,
) -> PreparedStage:
    """Clone, place once, allocate and load a selected stage; leave the source untouched.

    Parameter plans support existing component placements. Running a graph with
    sharded activations or engine resources requires the native adapter's separate
    layout lowering; there is deliberately no public force-ready switch.
    """
    if stage.plan.index != placement.pp.rank:
        raise ShardError(f"Stage {stage.plan.index} does not belong to PP rank {placement.pp.rank}")
    for path, facts in component_facts(stage).items():
        if facts != preparation.metadata.component_facts.get(path):
            raise ShardError(f"{path}: component configuration changed after global preparation; rebuild and recapture")
    plans = stage_tensor_plan(preparation.sharding, stage.plan.tensors, placement)
    local = clone_stage(stage)
    table = OpTable() if op_table is None else op_table
    place(local, placement, op_table=table)
    validate_component_placement(local, placement)
    params = dict(local.named_parameters(remove_duplicate=False))
    buffers = dict(local.named_buffers(remove_duplicate=False))
    bindings = tuple(binding for binding in stage.plan.tensors
                     if binding.local_name in (params if binding.kind == "parameter" else buffers))
    wanted = {binding.local_name for binding in stage.plan.tensors if binding.kind == "parameter"
              and plans[binding.canonical_name].ep_local}
    if set(params) != wanted:
        raise ShardError(f"Placed parameters and tensor plans disagree: missing={sorted(wanted - set(params))}, "
                         f"extra={sorted(set(params) - wanted)}")
    held = {name: spec for name, spec in plans.items() if spec.ep_local}
    _allocate(local, bindings, held, torch.device(device))
    attach_packed_experts(local)
    attach_packed_proj(local)
    native_layout = placement.side == "engine" or placement.sp or any(
        axis.size > 1 for axis in (placement.tp, placement.ep, placement.etp, placement.cp)
    )
    reason = ("native adapter must lower and validate local activation layouts, capture guards, and runtime slots "
              "before executing this placement" if native_layout else None)
    missing = {path: slots for path, slots in verify_placed(local, required_only=True).items() if slots}
    if missing:
        reason = f"runtime adapter must attach required operation slots: {missing}"
    guard = _ExecutionGuard()
    local.register_forward_pre_hook(guard)
    if local.has_head_programs:
        local.body_program.register_forward_pre_hook(guard)
        local.head_program.register_forward_pre_hook(guard)
    result = PreparedStage(local, placement, preparation, held, bindings, guard, reason)
    result.load(checkpoint, revision=revision)
    return result


__all__ = ["ModelPreparation", "PreparedStage", "StorageSnapshot", "prepare_model", "materialize_stage"]
