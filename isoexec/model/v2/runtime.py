"""Lower captured token layouts and admit worker-local native stage execution."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, cast, TYPE_CHECKING

import torch
from torch import fx, nn
from torch._subclasses.fake_tensor import FakeTensor

from isoexec.checks.config import component_facts
from isoexec.nn.component import Component
from isoexec.nn.head import LMHead
from isoexec.nn.inspect import resolved_ops, verify_placed
from isoexec.schema import ShardError, torch_dtype

from .partition import BoundaryValue, StageModule, StagePlan
from .prepare import LocalStoragePreparation, PreparedStage, StorageSnapshot
from .input_policy import _normalize_token_ids
from .values import ValueSource, resolve_metadata, scalar_recipe
from .analysis import analyze_stage
from .dataflow import tensor_shape
from .lowering import _Movement, rewrite_stage

if TYPE_CHECKING:
    from .sync_state import StageSynchronization, UpdateAuthority


def _reference(module: nn.Module, path: str, *, child: bool) -> Any:
    if child:
        return module.get_submodule(path)
    owner, _, name = path.rpartition(".")
    return getattr(module.get_submodule(owner), name)


def _resolve_from_module_map(modules: Mapping[str, nn.Module], path: str, *, child: bool) -> Any:
    """Resolve path from traversed module map to avoid calling get_submodule()."""
    if child:
        return modules[path]
    owner, _, name = path.rpartition(".")
    return getattr(modules[owner], name)


@dataclass(frozen=True)
class _AdmissionGrant:
    snapshot: StorageSnapshot
    generation: int
    receipt: object | None
    module: StageModule
    training: bool
    synchronization: StageSynchronization | None


@dataclass(frozen=True)
class _ProgramReference:
    program: nn.Module
    path: str
    child: bool
    captured: object
    shared_with_prepared: bool


@dataclass
class _ExecutionScope:
    """Keep scope ownership after revocation so re-entry won't be mistaken for new execution."""

    grant: _AdmissionGrant | None = None


@dataclass
class RuntimeStage:
    """A lowered program sharing the prepared owner's live storage and validity."""

    prepared: PreparedStage
    module: StageModule = field(init=False)
    tp_gradient_parameters: frozenset[str] = field(init=False)
    last_aux: dict[str, torch.Tensor] = field(default_factory=dict, init=False, repr=False)
    _snapshot: StorageSnapshot | None = field(default=None, init=False, repr=False)
    _stream: dict[str, bool] = field(default_factory=dict, init=False, repr=False)
    _lowered_names: Mapping[str, str] = field(default_factory=dict, init=False, repr=False)
    _modes: tuple[tuple[int, bool], ...] = field(default=(), init=False, repr=False)
    _trainability: tuple[tuple[str, bool], ...] = field(default=(), init=False, repr=False)
    _param_aliases: tuple[tuple[str, tuple[str, ...]], ...] = field(default=(), init=False, repr=False)
    _program_references: tuple[_ProgramReference, ...] = field(default=(), init=False, repr=False)
    _extra_roots: tuple[str, ...] = field(default=(), init=False, repr=False)
    _op_bindings: tuple[tuple[str, str, int], ...] = field(default=(), init=False, repr=False)
    _source_stage: StageModule = field(init=False, repr=False)
    _profiles: dict[bool, dict[str, Any]] = field(default_factory=dict, init=False, repr=False)
    _execution_scope: _ExecutionScope | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._source_stage = self.prepared.module
        param_names: dict[str, list[str]] = {}
        for binding in self.prepared.bindings:
            if binding.kind == "parameter":
                param_names.setdefault(binding.canonical_name, []).append(binding.local_name)
        self._param_aliases = tuple((canonical, tuple(param_names[canonical])) for canonical in sorted(param_names))
        self._compile(self.prepared)
        self._profiles[self.module.training] = self._profile_state()

    def _compile(self, view: PreparedStage) -> None:
        lowering = analyze_stage(view)
        self.module = rewrite_stage(view, lowering)
        self.tp_gradient_parameters = lowering.tp_gradient_parameters
        self._stream = {node.name: bool(node.meta["isoexec_sequence_sharded"])
                        for node in self.module.graph.nodes if "isoexec_sequence_sharded" in node.meta}
        self._lowered_names = MappingProxyType(dict(self.module.meta["isoexec_logical_to_lowered"]))
        for boundary in (*view.module.plan.inputs, *view.module.plan.outputs):
            if boundary.kind == "tensor":
                self._sequence_layout(boundary.name)
        for name in self.module.head_inputs:
            self._sequence_layout(name, lowered=True)
        self._extra_roots = lowering.extra_roots
        self._modes = self._training_modes()
        self._trainability = self._parameter_trainability(
            dict(self.prepared.module.named_parameters(remove_duplicate=False)))
        programs: list[fx.GraphModule] = [self.module]
        if self.module.has_head_programs:
            programs.extend((self.module.body_program, self.module.head_program))
        references = []
        for program in programs:
            for node in program.graph.nodes:
                if node.op not in ("get_attr", "call_module"):
                    continue
                path, child = str(node.target), node.op == "call_module"
                captured = _reference(program, path, child=child)
                shared_with_prepared = False
                try:
                    owner = _reference(self.prepared.module, path, child=child)
                except AttributeError:
                    pass  # Native metadata/movement modules have their own owner.
                else:
                    binding = next((binding for binding in self.prepared.bindings
                                    if binding.local_name == path), None)
                    shared_with_prepared = (
                        (self._source_stage is self.prepared.module and (child or isinstance(owner, torch.Tensor)))
                        or (child and isinstance(owner, Component))
                        or (not child and binding is not None and (binding.kind == "parameter" or binding.synced))
                    )
                references.append(
                    _ProgramReference(program, path, child, captured, shared_with_prepared))
        self._program_references = tuple(references)
        self.module.register_forward_pre_hook(self._guard)
        if self.module.has_head_programs:
            self.module.body_program.register_forward_pre_hook(self._guard)
            self.module.head_program.register_forward_pre_hook(self._guard)

    def _profile_state(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in ("module", "tp_gradient_parameters", "_stream", "_lowered_names", "_modes",
                                                     "_trainability", "_program_references", "_extra_roots",
                                                     "_source_stage", "_op_bindings")}

    def add_profile(self, template: StageModule, *, training: bool) -> None:
        """Compile a separately captured mode over the already placed owner."""
        self._revoke_execution_grant()
        if training in self._profiles:
            raise ShardError("V2 mode profile is already installed")
        from .profiles import borrow_profile

        previous = self._profile_state()
        try:
            stage = borrow_profile(self.prepared, template, training=training)
            self._source_stage = stage
            self._compile(replace(self.prepared, module=stage))
            self._modes = tuple((id(module), training) for module in self.module.modules()
                                if module is self.module or isinstance(module, Component))
            self._op_bindings = self._binding_ids()
            self._profiles[training] = self._profile_state()
        finally:
            for name, value in previous.items():
                setattr(self, name, value)

    def prepare_mode(self, training: bool) -> None:
        if type(training) is not bool or training not in self._profiles:
            raise ShardError("V2 requested training mode has no independently captured profile")
        if self.module.training != training:
            self.require_source_ready()
            profile = self._profiles[training]
            self._check_program_references(profile["_program_references"])
            if self._binding_ids(profile["module"]) != profile["_op_bindings"]:
                raise ShardError("V2 native operation bindings changed; revalidate the runtime stage")

    def activate_mode(self, training: bool) -> None:
        """Select capture semantics without accepting a new storage generation."""
        self._revoke_execution_grant()
        if training not in self._profiles:
            raise ShardError("V2 requested training mode has no independently captured profile")
        for name, value in self._profiles[training].items():
            setattr(self, name, value)
        self.module.train(training)
        if self._snapshot is not None:
            self._require_live_storage()

    @property
    def plan(self) -> StagePlan:
        return self._source_stage.plan

    @property
    def training_tp_gradient_parameters(self) -> frozenset[str]:
        """The training profile owns native finalization even during evaluation."""
        return self._profiles.get(True, self._profile_state())["tp_gradient_parameters"]

    @property
    def root_defaults(self) -> Mapping[str, Any]:
        return self._source_stage.meta.get("isoexec_root_defaults", {})

    @property
    def head_path(self) -> str | None:
        return next((str(node.target) for node in self.module.graph.nodes if node.op == "call_module"
                     and isinstance(self.module.get_submodule(str(node.target)), LMHead)), None)

    @property
    def head_program(self) -> fx.GraphModule:
        return self.module.head_program

    @property
    def activation_inputs(self) -> tuple[BoundaryValue, ...]:
        return tuple(value for value in self.plan.inputs if value.source == "activation" and value.kind == "tensor")

    @property
    def activation_outputs(self) -> tuple[BoundaryValue, ...]:
        return tuple(value for value in self.plan.outputs if value.kind == "tensor")

    def _wire_sequence(self, values: Sequence[BoundaryValue]) -> tuple[bool, ...]:
        return tuple(self._sequence_layout(value.name) and self.prepared.placement.side == "trainer" for value in values)

    def _sequence_layout(self, name: str, *, lowered: bool = False) -> bool:
        """Resolve required boundary/head ownership through one rewrite mapping."""
        try:
            actual = name if lowered else self._lowered_names[name]
            return self._stream[actual]
        except KeyError as error:
            raise ShardError(f"{name}: required native token layout is missing from the logical-to-lowered mapping") from error

    @property
    def activation_input_sequence_sharded(self) -> tuple[bool, ...]:
        return self._wire_sequence(self.activation_inputs)

    @property
    def activation_output_sequence_sharded(self) -> tuple[bool, ...]:
        return self._wire_sequence(self.activation_outputs)

    def _guard(self, module: nn.Module, args: tuple[Any, ...]) -> None:
        if not self.module._owns_program(module):
            raise ShardError("V2 executable mode profile is inactive")
        self.require_admission()

    def _revoke_execution_grant(self) -> None:
        if self._execution_scope is not None:
            self._execution_scope.grant = None

    def _can_reuse_admission(self, grant: _AdmissionGrant) -> bool:
        snapshot = self._snapshot
        return (
            snapshot is grant.snapshot
            and snapshot is not None
            and snapshot.owner is self.prepared.module
            and self.prepared.generation == grant.generation
            and grant.receipt is not None
            and self.prepared.receipt is grant.receipt
            and self.module is grant.module
            and self.module.training == grant.training
            and self.prepared.synchronization is grant.synchronization
        )

    def require_full_admission(self) -> None:
        """Run every admission check even when an execution scope is already active."""
        if self.prepared.synchronization is not None:
            self.prepared.synchronization.require_local_admission()
        self._require_live_storage()

    def require_admission(self) -> None:
        scope = self._execution_scope
        if scope is not None and scope.grant is not None:
            if self._can_reuse_admission(scope.grant):
                if self.prepared.synchronization is not None:
                    self.prepared.synchronization.require_local_admission()
                return
            scope.grant = None
        self.require_full_admission()

    @contextmanager
    def admitted_execution(self) -> Iterator[None]:
        """Avoid repeating an unchanged admission within one synchronous runner call."""
        if self._execution_scope is not None:
            raise ShardError("V2 execution scope is already active")
        scope = _ExecutionScope()
        self._execution_scope = scope
        try:
            # Must do full admission for every new execution scope.
            self.require_full_admission()
            scope.grant = _AdmissionGrant(
                snapshot=cast(StorageSnapshot, self._snapshot),
                generation=self.prepared.generation,
                receipt=self.prepared.receipt,
                module=self.module,
                training=self.module.training,
                synchronization=self.prepared.synchronization,
            )
            yield
        finally:
            if self._execution_scope is scope:
                self._execution_scope = None

    def require_source_ready(self) -> None:
        """Validate readable model bytes without requiring resident gradient buffers."""
        if self.prepared.synchronization is not None:
            self.prepared.synchronization.require_ready()
        self._require_live_storage()

    def _require_live_storage(self) -> None:
        if self._snapshot is None:
            raise ShardError("V2 runtime stage has not been admitted; attach native resources and call admit()")
        live = self.prepared.require_storage_snapshot(self._snapshot)
        self._check_program_references(authoritative_modules=live.modules)
        if self._training_modes() != self._modes:
            raise ShardError("V2 stage training mode changed; capture and admit the requested mode again")
        if self._parameter_trainability(live.parameters) != self._trainability:
            raise ShardError("V2 stage parameter trainability changed; rebuild and recapture the gradient contract")
        if self._binding_ids() != self._op_bindings:
            raise ShardError("V2 native operation bindings changed; revalidate the runtime stage")

    def install_synchronization(self, binding: StageSynchronization) -> None:
        if binding.prepared is not self.prepared:
            raise ShardError("V2 synchronization binding belongs to another prepared owner")
        if self.prepared.synchronization not in (None, binding):
            raise ShardError("V2 prepared owner already has a different synchronization binding")
        self.prepared.synchronization = binding

    def require_execution_ready(self) -> None:
        if self.prepared.synchronization is not None:
            self.prepared.synchronization.require_ready()
        self.require_full_admission()

    def _binding_ids(self, module: nn.Module | None = None) -> tuple[tuple[str, str, int], ...]:
        return tuple(sorted((path, slot, id(binding)) for path, slots in resolved_ops(self.module if module is None else module).items()
                            for slot, binding in slots.items()))

    def _training_modes(self) -> tuple[tuple[int, bool], ...]:
        return tuple((id(module), module.training) for module in self.module.modules()
                     if module is self.module or isinstance(module, Component))

    def _parameter_trainability(self, parameters: Mapping[str, torch.Tensor]) -> tuple[tuple[str, bool], ...]:
        """Track trainability once per canonical tensor, preserving tied identity."""
        trainability = []
        for canonical, aliases in self._param_aliases:
            parameter = parameters[aliases[0]]
            for alias in aliases[1:]:
                if parameters[alias] is not parameter:
                    raise ShardError(f"{alias}: local aliases for {canonical} no longer share one Tensor")
            trainability.append((canonical, bool(parameter.requires_grad)))
        return tuple(trainability)

    def admit(self) -> RuntimeStage:
        self._revoke_execution_grant()
        self._snapshot = None
        self._validate_admission(require_receipt=True)
        self._snapshot = self.prepared.storage_snapshot()
        for profile in self._profiles.values():
            profile["_op_bindings"] = self._binding_ids(profile["module"])
        self._op_bindings = self._binding_ids()
        if self.plan.cross_stage_parameters and not self.module.training:
            if self.prepared._static_cross_stage_generation is None:
                self.prepared._static_cross_stage_generation = self.prepared.generation
        return self

    def _validate_admission(self, *, require_receipt: bool) -> None:
        anchor = self.prepared._static_cross_stage_generation
        if (self.prepared.synchronization is None and self.plan.cross_stage_parameters
                and anchor is not None and self.prepared.generation != anchor):
            details = "; ".join(f"{name}: PP stages {stages}" for name, stages in self.plan.cross_stage_parameters)
            raise ShardError(f"{details}: static replica storage generation changed; Phase 6 cross-stage "
                             "replica synchronization is required before re-admission")
        self._check_program_references()
        if self._training_modes() != self._modes:
            raise ShardError("V2 captured training mode changed; rebuild the capture for this mode")
        parameters = dict(self.prepared.module.named_parameters(remove_duplicate=False))
        if self._parameter_trainability(parameters) != self._trainability:
            raise ShardError("V2 stage parameter trainability changed; rebuild and recapture the gradient contract")
        if require_receipt and self.prepared.receipt is None:
            raise ShardError("V2 native admission requires a complete checkpoint load")
        self._check_local_storage()
        for path, facts in component_facts(self.prepared.module).items():
            if facts != self.prepared.preparation.metadata.component_facts.get(path):
                raise ShardError(f"{path}: captured component configuration changed; rebuild and recapture")
        from isoexec.storage import prepare_packed_storage

        prepare_packed_storage(self.module)
        missing = {path: slots for path, slots in verify_placed(self.module, required_only=True).items() if slots}
        if missing:
            raise ShardError(f"V2 native admission requires attached operation slots: {missing}")
        abstract = [f"{path}.{slot}" for path, slots in self.prepared.bound_ops.items()
                    for slot, binding in slots.items() if binding.impl.startswith("abstract.")]
        if abstract:
            raise ShardError(f"V2 native admission cannot execute metadata-only OP bindings: {abstract}")
        if any(value.source == "activation" and value.kind != "tensor" and value.recipe is None for value in self.plan.inputs):
            raise ShardError("V2 pipeline has a non-tensor activation without a root metadata recipe")

    def _check_program_references(
        self,
        references: tuple[_ProgramReference, ...] | None = None,
        *,
        authoritative_modules: Mapping[str, nn.Module] | None = None,
    ) -> None:
        """Cached executable views borrow the authoritative owner's exact objects."""
        refs = self._program_references if references is None else references
        programs: dict[int, nn.Module] = {id(self.module): self.module}
        programs.update((id(ref.program), ref.program) for ref in refs)
        modules = {key: dict(program.named_modules(remove_duplicate=False)) for key, program in programs.items()}
        authoritative = (dict(self.prepared.module.named_modules(remove_duplicate=False))
                         if authoritative_modules is None else authoritative_modules)
        for ref in refs:
            try:
                actual = _resolve_from_module_map(
                    modules[id(ref.program)], ref.path, child=ref.child)
            except (AttributeError, KeyError) as exc:
                raise ShardError(
                    f"{ref.path}: executable V2 reference is missing from its captured profile") from exc
            if actual is not ref.captured:
                raise ShardError(
                    f"{ref.path}: executable V2 reference does not match its captured profile")
            if not ref.shared_with_prepared:
                continue
            try:
                owner = _resolve_from_module_map(
                    authoritative, ref.path, child=ref.child)
            except (AttributeError, KeyError) as exc:
                raise ShardError(
                    f"{ref.path}: executable V2 reference is missing; rebuild the runtime/capture") from exc
            if actual is not owner:
                raise ShardError(
                    f"{ref.path}: executable V2 reference does not match the prepared owner; "
                    "rebuild the runtime/capture before execution")

    def _check_local_storage(self) -> None:
        aliases: dict[str, torch.Tensor] = {}
        for binding in self.prepared.bindings:
            if binding.kind != "parameter" and not binding.synced:
                continue
            spec = self.prepared.specs[binding.canonical_name]
            try:
                value = (self.prepared.module.get_parameter(binding.local_name) if binding.kind == "parameter"
                         else self.prepared.module.get_buffer(binding.local_name))
            except (AttributeError, KeyError) as exc:
                raise ShardError(f"{binding.local_name}: planned local storage is missing") from exc
            if (value.is_meta or isinstance(value, FakeTensor) or tuple(value.shape) != spec.local_shape
                    or value.dtype != torch_dtype(spec.dtype)):
                raise ShardError(f"{binding.local_name}: local storage does not match its shape/dtype plan "
                                 f"{spec.local_shape}/{spec.dtype}")
            if value.layout != torch.strided or not value.is_contiguous() or value.is_conj() or value.is_neg():
                raise ShardError(f"{binding.local_name}: native local storage requires contiguous strided tensors "
                                 "without lazy view flags")
            if binding.canonical_name in aliases and aliases[binding.canonical_name] is not value:
                raise ShardError(f"{binding.local_name}: local aliases for {binding.canonical_name} no longer share one Tensor")
            aliases[binding.canonical_name] = value

    def revalidate(self) -> RuntimeStage:
        return self.admit()

    def invalidate(self) -> None:
        """Block this execution view before a native owner changes its storage.

        The caller must quiesce in-flight work before mutation. Shared checkpoint
        updates additionally revoke every view through PreparedStage.load().
        """
        self._revoke_execution_grant()
        self._snapshot = None

    @contextmanager
    def storage_update(self) -> Iterator[LocalStoragePreparation]:
        """Bracket a native owner's storage change and revalidate after commit.

        Quiesce all users before entering. Shared admission is revoked before
        writes; partial failures block every view until a complete reload.
        """
        if self.prepared.synchronization is not None:
            raise ShardError("V2 synchronized storage changes require distributed_update(authority)")
        if self.plan.cross_stage_parameters and (not self.module.training
                                                 or self.prepared._static_cross_stage_generation is not None):
            details = "; ".join(f"{name}: PP stages {stages}" for name, stages in self.plan.cross_stage_parameters)
            raise ShardError(f"{details}: static cross-stage replicas cannot be updated locally; "
                             "Phase 6 replica synchronization is required")
        self.invalidate()
        with self.prepared.storage_update() as storage:
            snapshot, bindings = None, ()
            def prepare() -> None:
                nonlocal snapshot, bindings
                self._validate_admission(require_receipt=False)
                storage.prepare()
                snapshot = self.prepared.storage_snapshot()
                bindings = self._binding_ids()
            update = LocalStoragePreparation(prepare)
            yield update
            update.prepare()
        self._snapshot, self._op_bindings = snapshot, bindings

    @contextmanager
    def distributed_update(self, authority: UpdateAuthority, *, resident: bool = True) -> Iterator[LocalStoragePreparation]:
        binding = self.prepared.synchronization
        if binding is None or authority.owner is not binding:
            raise ShardError("V2 distributed update requires this owner's synchronization authority")
        binding.require_authority(authority)
        self.invalidate()
        try:
            with self.prepared.storage_update(refresh=resident) as storage:
                snapshot, ops = None, self._op_bindings
                def prepare() -> None:
                    nonlocal snapshot, ops
                    if resident:
                        with binding.audit_scope():
                            self._validate_admission(require_receipt=False)
                    storage.prepare()
                    if resident:
                        snapshot = self.prepared.storage_snapshot()
                        ops = self._binding_ids()
                update = LocalStoragePreparation(prepare)
                yield update
                update.prepare()
            # Every accessor and possible admission/packing refusal was
            # evaluated during preparation, before native peer agreement.
            self._snapshot, self._op_bindings = snapshot, ops
        except BaseException:
            binding.fail("owned storage update failed")
            raise

    def boundary_shape(self, value: BoundaryValue, root_values: Mapping[str, Any],
                       *, sequence_sharded: bool = False) -> tuple[int, ...]:
        """Resolve captured logical dimensions using the same root metadata rules."""
        node = next((node for node in self._source_stage.graph.nodes if node.name == value.name), None)
        shape = None if node is None else tensor_shape(node)
        if shape is None:
            raise ShardError(f"{value.name}: pipeline boundary has no captured Tensor dimensions")
        sources = cast(Mapping[Any, ValueSource], self._source_stage.meta.get("isoexec_metadata_sources", {}))
        roots = _normalize_token_ids({**self.root_defaults, **root_values})
        dimensions = []
        for index, dimension in enumerate(shape):
            if isinstance(dimension, torch.SymInt):
                query = fx.Graph().placeholder(f"{value.name}_dimension_{index}")
                query.meta["val"] = dimension
                dimensions.append(int(scalar_recipe(query, sources).resolve(roots, {})))
            else:
                dimensions.append(int(dimension))
        if sequence_sharded:
            tp = self.prepared.placement.tp.size
            if not dimensions or dimensions[0] % tp:
                raise ShardError(f"{value.name}: pipeline token extent must divide TP={tp}")
            dimensions[0] //= tp
        return tuple(dimensions)

    def _arguments(self, roots: Mapping[str, Any], activations: Mapping[str, torch.Tensor] | None) -> tuple[Any, ...]:
        inputs = _normalize_token_ids({**self.root_defaults, **roots})
        payload = {} if activations is None else activations
        result = []
        for value in self.plan.inputs:
            if value.source == "root":
                if value.name not in inputs:
                    raise ShardError(f"V2 stage {self.plan.index} needs root argument {value.name!r}")
                result.append(inputs[value.name])
            elif value.kind == "tensor":
                if value.name not in payload:
                    raise ShardError(f"V2 stage {self.plan.index} needs activation {value.name!r}")
                result.append(payload[value.name])
            else:
                result.append(resolve_metadata(value, inputs, payload))
        for name in self._extra_roots:
            if name not in inputs:
                raise ShardError(f"V2 stage {self.plan.index} needs root metadata argument {name!r}")
            result.append(inputs[name])
        return tuple(result)

    def run(self, root_values: Mapping[str, Any], activation_values: Mapping[str, torch.Tensor] | None = None,
            *, return_aux: bool = False) -> Any:
        self.require_admission()
        self.last_aux = {}
        result = self.module(*self._arguments(root_values, activation_values))
        aux: dict[str, torch.Tensor] = {}
        if self.plan.aux_outputs:
            result, aux = result
        if not self.module.has_head_programs and self.plan.outputs:
            values = result if isinstance(result, tuple) else (result,)
            result = tuple(value for spec, value in zip(self.plan.outputs, values, strict=True) if spec.kind == "tensor")
            if self.prepared.placement.side == "engine" and self.prepared.placement.sp:
                result = tuple(self._gather(value) if self._sequence_layout(spec.name) else value
                               for spec, value in zip(self.activation_outputs, result, strict=True))
        if return_aux:
            return result, aux
        self.last_aux = aux
        return result

    def forward_body(self, root_values: Mapping[str, Any], activation_values: Mapping[str, torch.Tensor] | None = None) -> tuple[Any, ...]:
        self.require_admission()
        self.last_aux = {}
        result = self.module.forward_body(*self._arguments(root_values, activation_values))
        if self.plan.aux_outputs:
            result, self.last_aux = result
        if self.prepared.placement.side == "engine" and self.prepared.placement.sp:
            result = tuple(self._gather(value) if isinstance(value, torch.Tensor) and self._sequence_layout(name, lowered=True)
                           else value for name, value in zip(self.module.head_inputs, result, strict=True))
        return result

    def compute_logits(self, *head_args: Any) -> torch.Tensor:
        self.require_admission()
        return self.module.compute_logits(*head_args)

    def _gather(self, value: torch.Tensor) -> torch.Tensor:
        movement = cast(_Movement, self.module.get_submodule("_isoexec_native_sp_gather"))
        return movement(value)



__all__ = ["RuntimeStage"]
