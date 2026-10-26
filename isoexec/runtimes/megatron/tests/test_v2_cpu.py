"""Native-free Megatron ABI checks over real generated V2 programs.

These tests do not execute Megatron scheduling, communication or CUDA kernels.
The PP envelope uses real autograd, and recompute uses PyTorch's reentrant
checkpoint as a CPU analogue of MCore's reentrant checkpoint protocol.
"""

from dataclasses import replace
from importlib import metadata as installed_metadata
from pathlib import Path
import os
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint
from torch import nn

from isoexec.model.v2.capture import capture
from isoexec.model.v2.graph import PipelineError
from isoexec.model.v2.metadata import prepare_metadata
from isoexec.model.v2.partition import BoundaryValue, partition
from isoexec.model.v2.prepare import ModelPreparation, materialize_stage
from isoexec.model.v2.runtime import RuntimeStage
from isoexec.model.v2.sharding import tensor_plan_facts
from isoexec.model.v2.tests.test_capture_cpu import Block, Model
from isoexec.model.v2.text import text_inputs
from isoexec.model.v2.weights import WeightMap
from isoexec.ops.table import OpTable
from isoexec.nn import LMHead
from isoexec.runtimes.megatron import v2
from isoexec.runtimes.megatron.checkpoint import HostTopology
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import Axis, ShardError, replicated


def test_actual_mcore_carrier_assignment_and_variable_shape_abi():
    """Actual SDK ABI evidence, separate from controlled stage fixtures below.

    This checks CPU construction and pure native assignment/shape functions;
    it does not run DDP, the PP scheduler, collectives or CUDA kernels.
    """
    native = pytest.importorskip("megatron.core.transformer.transformer_config")
    schedule = pytest.importorskip("megatron.core.pipeline_parallel.schedules")
    assert installed_metadata.version("megatron-core") == "0.20.0+b3393bbb0"
    from isoexec.runtimes.precision import pin_fp32_ieee

    pin_fp32_ieee()
    model = Model().eval()
    model.units.extend([Block(), Block()])
    inputs = text_inputs(model, device="cpu", max_tokens=32)
    captured = capture(model, inputs.args, inputs.kwargs, dynamic_shapes=inputs.dynamic_shapes)
    metadata = prepare_metadata(model, captured)
    assert metadata.layer_count == 4
    for pp in (1, 2, 4):
        for dtype in (torch.bfloat16, torch.float32):
            # Authored SP lives in component placement. The native carrier keeps
            # native layer SP off, preventing a second token partition.
            topology = HostTopology(tp_size=2, pp_size=pp, dp_size=2, sp=True)
            config = v2.make_transformer_config(metadata, topology, carrier_dtype=dtype)
            assert isinstance(config, native.TransformerConfig)
            assert not config.sequence_parallel and config.variable_seq_lengths
            assert config.pipeline_dtype == dtype and config.params_dtype == dtype
            assert config.tensor_model_parallel_size == 2
            assert v2.pipeline_assignments(config, pp) == tuple(
                (rank * (4 // pp), (rank + 1) * (4 // pp)) for rank in range(pp)
            )
            assert schedule.get_tensor_shapes(
                seq_length=7, micro_batch_size=1, decoder_seq_length=7, config=config,
            ) == [()]
            # A feature pin must refuse before native execution can change paths.
            config.mtp_num_layers = 1
            with pytest.raises(RuntimeError, match="pin violated.*mtp_num_layers"):
                v2._native("isoexec.runtimes.megatron.host", "check_pins")(config, carrier_dtype=dtype)
    assert not torch.cuda.is_initialized()


def test_uneven_native_pipeline_assignment_has_explicit_admission_policy() -> None:
    config = SimpleNamespace(pipeline_model_parallel_size=2, num_layers=3,
                             virtual_pipeline_model_parallel_size=None, pipeline_model_parallel_layout=None)
    with pytest.raises(ShardError, match='num_layers=3.*pp_size=2.*Choose a dividing PP degree'):
        v2.pipeline_assignments(config, 2)


def test_actual_mcore_carriers_keep_deterministic_request_without_cli_environment_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Actual native constructors; field provenance only, no CUDA determinism claim."""
    native = pytest.importorskip("megatron.core.transformer.transformer_config")
    from isoexec.runtimes.megatron import host
    from isoexec.runtimes.megatron.tests.test_host_cpu import tiny_configs

    assert installed_metadata.version("megatron-core") == "0.20.0+b3393bbb0"
    model = Model()
    inputs = text_inputs(model, device="cpu", max_tokens=32)
    graph = capture(model, inputs.args, inputs.kwargs, dynamic_shapes=inputs.dynamic_shapes)
    metadata = prepare_metadata(model, graph)
    schema = next(iter(tiny_configs().values()))
    # Native CLI deterministic admission rejects Tree. Constructing a truthful
    # carrier field must not invoke that separate CLI environment policy.
    monkeypatch.setenv("NCCL_ALGO", "Tree")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    environment = {key: os.environ[key] for key in ("NCCL_ALGO", "CUBLAS_WORKSPACE_CONFIG")}
    algorithm = torch.are_deterministic_algorithms_enabled()
    constructors = (lambda **kwargs: host.make_transformer_config(schema, HostTopology(), **kwargs),
                    lambda **kwargs: v2.make_transformer_config(metadata, HostTopology(), **kwargs))
    for constructor in constructors:
        assert constructor().deterministic_mode is False
        for requested in (True, False):
            actual = constructor(deterministic_mode=requested)
            assert isinstance(actual, native.TransformerConfig) and actual.deterministic_mode is requested
            assert host.check_pins(actual)["sequence_parallel"] is False
            assert {key: os.environ[key] for key in environment} == environment
            assert torch.are_deterministic_algorithms_enabled() is algorithm
        for invalid in (1, None, "true"):
            with pytest.raises((host.HostInstallError, ShardError), match="deterministic_mode must be a bool"):
                constructor(deterministic_mode=invalid)
    assert not torch.cuda.is_initialized()


def test_pp_envelope_preserves_multi_live_values_views_and_backward():
    first = torch.arange(12.0).reshape(3, 4).t().detach().requires_grad_()
    second = torch.arange(24.0).reshape(4, 2, 3).requires_grad_()
    specs = (BoundaryValue("residual", "activation", "tensor", ("tokens", 3), torch.float32),
             BoundaryValue("branch", "activation", "tensor", ("tokens", 2, 3), torch.float32))
    wire = v2.pack_pipeline((first, second), specs, 4, torch.float32)
    assert tuple(wire.shape) == (4, 1, 9)
    values = v2.unpack_pipeline(wire, specs, 4, torch.float32)
    assert torch.equal(values["residual"], first) and torch.equal(values["branch"], second)
    assert values["residual"].untyped_storage().data_ptr() == wire.untyped_storage().data_ptr()
    (values["residual"].sum() + values["branch"].square().sum()).backward()
    assert first.grad is not None and torch.equal(first.grad, torch.ones_like(first))
    assert second.grad is not None and torch.equal(second.grad, 2 * second)
    with pytest.raises(ShardError, match="PP input must be"):
        v2.unpack_pipeline(wire[:, :, :-1], specs, 4, torch.float32)


def _abi(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(v2, "_native_abi", lambda: v2._NativeABI(
        model_type="native-free-decoder",
        viewless=lambda value, **_kwargs: value.clone(),
        checkpoint=lambda function, _distribute, *args: checkpoint(function, *args, use_reentrant=True),
    ))


def _runtimes(tmp_path: Path, *, pp: int, model: nn.Module | None = None,
              training: bool = True, pp_group: Any = None):
    if model is None:
        model = Model()
        # Ordinary stage ABI fixtures use disjoint embedding/head tensors;
        # canonical cross-stage ownership has separate collective fixtures.
        model.readout = LMHead(vocab=32, hidden=16)
    model.train(training)
    inputs = text_inputs(model, device="cpu", tokens=4, max_tokens=32, profile="trainer")
    captured = capture(model, inputs.args, inputs.kwargs, dynamic_shapes=inputs.dynamic_shapes)
    metadata = prepare_metadata(model, captured)
    preparation = ModelPreparation(metadata, tensor_plan_facts(model, metadata.inventory),
                                   WeightMap({name: name for name in metadata.inventory}))
    generator = torch.Generator().manual_seed(138)
    weights = {name: (torch.randn(spec.shape, generator=generator) * 0.04).bfloat16()
               for name, spec in metadata.inventory.tensors.items()}
    path = tmp_path / "weights.safetensors"
    save_file(weights, str(path))
    assignments = ((0, metadata.layer_count),) if pp == 1 else tuple((rank, rank + 1) for rank in range(pp))
    stages = partition(captured, assignments)
    runtimes = []
    for rank, stage in enumerate(stages):
        placement = replace(trivial_placement(), pp=Axis(pp, rank, pp_group))
        prepared = materialize_stage(stage, preparation, placement, device="cpu", checkpoint=path,
                                     op_table=OpTable(mode="reference"))
        runtimes.append(RuntimeStage(prepared))
    return tuple(runtimes), inputs, path


def _carrier(pp: int):
    return SimpleNamespace(hidden_size=16, pipeline_dtype=torch.bfloat16,
                                  fp8=None, fp4=None, virtual_pipeline_model_parallel_size=None,
                                  pipeline_model_parallel_layout=None, variable_seq_lengths=True,
                                  sequence_parallel=False, tensor_model_parallel_size=1,
                                  pipeline_model_parallel_size=pp, expert_model_parallel_size=1,
                                  expert_tensor_parallel_size=1, context_parallel_size=1)


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, pp: int, recompute: bool = False):
    _abi(monkeypatch)
    runtimes, inputs, _ = _runtimes(tmp_path, pp=pp)
    hosts = [v2.build_host(runtime, _carrier(pp),
                          topo=HostTopology.from_placement(runtime.prepared.placement), recompute=recompute)
             for runtime in runtimes]
    return tuple(hosts), inputs


def _run(hosts: tuple[v2.V2MegatronModel, ...], inputs: Any) -> torch.Tensor:
    ids, seq = inputs.args[:2]
    packed = SimpleNamespace(qkv_format="thd", cu_seqlens_q_padded=seq.cu_seqlens)
    output: torch.Tensor | None = None
    for host in hosts:
        host.set_input_tensor([output])
        output = host(ids.unsqueeze(0).to(torch.int32), packed_seq_params=packed)
    assert output is not None
    return output


def test_eval_profile_allows_model_only_onload_but_training_keeps_native_guard(tmp_path: Path,
                                                                             monkeypatch: pytest.MonkeyPatch):
    (host,), inputs = _fixture(tmp_path, monkeypatch, pp=1)
    blueprint = Model().eval()
    blueprint.readout = LMHead(vocab=32, hidden=16)
    examples = text_inputs(blueprint, device="cpu", tokens=4, max_tokens=32, profile="trainer")
    graph = capture(blueprint, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes)
    template = partition(graph, ((0, 2),))[0]
    host.runtime.add_profile(template, training=False)
    before = _run((host,), inputs)
    generation = host.runtime.prepared.generation
    parameters = tuple(host.parameters())
    host._native_training_resident = False  # Model-only onload leaves native gradients/optimizer parked.
    host.eval()
    assert not host.training and not host.runtime.module.training
    torch.testing.assert_close(_run((host,), inputs), before, rtol=0, atol=0)
    assert host.runtime.prepared.generation == generation
    assert all(actual is expected for actual, expected in zip(host.parameters(), parameters, strict=True))
    host.train()
    with pytest.raises(ShardError, match="gradients/optimizer are offloaded"):
        _run((host,), inputs)
    host._native_training_resident = True
    torch.testing.assert_close(_run((host,), inputs), before, rtol=0, atol=0)


def test_generated_pp2_host_matches_authored_pp1_and_recompute_gradients(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch):
    from isoexec.model.v2.runtime import RuntimeStage

    admit = RuntimeStage.admit

    def after_native_setup(runtime: RuntimeStage):
        assert runtime.module.placement is runtime.prepared.placement
        assert all(hasattr(parameter, "reduce_grad_over_tp") for parameter in runtime.module.parameters())
        return admit(runtime)

    monkeypatch.setattr(RuntimeStage, "admit", after_native_setup)
    reference, reference_inputs = _fixture(tmp_path, monkeypatch, pp=1)
    pipelined, pipeline_inputs = _fixture(tmp_path, monkeypatch, pp=2, recompute=True)
    expected = _run(reference, reference_inputs)
    actual = _run(pipelined, pipeline_inputs)
    assert torch.equal(actual, expected) and tuple(actual.shape) == (1, 4, 32)
    expected.square().mean().backward()
    actual.square().mean().backward()
    expected_grads = {binding.canonical_name: reference[0].stage.get_parameter(binding.local_name).grad
                      for binding in reference[0].runtime.prepared.bindings if binding.kind == "parameter"}
    actual_grads: dict[str, torch.Tensor] = {}
    for host in pipelined:
        assert host.logical_model is host.stage and len(tuple(host.children())) == 1
        for binding in host.runtime.prepared.bindings:
            if binding.kind != "parameter":
                continue
            gradient = host.stage.get_parameter(binding.local_name).grad
            assert gradient is not None and torch.isfinite(gradient).all(), binding.local_name
            name = binding.canonical_name
            assert name not in actual_grads, "ordinary native ABI fixtures must have unique canonical ownership"
            actual_grads[name] = gradient.clone()
    assert expected_grads.keys() == actual_grads.keys()
    for name, gradient in expected_grads.items():
        assert gradient is not None and torch.equal(gradient, actual_grads[name]), name
    with pytest.raises(ShardError, match="set_input_tensor expects"):
        pipelined[1].set_input_tensor([torch.empty(1), torch.empty(1)])


def test_megatron_boundary_reports_mixed_dtype_node_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    hosts, _ = _fixture(tmp_path, monkeypatch, pp=2)
    host = hosts[0]
    values = (BoundaryValue("skip_bf16", "activation", "tensor", (4, 16), torch.bfloat16),
              BoundaryValue("scores_fp32", "activation", "tensor", (4, 2), torch.float32))
    with pytest.raises(PipelineError) as error:
        v2.validate_pipeline_boundary(host.runtime.plan, pre_process=True, post_process=False,
                                      dtype=torch.bfloat16, outgoing=values)
    assert error.value.code == "PP_BOUNDARY_UNSUPPORTED"
    assert "skip_bf16" in str(error.value) and "scores_fp32" in str(error.value)


def test_native_storage_wrap_and_optimizer_completion_are_owner_scoped(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch):
    from isoexec.integrations.skyrl.scoring import _find_isoexec_stage
    from isoexec.runtimes.megatron import optimizer_sync
    from isoexec.model.v2.runtime import RuntimeStage
    from isoexec.ops import moe

    (host,), inputs = _fixture(tmp_path, monkeypatch, pp=1)
    (other,), _ = _fixture(tmp_path, monkeypatch, pp=1)
    assert _find_isoexec_stage(SimpleNamespace(module=SimpleNamespace(module=host))) is host
    borrowed = RuntimeStage(host.runtime.prepared).admit()
    before = _run((host,), inputs)
    old_storage = host.runtime.prepared.storage_snapshot()

    def native_wrap(model, **_kwargs):
        with pytest.raises(ShardError, match="not been admitted"):
            model.runtime.require_admission()
        with pytest.raises(ShardError, match="incomplete or changed"):
            borrowed.require_admission()
        for parameter in model.parameters():
            parameter.data = parameter.data.clone()
            setattr(parameter, "main_param", nn.Parameter(parameter.detach().float()))
        inner = torch.optim.SGD([getattr(parameter, "main_param") for parameter in model.parameters()], lr=0.01)
        return SimpleNamespace(module=model), SimpleNamespace(optimizer=inner, config=SimpleNamespace(bf16=True))

    monkeypatch.setattr(v2, "_native", lambda module, name: native_wrap)
    wrapped, optimizer = v2.wrap_ddp_and_optimizer(host)
    assert wrapped.module is host and torch.equal(_run((host,), inputs), before)
    with pytest.raises(ShardError, match="incomplete or changed"):
        host.runtime.prepared.require_storage_snapshot(old_storage)
    other.runtime.require_admission()

    original_import = optimizer_sync.importlib.import_module
    monkeypatch.setattr(optimizer_sync.importlib, "import_module",
                        lambda name: SimpleNamespace(ChainedOptimizer=type("NativeChained", (), {}))
                        if name == "megatron.core.optimizer" else original_import(name))
    monkeypatch.setattr(moe, "bump_sync_epoch",
                        lambda: pytest.fail("V2 optimizer completion must not refresh process-wide packing"))
    before_completion = host.runtime.prepared.storage_snapshot()
    with pytest.raises(RuntimeError, match="around the actual native step"):
        optimizer_sync.finish_optimizer_step(optimizer, [wrapped])
    with optimizer_sync.optimizer_update(optimizer, [wrapped]) as owned:
        assert owned is True
        with pytest.raises(ShardError, match="not been admitted"):
            host.runtime.require_admission()
        with pytest.raises(ShardError, match="incomplete or changed"):
            borrowed.require_admission()
        # The native step's first write is inside the owner's revoked interval.
        with torch.no_grad():
            parameter = next(host.parameters())
            getattr(parameter, "main_param").add_(0.01)
            parameter.copy_(getattr(parameter, "main_param"))
    host.runtime.require_admission()
    other.runtime.require_admission()
    with pytest.raises(ShardError, match="incomplete or changed"):
        host.runtime.prepared.require_storage_snapshot(before_completion)

    def failed_wrap(_model, **_kwargs):
        raise RuntimeError("native wrap failed")

    monkeypatch.setattr(v2, "_native", lambda module, name: failed_wrap)
    with pytest.raises(RuntimeError, match="native wrap failed"):
        v2.wrap_ddp_and_optimizer(host)
    with pytest.raises(ShardError):
        host.runtime.require_admission()
    with pytest.raises(ShardError):
        borrowed.require_admission()


@pytest.mark.parametrize("gradient_dtype", [torch.float32, torch.bfloat16])
def test_v2_native_residency_preserves_pending_grads_without_tensor_byte_digests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gradient_dtype: torch.dtype,
):
    from isoexec.model.v2.sync_state import StageSynchronization
    from isoexec.runtimes.megatron import optimizer_sync

    (host,), inputs = _fixture(tmp_path, monkeypatch, pp=1)
    sync = StageSynchronization(host.runtime, "native-free-residency",
                                training_validator=host.require_training_resources)
    host.runtime.install_synchronization(sync)
    expected = _run((host,), inputs)
    gradient = torch.arange(8.0, dtype=gradient_dtype)
    buffer = SimpleNamespace(grad_data=gradient)
    ddp = SimpleNamespace(module=host, buffers=[buffer], expert_parallel_buffers=[])
    optimizer = SimpleNamespace(optimizer=None)

    def unexpected_digest(*_args: Any, **_kwargs: Any) -> bytes:
        pytest.fail("V2 native residency must not hash model or optimizer tensor bytes")

    # Patch the byte-reading primitive only after fixture construction and the
    # baseline forward. The residency lifecycle below must still exercise real
    # owner invalidation, CPU images, pending gradients and storage refresh.
    monkeypatch.setattr(optimizer_sync, "tensor_digest", unexpected_digest)

    with optimizer_sync.native_residency(
        [ddp], optimizer, loading=False, move_model=False, move_optimizer=True,
    ):
        gradient.untyped_storage().resize_(0)  # Native DDP releases this storage.
    assert sync.resident is True
    host.require_weight_ready()
    with pytest.raises(ShardError, match="gradients/optimizer are offloaded"):
        host.require_execution_ready()
    ids, seq = inputs.args[:2]
    with pytest.raises(ShardError, match="gradients/optimizer are offloaded"):
        host.runtime.run({"input_ids": ids, "seq": seq})

    with optimizer_sync.native_residency(
        [ddp], optimizer, loading=False, move_model=True, move_optimizer=False,
    ):
        for parameter in host.parameters():
            setattr(parameter, "_offload_cpu_data", parameter.detach().clone())
            parameter.data = torch.empty(0, dtype=parameter.dtype)
    assert sync.resident is False
    with optimizer_sync.native_residency(
        [ddp], optimizer, loading=True, move_model=False, move_optimizer=True,
    ):
        gradient.untyped_storage().resize_(8 * gradient.element_size())
        gradient.zero_()  # Native restore is zero-initialized; the owner restores pending data.
    assert sync.resident is False
    assert torch.equal(gradient, torch.arange(8.0, dtype=gradient_dtype))
    with optimizer_sync.native_residency(
        [ddp], optimizer, loading=True, move_model=True, move_optimizer=False,
    ):
        for parameter in host.parameters():
            parameter.data = getattr(parameter, "_offload_cpu_data").clone()
    assert sync.resident is True
    assert torch.equal(_run((host,), inputs), expected)


def test_nonshared_optimizer_trusts_native_copyback_and_unqualified_modes_refuse_before_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from isoexec.runtimes.megatron import optimizer_sync

    (host,), _ = _fixture(tmp_path, monkeypatch, pp=1)
    assert host.parameter_sync is None
    parameters = tuple(host.parameters())
    for parameter in parameters:
        setattr(parameter, "main_param", nn.Parameter(parameter.detach().float()))
    masters = [getattr(parameter, "main_param") for parameter in parameters]
    optimizer = SimpleNamespace(optimizer=torch.optim.SGD(masters, lr=0.01), config=SimpleNamespace())
    original_import = optimizer_sync.importlib.import_module
    monkeypatch.setattr(optimizer_sync.importlib, "import_module",
                        lambda name: SimpleNamespace(ChainedOptimizer=type("NativeChained", (), {}))
                        if name == "megatron.core.optimizer" else original_import(name))
    generation = host.runtime.prepared.generation
    for mode in ("use_precision_aware_optimizer", "stochastic_rounding"):
        setattr(optimizer.config, mode, True)
        with pytest.raises(ShardError, match="no qualified deterministic model-copy policy"):
            with optimizer_sync.optimizer_update(optimizer, [host]):
                pytest.fail("Unqualified copy policy must refuse before the optimizer writes")
        setattr(optimizer.config, mode, False)
        assert host.runtime.prepared.generation == generation
        host.require_execution_ready()

    before = tuple(parameter.detach().clone() for parameter in parameters)
    monkeypatch.setattr(
        optimizer_sync,
        "copyback_errors",
        lambda *_args, **_kwargs: pytest.fail("V2 must not call global copyback_errors"),
    )
    with optimizer_sync.optimizer_update(optimizer, [host]):
        with torch.no_grad():
            for master in masters:
                master.add_(0.125)  # W1 masters, intentionally stale W0 model storage.
    assert all(torch.equal(parameter, old) for parameter, old in zip(parameters, before, strict=True))
    host.require_execution_ready()


class SharedAcrossStages(Model):
    def __init__(self):
        super().__init__()
        self.units.append(Block())
        self.readout = LMHead(vocab=32, hidden=16)
        self.shared = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16, device="meta"))

    def tensor_axes(self):
        return {"shared": replicated()}

    def forward(self, input_ids, seq, *, factor=1.0):
        hidden = self.lexicon(input_ids)
        for index, unit in enumerate(self.units):
            hidden = unit(hidden, seq)
            if index in (0, 2):
                hidden = hidden + self.shared
        return self.readout(self.finish(hidden) * factor)


def test_cross_stage_training_refuses_parameter_consumer_facts_without_ownership_protocol(tmp_path: Path,
                                                                                       monkeypatch: pytest.MonkeyPatch):
    _abi(monkeypatch)
    for model, pp, canonical, consumers in ((Model(), 2, "lexicon.weight", (0, 1)),
                                            (SharedAcrossStages(), 3, "shared", (0, 2))):
        # Frozen parameters do not license a distributed training ownership path.
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        runtimes, _, _ = _runtimes(tmp_path, pp=pp, model=model)
        if canonical == "shared":
            assert canonical not in {tie.logical for tie in runtimes[0].prepared.preparation.metadata.inventory.ties}
        for runtime in runtimes:
            facts = dict(runtime.plan.cross_stage_parameters)
            if runtime.plan.index not in consumers:
                assert not facts
                v2.build_host(runtime, _carrier(pp), topo=HostTopology.from_placement(runtime.prepared.placement))
                continue
            assert facts[canonical] == consumers
            constructs = (lambda: v2.V2MegatronModel(_carrier(pp), runtime,
                                                     topo=HostTopology.from_placement(runtime.prepared.placement)),
                          lambda: v2.build_host(runtime, _carrier(pp),
                                                topo=HostTopology.from_placement(runtime.prepared.placement)))
            for construct in constructs:
                with pytest.raises(ShardError, match="Phase 6 synchronization is required") as error:
                    construct()
                assert canonical in str(error.value) and str(consumers) in str(error.value)
    # A same-stage tie needs no cross-stage protocol, and PP1 reload stays valid.
    (runtime,), _, path = _runtimes(tmp_path, pp=1, model=Model())
    assert not runtime.plan.cross_stage_parameters
    host = v2.build_host(runtime, _carrier(1), topo=HostTopology.from_placement(runtime.prepared.placement))
    runtime.prepared.load(path)
    runtime.revalidate()
    host.runtime.require_admission()


def test_static_cross_stage_replicas_cannot_reacquire_admission_after_local_update(tmp_path: Path,
                                                                               monkeypatch: pytest.MonkeyPatch):
    _abi(monkeypatch)
    runtimes, inputs, path = _runtimes(tmp_path, pp=2, model=Model(), training=False)
    hosts = tuple(v2.build_host(runtime, _carrier(2), topo=HostTopology.from_placement(runtime.prepared.placement))
                  for runtime in runtimes)
    with torch.no_grad():
        initial = _run(hosts, inputs)
    runtime = runtimes[0]
    runtime.revalidate()
    owner = runtime.prepared
    generation, coverage = owner.generation, owner.receipt
    entered = False
    with pytest.raises(ShardError, match="Phase 6 replica synchronization"):
        with runtime.storage_update():
            entered = True
    assert not entered and owner.generation == generation and owner.receipt is coverage
    with torch.no_grad():
        assert torch.equal(_run(hosts, inputs), initial)
    # Switching the host to training cannot bypass the internal admission gate.
    hosts[0].train()
    with pytest.raises(ShardError, match="Phase 6 synchronization"):
        _run(hosts, inputs)
    hosts[0].eval()
    owner.load(path)
    with pytest.raises(ShardError, match="stale"):
        runtime.require_admission()
    with pytest.raises(ShardError, match="Phase 6 cross-stage replica synchronization"):
        runtime.revalidate()
    with pytest.raises(ShardError, match="Phase 6 cross-stage replica synchronization"):
        RuntimeStage(owner).admit()
    owner.module.train()
    with pytest.raises(ShardError, match="Phase 6 cross-stage replica synchronization"):
        RuntimeStage(owner).admit()
