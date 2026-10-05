"""Real CPU PP collectives over a native-free DDP/optimizer ABI fixture.

This verifies the canonical bridge and its refusal paths. It does not execute
Megatron DDP, its scheduler, CUDA or native optimizer kernels.
"""

from datetime import timedelta
from dataclasses import replace
from importlib import metadata as installed_metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn
from torch.multiprocessing.spawn import spawn

from collections.abc import Callable, Mapping, Sequence
from isoexec.model.v2.ownership import CanonicalTensorOwnership, PlacementEmissionPlan
from isoexec.runtimes.megatron.shared_parameter_sync import ParameterSync
from isoexec.runtimes.megatron.optimizer_copy import copyback_errors, require_copy_agreement
from isoexec.runtimes.parallel import PlanFacts, trivial_placement
from isoexec.schema import Axis, LogicalTensor, ShardError, replicated
from isoexec.sync.optimizer_binding import MasterImage, NamedParameters, OptimizerOptions
from isoexec.sync.parameter_sync import ParameterOwners, ParameterSync as CanonicalParameterSync


def test_actual_shared_native_factory_installs_one_canonical_finalizer_for_v1_and_v2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request: pytest.FixtureRequest,
) -> None:
    """Normal native imports, controlled CPU constructors; no native DDP/optimizer execution.

    Exercise the real common factory and the V2 adapter installer. The alternate
    constructor leaves only isolate unavailable GPU resources, not their caller.
    """
    distributed = pytest.importorskip("megatron.core.distributed")
    optimizer_module = pytest.importorskip("megatron.core.optimizer")
    host = pytest.importorskip("isoexec.runtimes.megatron.host")
    from isoexec.runtimes.megatron import v2
    from isoexec.runtimes.megatron.checkpoint import HostTopology
    from isoexec.runtimes.megatron.native_optimizer import MegatronOptimizerBinding

    assert installed_metadata.version("megatron-core") == "0.20.0+b3393bbb0"
    assert not torch.distributed.is_initialized()
    torch.distributed.init_process_group("gloo", init_method=(tmp_path / "factory-group").as_uri(),
                                        rank=0, world_size=1, timeout=timedelta(seconds=8))
    request.addfinalizer(torch.distributed.destroy_process_group)

    class Model(nn.Module):
        def __init__(self, version: int) -> None:
            super().__init__()
            self.model_api_version = version
            self.weight = nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
            self.config = SimpleNamespace(params_dtype=torch.bfloat16)
            self.topo = HostTopology(tp_size=2, pp_size=2, dp_size=2, sp=True)
            native = MegatronOptimizerBinding(torch.distributed.group.WORLD,
                                              validation_groups=(torch.distributed.group.WORLD,))
            self.parameter_sync = CanonicalParameterSync(None, native, native.pipeline_group, (), {})

    def cpu_ddp(config: Any, ddp_config: Any, model: Any, **_kwargs: Any) -> Any:
        group = torch.distributed.group.WORLD
        return SimpleNamespace(module=model, no_sync=lambda: None, ddp_config=ddp_config,
                               tp_group=group, pp_group=group, dp_cp_group=group,
                               param_to_bucket_group={})

    monkeypatch.setattr(distributed, "DistributedDataParallel", cpu_ddp)
    monkeypatch.setattr(optimizer_module, "get_megatron_optimizer",
                        lambda *_args, **_kwargs: SimpleNamespace(scale_loss=lambda loss: loss))
    for version in (1, 2):
        model = Model(version)
        calls: list[str] = []
        gradient = torch.tensor([1., 2.])

        def native_finalize(chunks: Any, num_tokens: Any = None, **kwargs: Any) -> None:
            assert chunks == () and num_tokens is None and kwargs["force_all_reduce"] is True
            calls.append("native_DP_SP")

        def canonical_sum() -> None:
            calls.append("canonical_PP_SUM")
            gradient.mul_(2)

        monkeypatch.setattr(host, "make_finalize_model_grads", lambda _model: native_finalize)
        monkeypatch.setattr(model.parameter_sync, "admit", lambda: calls.append("native_storage_admit"))
        monkeypatch.setattr(model.parameter_sync, "require_ready", lambda: None)
        monkeypatch.setattr(model.parameter_sync, "sum_gradients", canonical_sum)
        monkeypatch.setattr(model.parameter_sync.binding, "require_ready", lambda: None)
        # This factory selector isolates CPU constructor resources and proves
        # callback ownership. Real admission/query refusals use the four-rank
        # test_pp_dp_validation_cpu controls, not these partial native leaves.
        monkeypatch.setattr(model.parameter_sync.binding, "admission_errors", lambda _parameters: ())
        monkeypatch.setattr(model.parameter_sync.binding, "validate_query_order", lambda _parameters: None)
        # The real common factory owns storage admission and the callback for
        # both API versions. No fake RuntimeStage or model dataflow is used.
        factory: Any = host.wrap_ddp_and_optimizer
        ddp, optimizer = factory(model)
        assert calls == ["native_storage_admit"]
        callback = model.config.finalize_model_grads_func
        if version == 2:
            # Compatibility installer may attach/admit; it must not wrap the
            # common factory's callback again (the original numerical defect).
            install: Any = v2.install_parameter_sync
            install(model, ddp, optimizer)
            assert model.config.finalize_model_grads_func is callback
        callback(())
        assert calls.count("native_DP_SP") == calls.count("canonical_PP_SUM") == 1
        assert torch.equal(gradient, torch.tensor([2., 4.]))
        with pytest.raises(ShardError, match="already has an installation owner"):
            model.parameter_sync.finalizer(callback)


class _TensorOptimizerBinding:
    """An alternate optimizer port: all resources live in explicit mappings.

    It has no Megatron/DDP representation or parameter attribute mutations.
    Native kernel qualification remains outside this CPU binding-swap test.
    """

    def __init__(self, group: Any, parameters: NamedParameters, rank: int) -> None:
        self.pipeline_group = group
        self.validation_groups = (group,)
        self.ready = False
        self.gradients = {parameter: torch.tensor([1., 2.]) if rank == 0 else torch.tensor([3., 4.])
                          for _, parameter in parameters}
        self.masters = {parameter: parameter.detach().float().clone() for _, parameter in parameters}
        self.owners: dict[nn.Parameter, bool] = {}
        self.resources: tuple[tuple[nn.Parameter, torch.Tensor], ...] = ()

    def mark_replica(self, parameter: nn.Parameter, *, owner: bool) -> None:
        self.owners[parameter] = owner

    def admission_errors(self, parameters: NamedParameters) -> tuple[str, ...]:
        return tuple("Missing explicit optimizer resource" for _, parameter in parameters
                     if parameter not in self.masters or parameter not in self.gradients)

    def admit(self, parameters: NamedParameters) -> None:
        self.resources = tuple((parameter, self.gradients[parameter]) for _, parameter in parameters)
        self.ready = True

    def invalidate(self) -> None:
        self.ready = False

    def require_installed(self) -> None:
        if not self.ready:
            raise ShardError("Alternate optimizer binding is not installed")

    def require_ready(self) -> None:
        self.require_installed()
        if any(self.gradients[parameter] is not gradient for parameter, gradient in self.resources):
            raise ShardError("Alternate optimizer gradient owner changed")

    def gradient(self, parameter: nn.Parameter) -> torch.Tensor | None:
        return self.gradients.get(parameter)

    def master_image(self, parameter: nn.Parameter, *, initial: bool) -> MasterImage:
        master = self.masters[parameter]
        if initial and not torch.equal(master, parameter.detach().float()):
            raise ShardError("Alternate initial master mismatch")
        return MasterImage(master, master.to(parameter.dtype))

    def optimizer_options(self, parameter: nn.Parameter) -> OptimizerOptions | None:
        return (("learning_rate", 0.1),) if parameter in self.masters else None

    def validate_query_order(self, parameters: NamedParameters) -> None:
        # This explicit local-resource port performs no DP query collectives.
        pass

    def refresh_storage(self, parameters: NamedParameters) -> None:
        self.admit(parameters)

    def verify_copyback(self, parameters: NamedParameters) -> None:
        if any(not torch.equal(self.master_image(parameter, initial=False).model_value, parameter.detach())
               for _, parameter in parameters):
            raise ShardError("Alternate copy-back mismatch")

    def finalize_gradients(self, callback: Callable[..., Any], chunks: Sequence[Any],
                           num_tokens: torch.Tensor | None, kwargs: Mapping[str, Any]) -> Any:
        self.require_ready()
        return callback(chunks, num_tokens, **kwargs)


def _alternate_binding(rank: int, runtime: Any) -> None:
    model = nn.Module()
    if rank != 1:
        model.register_parameter("shared", nn.Parameter(torch.tensor([1., 2.], dtype=torch.bfloat16)))
    runtime = SimpleNamespace(plan=runtime.plan, prepared=runtime.prepared, module=model)
    parameters = tuple(model.named_parameters())
    native = _TensorOptimizerBinding(runtime.prepared.placement.pp.group, parameters, rank)
    def unavailable_authority(authority: Any) -> None:
        raise ShardError("This binding-only fixture owns no native residency transfer")
    context = ParameterOwners(model, runtime.prepared.placement, rank,
                              tuple(runtime.plan.emission_plans),
                              runtime.prepared.preparation.sharding.plan(runtime.prepared.placement),
                              unavailable_authority)
    binding = CanonicalParameterSync.from_owners(context, native)
    binding.mark_optimizer_replicas()
    binding.admit()
    assert tuple(native.owners.values()) == (() if rank == 1 else (rank == 0,))
    assert all(not any(name in vars(parameter) for name in ("shared", "main_grad", "main_param"))
               for _, parameter in parameters)
    calls = []

    def finalize(chunks: Sequence[Any], num_tokens: torch.Tensor | None, **kwargs: Any) -> None:
        assert chunks == () and num_tokens is None and kwargs == {"scale": 2}
        calls.append(True)
        for gradient in native.gradients.values():
            gradient.mul_(kwargs["scale"])

    binding.finalizer(finalize)((), scale=2)
    assert calls == [True]
    for gradient in native.gradients.values():
        assert torch.equal(gradient, torch.tensor([8., 12.]))
    binding.before_step()
    for master in native.masters.values():
        master.sub_(0.1)
    with pytest.raises(ShardError, match="master was not copied back"):
        binding.after_step()
    for parameter, master in native.masters.items():
        parameter.data.copy_(master.to(parameter.dtype))
    binding.admit()
    binding.after_step()
    if parameters:
        parameter = parameters[0][1]
        gradient = native.gradients[parameter]
        native.gradients[parameter] = gradient.clone()
        with pytest.raises(ShardError, match="gradient owner changed"):
            binding.require_ready()
        native.gradients[parameter] = gradient
        model.shared = nn.Parameter(parameter.detach().clone())
        with pytest.raises(ShardError, match="parameter owner changed"):
            binding.require_ready()


def _worker(rank: int, rendezvous: str) -> None:
    torch.distributed.init_process_group("gloo", init_method=rendezvous, world_size=3, rank=rank,
                                         timeout=timedelta(seconds=45))
    try:
        groups = [torch.distributed.new_group([index], backend="gloo") for index in range(3)]
        dp_group = torch.distributed.new_group([0, 2], backend="gloo")
        pp = torch.distributed.group.WORLD
        placement = replace(trivial_placement(), pp=Axis(3, rank, pp))
        model = nn.Module()
        if rank != 1:
            model.register_parameter("shared", nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.bfloat16)))
        record = PlacementEmissionPlan(CanonicalTensorOwnership("shared", "parameter", "shared"),
                                       (0, 2), 0, "shared", "first_consumer",
                                       ((0, ("shared",)), (2, ("shared",))))
        plan = SimpleNamespace(index=rank, emission_plans=(record,))
        facts = PlanFacts({"shared": LogicalTensor("shared", (2,), "bf16", replicated())}, {}, {})
        runtime: Any = SimpleNamespace(plan=plan, module=model,
                                       prepared=SimpleNamespace(placement=placement,
                                                                synchronization=None,
                                                                preparation=SimpleNamespace(sharding=facts)))
        binding = ParameterSync.prepare(runtime)
        with pytest.raises(ShardError, match="installed native"):
            binding.require_ready()
        binding.mark_optimizer_replicas()
        parameter = model.get_parameter("shared") if rank != 1 else None
        if parameter is not None:
            master = nn.Parameter(parameter.detach().float())
            setattr(master, "shared", rank != 0)
            setattr(parameter, "main_param", master)
            setattr(parameter, "main_grad", torch.tensor([1.0, 2.0]) if rank == 0 else torch.tensor([3.0, 4.0]))
            inner: Any = torch.optim.Adam([master], lr=0.01)
        else:
            master = None
            inner = None  # Native stub optimizers on empty PP stages own no inner optimizer.
        optimizer = SimpleNamespace(optimizer=inner, config=SimpleNamespace(optimizer="adam", clip_grad=0.0))
        if parameter is not None:
            # Pinned DistributedOptimizer performs this constructor round-trip.
            # Actual optimizer dictionaries then differ from orig_group records.
            original_group = inner.param_groups[0]
            inner.load_state_dict(inner.state_dict())
            optimizer.opt_group_ranges = [{"params": [parameter], "orig_group": original_group}]
            optimizer.model_param_group_index_map = {parameter: (0, 0)}
            optimizer.model_param_gbuf_map = {parameter: (0, parameter.dtype, 0)}
            optimizer.per_model_buffers = {0: [SimpleNamespace(param_index_map={parameter: (0, 2, 0)})]}
            optimizer.data_parallel_group = groups[rank]
            optimizer._get_model_param_range_map = lambda _parameter: {"param": SimpleNamespace(start=0)}
        ddp_config = SimpleNamespace(num_distributed_optimizer_instances=1, use_megatron_fsdp=False,
                                     use_distributed_optimizer=True)
        bucket = SimpleNamespace(ddp_config=ddp_config,
                                 intra_distributed_optimizer_instance_group=groups[rank])
        ddp = SimpleNamespace(module=model, ddp_config=ddp_config,
                              force_all_reduce=False,
                              param_to_bucket_group={} if parameter is None else {parameter: bucket},
                              tp_group=groups[rank], pp_group=pp, dp_cp_group=groups[rank])
        binding.install(model, ddp, optimizer)
        assert ddp.force_all_reduce is True
        assert parameter is None or getattr(parameter, "shared") == (rank != 0)
        calls = []

        def native_finalize(chunks: Any, num_tokens: Any, **kwargs: Any) -> None:
            assert chunks == [ddp] and num_tokens is None and kwargs["force_all_reduce"] is True
            calls.append(True)
            if parameter is not None:
                getattr(parameter, "main_grad").mul_(2)

        binding.finalizer(native_finalize)([ddp])
        assert calls == [True]
        if parameter is not None:
            assert torch.equal(getattr(parameter, "main_grad"), torch.tensor([8.0, 12.0]))
            assert master is not None
            master.grad = getattr(parameter, "main_grad").clone()
        binding.before_step()
        if rank == 2:
            inner.param_groups[0]["lr"] = 0.02
        # Stale orig_group options remain equal, but real native step policies
        # differ. Every PP peer must refuse BEFORE an optimizer writes anything.
        with pytest.raises(ShardError, match="pipeline optimizer options differ"):
            binding.before_step()
        if rank == 2:
            inner.param_groups[0]["lr"] = 0.01
        binding.admit()  # Refusal revoked readiness; recovery requires explicit re-admission.
        binding.before_step()
        if master is not None:
            inner.step()
            assert parameter is not None
        # Every PP master advances to W1, but every BF16 replica remains W0.
        # Independent replica checks cannot detect a uniformly skipped copy.
        with pytest.raises(ShardError, match="master was not copied back"):
            binding.after_step()
        if master is not None:
            assert parameter is not None
            # The native-free fixture now performs its supported native copy.
            parameter.data.copy_(master.detach().bfloat16())
        binding.admit()
        binding.after_step()
        if rank != 1:
            # Actual DP shard metadata, with complete model-buffer ownership on
            # every peer. Local optimizer maps are empty for a zero-slice rank.
            def native_shards(parameter: nn.Parameter, shard: torch.Tensor | None, start: int):
                return SimpleNamespace(
                    optimizer=SimpleNamespace(param_groups=[{"params": [] if shard is None else [shard]}]),
                    model_param_group_index_map={} if shard is None else {parameter: (0, 0)},
                    model_param_gbuf_map={} if shard is None else {parameter: (0, parameter.dtype, 0)},
                    per_model_buffers={0: [SimpleNamespace(param_index_map={parameter: (0, parameter.numel(), 0)})]},
                    data_parallel_group=dp_group,
                    get_grad_stats_parallel_group=lambda: dp_group,
                    _get_model_param_range_map=lambda _parameter: {"param": SimpleNamespace(start=start)},
                )

            one = nn.Parameter(torch.tensor([2.0], dtype=torch.bfloat16))
            zero_slice = native_shards(one, torch.tensor([2.0]) if rank == 0 else None, 0)
            require_copy_agreement(copyback_errors(zero_slice, (("one", one),)), owner_groups=(dp_group,))
            from isoexec.runtimes.megatron.native_optimizer import MegatronOptimizerBinding

            zero_slice.config = SimpleNamespace(optimizer="adam", clip_grad=0.0)
            zero_slice.opt_group_ranges = [{"params": [one] if rank == 0 else [], "orig_group": {"lr": 9.0}}]
            zero_slice.optimizer.param_groups[0]["lr"] = 0.125
            # This options-only helper is entered by the two DP holders, not
            # the empty middle pipeline stage.
            options_owner = MegatronOptimizerBinding(dp_group, validation_groups=(dp_group,), query_groups=(dp_group,))
            options_config = SimpleNamespace(use_distributed_optimizer=True)
            options_owner.attach(nn.Module(), SimpleNamespace(
                tp_group=dp_group, pp_group=dp_group, dp_cp_group=dp_group,
                ddp_config=options_config, param_to_bucket_group={one: SimpleNamespace(
                    ddp_config=options_config, intra_distributed_optimizer_instance_group=dp_group)}), zero_slice)
            options = options_owner.optimizer_options(one)
            assert options is not None and dict(options)["lr"] == 0.125  # Empty DP peer resolves the real owner.
            if rank == 2:
                zero_slice.model_param_group_index_map[one] = (3, 0)
            with pytest.raises(ShardError, match="Native optimizer options are invalid"):
                options_owner.optimizer_options(one)  # A local map error must refuse both DP peers, without hanging.

            mixed = nn.Parameter(torch.arange(4.0, dtype=torch.bfloat16))
            start = 0 if rank == 0 else 2
            owned = mixed.detach().float()[start:start + 2].clone().add_(1)
            mixed.data[start:start + 2].copy_(owned)  # Own W1 slice is correct; native gather is skipped.
            missing_gather = native_shards(mixed, owned, start)
            with pytest.raises(ShardError, match="master was not copied back"):
                require_copy_agreement(copyback_errors(missing_gather, (("mixed", mixed),)), owner_groups=(dp_group,))
        if parameter is not None:
            gradient = getattr(parameter, "main_grad")
            setattr(parameter, "main_grad", gradient.clone())
            with pytest.raises(ShardError, match="gradient buffer ownership changed"):
                binding.require_ready()
            setattr(parameter, "main_grad", gradient)
        _alternate_binding(rank, runtime)
        # A BF16-only comparison would hide this optimizer-master divergence.
        if rank == 2:
            assert master is not None
            master.data[0].add_(1e-6)
        with pytest.raises(ShardError, match="optimizer masters diverged"):
            binding.after_step()
    finally:
        torch.distributed.destroy_process_group()


def test_canonical_pp_gradient_binding_sums_nonadjacent_consumers_and_checks_masters(tmp_path: Path):
    rendezvous = (tmp_path / "pp-rendezvous").as_uri()
    spawn(_worker, args=(rendezvous,), nprocs=3, join=True)


def test_actual_mcore_bucket_group_modes_bind_their_native_gradient_owner(tmp_path: Path):
    """Native CPU constructor ABI only; no native DDP/CUDA backward is run."""
    buffers = pytest.importorskip("megatron.core.distributed.param_and_grad_buffer")
    configs = pytest.importorskip("megatron.core.distributed.distributed_data_parallel_config")
    from isoexec.runtimes.megatron.native_optimizer import MegatronOptimizerBinding

    assert installed_metadata.version("megatron-core") == "0.20.0+b3393bbb0"
    assert not torch.distributed.is_initialized() and not torch.cuda.is_initialized()
    torch.distributed.init_process_group("gloo", init_method=(tmp_path / "native-bucket-owner").as_uri(),
                                         world_size=1, rank=0, timeout=timedelta(seconds=30))
    try:
        group = torch.distributed.group.WORLD
        for distributed in (False, True):
            model = nn.Linear(2, 1, bias=False, dtype=torch.bfloat16, device="cpu")
            parameter = model.weight
            assert isinstance(parameter, nn.Parameter)
            gradient = torch.ones(parameter.numel(), dtype=torch.float32, device="cpu")
            setattr(parameter, "main_grad", gradient.reshape_as(parameter))
            config = configs.DistributedDataParallelConfig(use_distributed_optimizer=distributed)
            bucket = buffers._ParamAndGradBucket(
                [parameter], parameter.detach().reshape(-1), gradient, 0, parameter.numel(), 1.0, 0,
                {parameter: (0, parameter.numel(), 0)}, [],
            )
            bucket_group = buffers._ParamAndGradBucketGroup([bucket], config, group, 1)
            field = "intra_distributed_optimizer_instance_group" if distributed else "data_parallel_group"
            assert getattr(bucket_group, field) is group
            if distributed:
                assert not hasattr(bucket_group, "data_parallel_group")
            ddp = SimpleNamespace(module=model, ddp_config=config, force_all_reduce=False,
                                  param_to_bucket_group={parameter: bucket_group},
                                  tp_group=group, pp_group=group, dp_cp_group=group)
            optimizer = SimpleNamespace(optimizer=torch.optim.SGD([parameter], lr=0.125),
                                        config=SimpleNamespace(optimizer="sgd", clip_grad=0.0))
            binding = MegatronOptimizerBinding(group, validation_groups=(group,), query_groups=(group,))
            binding.attach(model, ddp, optimizer)
            parameters = (("weight", parameter),)
            assert binding.admission_errors(parameters) == ()
            options = binding.optimizer_options(parameter)
            assert options is not None and dict(options)["lr"] == 0.125
            binding.admit(parameters)
            binding.require_ready()
            assert ddp.force_all_reduce is True
            setattr(bucket_group, field, object())
            with pytest.raises(ShardError, match="gradient buffer ownership changed"):
                binding.require_ready()
            setattr(bucket_group, field, group)
            bucket_group.ddp_config = replace(config)
            assert "configuration differs" in binding.admission_errors(parameters)[0]
            bucket_group.ddp_config = config
            delattr(bucket_group, field)
            assert "gradient DP group" in binding.admission_errors(parameters)[0]
            setattr(bucket_group, field, group)
            binding.require_ready()
    finally:
        torch.distributed.destroy_process_group()
    assert not torch.cuda.is_initialized()
