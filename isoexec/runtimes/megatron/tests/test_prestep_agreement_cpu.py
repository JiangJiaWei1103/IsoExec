"""Genuine TP2/PP2 canonical validation; CPU native-owner collaborators, no CUDA step."""

from dataclasses import replace
from collections.abc import Mapping
from datetime import timedelta
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch import nn
from torch.multiprocessing.spawn import spawn

from isoexec.model.v2.capture import capture
from isoexec.model.v2.metadata import prepare_metadata
from isoexec.model.v2.partition import partition
from isoexec.model.v2.prepare import ModelPreparation, materialize_stage
from isoexec.model.v2.runtime import RuntimeStage
from isoexec.model.v2.sharding import tensor_plan_facts
from isoexec.model.v2.sync_state import StageSynchronization, SyncPhase
from isoexec.model.v2.text import text_inputs
from isoexec.model.v2.weights import WeightMap
from isoexec.ops.table import OpTable
from isoexec.core.bindings import BoundOp
from isoexec.runtimes.megatron import optimizer_sync, v2
from isoexec.runtimes.megatron.checkpoint import HostTopology
from isoexec.runtimes.megatron.shared_parameter_sync import ParameterSync
from isoexec.runtimes.megatron.tests.test_v2_cpu import Model, _abi, _carrier
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import Axis, ShardError
from safetensors.torch import save_file


class _LegacyOwner(nn.Module):
    """Only V1 transaction selection; real storage/binding, not EngineSurface qualification."""
    model_api_version = 1

    def __init__(self, runtime: RuntimeStage, binding: ParameterSync, groups: Any) -> None:
        super().__init__()
        self.unified = runtime.module
        self.parameter_sync = binding
        self.pg_collection = groups
        object.__setattr__(self.unified, 'placement', runtime.prepared.placement)
        self._native_storage_authority = None
        self._native_model_resident = self._native_training_resident = True
        self._parked_native_gradients = ()

    @property
    def logical_model(self) -> nn.Module:
        return self.unified


class _ValidationTable(OpTable):
    """This test performs no head/logprob math; required TP seam is explicit."""

    def bind(self, op: str, *, site: str, inputs: Mapping[str, Any] | None = None,
             convention: str | None = None, facts: Mapping[str, Any] | None = None) -> BoundOp:
        binding = super().bind(op, site=site, inputs=inputs, convention=convention, facts=facts)
        if op == 'logprobs.log_softmax':
            def unexecuted(*_args: Any, group: Any = None) -> Any:
                raise AssertionError('Validation-only TP seam must not execute numerical logprob math')
            return replace(binding, fn=unexecuted, impl='cpu_fixture.unexecuted_log_softmax')
        return binding


def _prestep_worker(rank: int, rendezvous: str, directory: str, version: int, mismatch: bool,
                    operation: str = 'prestep') -> None:
    torch.distributed.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4,
                                         timeout=timedelta(seconds=6))
    patch = pytest.MonkeyPatch()
    root = Path(directory)
    try:
        _abi(patch)
        timeout = timedelta(seconds=6)
        tp_groups = [torch.distributed.new_group(peers, backend='gloo', timeout=timeout) for peers in ([0, 1], [2, 3])]
        pp_groups = [torch.distributed.new_group(peers, backend='gloo', timeout=timeout) for peers in ([0, 2], [1, 3])]
        singletons = [torch.distributed.new_group([peer], backend='gloo', timeout=timeout) for peer in range(4)]
        pp, tp = rank // 2, rank % 2
        placement = replace(trivial_placement(), tp=Axis(2, tp, tp_groups[pp]), etp=Axis(2, tp, tp_groups[pp]),
                            pp=Axis(2, pp, pp_groups[tp]))
        groups = SimpleNamespace(tp=tp_groups[pp], pp=pp_groups[tp], dp_cp=singletons[rank])
        model = Model()
        inputs = text_inputs(model, device='cpu', tokens=4, max_tokens=32, profile='trainer')
        graph = capture(model, inputs.args, inputs.kwargs, dynamic_shapes=inputs.dynamic_shapes)
        metadata = prepare_metadata(model, graph)
        preparation = ModelPreparation(metadata, tensor_plan_facts(model, metadata.inventory),
                                       WeightMap({name: name for name in metadata.inventory}))
        local = root / str(rank)
        local.mkdir()
        checkpoint = local / 'weights.safetensors'
        save_file({name: torch.ones(spec.shape, dtype=torch.bfloat16) for name, spec in metadata.inventory.items()},
                  str(checkpoint))
        stage = partition(graph, ((0, 1), (1, 2))).stages[pp]
        runtime = RuntimeStage(materialize_stage(stage, preparation, placement, device='cpu', checkpoint=checkpoint,
                                                 op_table=_ValidationTable(mode='reference')))
        binding = ParameterSync.prepare(runtime, pg_collection=groups)
        carrier = _carrier(2)
        carrier.tensor_model_parallel_size = carrier.expert_tensor_parallel_size = 2
        host = (v2.build_host(runtime, carrier, topo=HostTopology.from_placement(placement),
                              pg_collection=groups, parameter_sync=binding)
                if version == 2 else _LegacyOwner(runtime, binding, groups))
        if isinstance(host, _LegacyOwner):
            def validate_legacy_authority(authority: Any) -> None:
                if authority is None or authority is not host._native_storage_authority:
                    raise ShardError('Legacy storage refresh requires its active native authority')
            binding = cast(ParameterSync, ParameterSync.from_owners(replace(binding.owners,
                validate_storage_authority=validate_legacy_authority), binding.binding))
            host.parameter_sync = binding
        sync = StageSynchronization(runtime, 'prestep-whole-mesh')
        runtime.install_synchronization(sync)
        binding.mark_optimizer_replicas()
        parameters = tuple(parameter for parameter in host.parameters() if parameter.requires_grad)
        masters = []
        for parameter in parameters:
            master = nn.Parameter(parameter.detach().float().clone())
            setattr(master, 'shared', getattr(parameter, 'shared', False))
            setattr(parameter, 'main_param', master)
            setattr(parameter, 'main_grad', torch.zeros_like(master))
            masters.append(master)
        cpu = torch.optim.SGD(masters, lr=0.125)
        native = SimpleNamespace(optimizer=cpu, config=SimpleNamespace(optimizer='sgd', clip_grad=0.0))
        config = SimpleNamespace(use_distributed_optimizer=False, num_distributed_optimizer_instances=1,
                                 use_megatron_fsdp=False)
        bucket = SimpleNamespace(ddp_config=config, data_parallel_group=singletons[rank])
        ddp = SimpleNamespace(module=host, ddp_config=config, force_all_reduce=False,
                              param_to_bucket_group={parameter: bucket for parameter in parameters},
                              tp_group=tp_groups[pp], pp_group=pp_groups[tp], dp_cp_group=singletons[rank])
        binding.install(host, ddp, native)
        runtime.admit()  # Native owner storage is installed before the live-options change.
        if mismatch and rank == 0 and operation == 'prestep':
            cpu.param_groups[0]['lr'] = 0.25  # Real live options differ in one PP subgroup only.
        before = [master.detach().clone() for master in masters]
        entered, error, after_step_calls = False, None, 0
        try:
            if operation == 'prestep':
                with optimizer_sync.optimizer_update(native, (ddp,)):
                    entered = True
                    for master in masters:
                        master.grad = torch.ones_like(master)
                    cpu.step()
                    raise ShardError('controlled normal step stop')
            elif operation == 'after_step':
                original_import = optimizer_sync.importlib.import_module
                patch.setattr(optimizer_sync.importlib, 'import_module', lambda name:
                              SimpleNamespace(ChainedOptimizer=type('UnusedCPUChain', (), {}))
                              if name == 'megatron.core.optimizer' else original_import(name))
                if mismatch and rank == 0:
                    with torch.no_grad():
                        for parameter, master in zip(parameters, masters, strict=True):
                            master.add_(0.125)
                            parameter.copy_(master.to(parameter.dtype))  # Local copy attests; PP replicas disagree.
                optimizer_sync.finish_optimizer_step(native, (ddp,))
            elif operation == 'update':
                original_import = optimizer_sync.importlib.import_module
                patch.setattr(optimizer_sync.importlib, 'import_module', lambda name:
                              SimpleNamespace(ChainedOptimizer=type('UnusedCPUChain', (), {}))
                              if name == 'megatron.core.optimizer' else original_import(name))
                patch.setattr(optimizer_sync, '_finish_copies', lambda *_args: None)
                patch.setattr(optimizer_sync, 'copyback_errors',
                              lambda *_args, **_kwargs: pytest.fail('V2 must trust native copyback'))
                original_after_step = binding.after_step

                def traced_after_step() -> None:
                    nonlocal after_step_calls
                    after_step_calls += 1
                    original_after_step()

                patch.setattr(binding, 'after_step', traced_after_step)
                with optimizer_sync.optimizer_update(native, (ddp,)):
                    entered = True
                    for master in masters:
                        master.grad = torch.ones_like(master)
                    cpu.step()
                    with torch.no_grad():
                        for parameter, master in zip(parameters, masters, strict=True):
                            parameter.copy_(master.to(parameter.dtype))
                        if mismatch and rank == 0:
                            held = binding._held()
                            assert held
                            held[0][1].add_(1)  # Retained ParameterSync must reject this stale shared value.
            else:
                assert isinstance(host, _LegacyOwner)
                host._native_training_resident = operation != 'refresh_values'
                with optimizer_sync.native_residency((ddp,), native, loading=True, move_model=True, move_optimizer=False):
                    if mismatch and rank == 0:
                        cpu.param_groups[0]['lr'] = 0.25  # Scalar options are checked by the canonical refresh.
        except Exception as caught:
            error = str(caught)
        report = dict(rank=rank, version=version, operation=operation, mismatch=mismatch, entered=entered,
                      master_changed=any(not torch.equal(old, new)
                      for old, new in zip(before, masters, strict=True)), error=error,
                      binding_ready=binding.ready, phase=sync.phase.value, after_step_calls=after_step_calls)
        (root / f'report-{rank}.json').write_text(json.dumps(report))
        # Keep refused processes alive for the counterexample. This filesystem
        # wait is not a collective and does not decide whether a step may start.
        deadline = time.monotonic() + 15
        while len(list(root.glob('report-*.json'))) != 4 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        patch.undo()
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize('version', [1, 2])
@pytest.mark.parametrize('mismatch', [False, True])
def test_pp_subgroup_prestep_refusal_blocks_every_tp_peer_before_writes(tmp_path: Path, version: int,
                                                                     mismatch: bool) -> None:
    spawn(_prestep_worker, args=((tmp_path / 'prestep-rendezvous').as_uri(), str(tmp_path), version, mismatch),
          nprocs=4, join=True)
    reports = [json.loads((tmp_path / f'report-{rank}.json').read_text()) for rank in range(4)]
    if mismatch:
        assert all(not report['entered'] and not report['master_changed'] for report in reports), reports
        assert all('pipeline optimizer options differ' in report['error'] for report in reports), reports
    else:
        assert all(report['entered'] and report['master_changed'] for report in reports), reports
        assert all('controlled normal step stop' in report['error'] for report in reports), reports
    assert all(report['binding_ready'] is False for report in reports)
    if version == 2:
        assert all(report['phase'] == SyncPhase.FAILED.value for report in reports)


@pytest.mark.parametrize('operation', ['after_step', 'refresh_storage', 'refresh_values'])
@pytest.mark.parametrize('mismatch', [False, True])
def test_v1_canonical_tail_refusal_reaches_every_tp_peer(tmp_path: Path, operation: str, mismatch: bool) -> None:
    spawn(_prestep_worker, args=((tmp_path / 'tail-rendezvous').as_uri(), str(tmp_path), 1, mismatch, operation),
          nprocs=4, join=True)
    reports = [json.loads((tmp_path / f'report-{rank}.json').read_text()) for rank in range(4)]
    if mismatch:
        assert all(report['error'] is not None and 'execution-owner' in report['error']
                   and report['binding_ready'] is False for report in reports), reports
        expected = 'replicas have different' if operation == 'after_step' else 'pipeline optimizer options differ'
        assert all(expected in report['error'] for report in reports), reports
    else:
        assert all(report['error'] is None and report['binding_ready'] is True for report in reports), reports


@pytest.mark.parametrize('mismatch', [False, True])
def test_v2_parameter_sync_skips_global_copyback_and_keeps_after_step(
    tmp_path: Path, mismatch: bool,
) -> None:
    spawn(_prestep_worker, args=((tmp_path / 'copyback-rendezvous').as_uri(), str(tmp_path), 2, mismatch, 'update'),
          nprocs=4, join=True)
    reports = [json.loads((tmp_path / f'report-{rank}.json').read_text()) for rank in range(4)]
    assert all(report['after_step_calls'] == 1 for report in reports), reports
    if mismatch:
        assert all(report['entered'] and 'Canonical optimizer post-step validation' in report['error']
                   for report in reports), reports
        assert all(report['binding_ready'] is False and report['phase'] == SyncPhase.FAILED.value
                   for report in reports), reports
    else:
        assert all(report['error'] is None and report['entered'] for report in reports), reports
        assert all(report['binding_ready'] is True and report['phase'] == SyncPhase.READY.value
                   for report in reports), reports
