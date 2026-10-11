"""Real Gloo validation agreement on genuine stages; no native allocator/GPU proof."""

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch.multiprocessing.spawn import spawn

from isoexec.model.v2.sync_state import StageSynchronization, SyncPhase
from isoexec.runtimes.megatron import v2
from isoexec.runtimes.megatron.checkpoint import HostTopology
from isoexec.runtimes.megatron.optimizer_sync import native_residency
from isoexec.runtimes.megatron.shared_parameter_sync import ParameterSync
from isoexec.runtimes.megatron.tests.test_v2_cpu import Model, _abi, _carrier, _runtimes
from isoexec.schema import ShardError


def _residency_worker(rank: int, rendezvous: str, directory: str, fault: str, shared: bool) -> None:
    torch.distributed.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2,
                                         timeout=timedelta(seconds=8))
    patch = pytest.MonkeyPatch()
    try:
        _abi(patch)
        local = Path(directory) / str(rank)
        local.mkdir()
        runtimes, _inputs, _checkpoint = _runtimes(local, pp=2, model=Model() if shared else None,
                                                 pp_group=torch.distributed.group.WORLD)
        runtime = runtimes[rank]
        groups = SimpleNamespace(pp=torch.distributed.group.WORLD)
        binding = ParameterSync.prepare(runtime, pg_collection=groups) if shared else None
        host = v2.build_host(runtime, _carrier(2), topo=HostTopology.from_placement(runtime.prepared.placement),
                             pg_collection=groups, parameter_sync=binding)
        sync = StageSynchronization(runtime, 'residency-agreement')
        runtime.install_synchronization(sync)
        singleton = [torch.distributed.new_group([peer], backend='gloo') for peer in range(2)][rank]
        gradient = torch.arange(8.0)
        buffer = SimpleNamespace(grad_data=gradient)
        if binding is None:
            ddp = SimpleNamespace(module=host, buffers=[buffer], expert_parallel_buffers=[])
            optimizer = SimpleNamespace(optimizer=None)
        else:
            dp_groups = [torch.distributed.new_group([peer], backend='gloo') for peer in range(2)]
            binding.mark_optimizer_replicas()
            parameters = tuple(parameter for _, parameter in binding._held())
            masters = []
            for parameter in parameters:
                master = torch.nn.Parameter(parameter.detach().float().clone())
                setattr(master, 'shared', getattr(parameter, 'shared'))
                setattr(parameter, 'main_param', master)
                setattr(parameter, 'main_grad', torch.zeros_like(master))
                masters.append(master)
            config = SimpleNamespace(use_distributed_optimizer=False, num_distributed_optimizer_instances=1,
                                     use_megatron_fsdp=False)
            bucket = SimpleNamespace(ddp_config=config, data_parallel_group=dp_groups[rank])
            ddp = SimpleNamespace(module=host, buffers=[buffer], expert_parallel_buffers=[], ddp_config=config,
                                  force_all_reduce=False, param_to_bucket_group={parameter: bucket for parameter in parameters},
                                  tp_group=singleton, pp_group=torch.distributed.group.WORLD, dp_cp_group=singleton)
            optimizer = SimpleNamespace(optimizer=torch.optim.SGD(masters, lr=0.01),
                                        config=SimpleNamespace(optimizer='sgd', clip_grad=0.0))
            binding.install(host, ddp, optimizer)
        ddp.tp_group, ddp.pp_group, ddp.dp_cp_group = singleton, torch.distributed.group.WORLD, singleton
        if fault in ('packing', 'wrap_packing') and rank == 0:
            from isoexec.model.v2 import prepare
            original_refresh = prepare.refresh_packed_storage
            def failed_refresh(module: Any) -> None:
                original_refresh(module)
                assert sync.phase is SyncPhase.UPDATING
                raise ShardError('execution-owner controlled late packing refusal')
            patch.setattr(prepare, 'refresh_packed_storage', failed_refresh)
        if fault == 'snapshot' and rank == 0:
            original_snapshot = runtime.prepared.storage_snapshot
            def failed_snapshot():
                original_snapshot()
                assert sync.phase is SyncPhase.UPDATING
                raise ShardError('execution-owner controlled late snapshot refusal')
            patch.setattr(runtime.prepared, 'storage_snapshot', failed_snapshot)
        if fault == 'wrap_packing':
            original_native = v2._native
            patch.setattr(v2, '_native', lambda module, name:
                          (lambda *_args, **_kwargs: (ddp, optimizer))
                          if (module, name) == ('isoexec.runtimes.megatron.host', 'wrap_ddp_and_optimizer')
                          else original_native(module, name))
        if fault == 'gradient':
            with native_residency((ddp,), optimizer, loading=False, move_model=False, move_optimizer=True):
                gradient.untyped_storage().resize_(0)
            with pytest.raises(ShardError, match='execution-owner'):
                with native_residency((ddp,), optimizer, loading=True, move_model=False, move_optimizer=True):
                    if rank != 0:
                        gradient.untyped_storage().resize_(8 * gradient.element_size())
                        gradient.zero_()
            assert sync.phase is SyncPhase.FAILED
        elif fault != 'none':
            with pytest.raises(ShardError, match='execution-owner'):
                if fault == 'wrap_packing':
                    v2.wrap_ddp_and_optimizer(host)  # Only unavailable native constructors are isolated above.
                else:
                    with native_residency((ddp,), optimizer, loading=True, move_model=True, move_optimizer=False):
                        if rank == 0 and fault == 'transfer':
                            raise ValueError('rank-local native transfer refusal')
            assert sync.phase is SyncPhase.FAILED
        else:
            with native_residency((ddp,), optimizer, loading=True, move_model=True, move_optimizer=False):
                pass
            assert sync.phase is SyncPhase.READY
    finally:
        patch.undo()
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize('fault', ['none', 'transfer', 'gradient', 'packing', 'snapshot', 'wrap_packing'])
@pytest.mark.parametrize('shared', [False, True])
def test_residency_local_failure_reaches_every_real_pipeline_peer(tmp_path: Path, fault: str, shared: bool) -> None:
    spawn(_residency_worker, args=((tmp_path / 'residency-rendezvous').as_uri(), str(tmp_path), fault, shared),
          nprocs=2, join=True)
