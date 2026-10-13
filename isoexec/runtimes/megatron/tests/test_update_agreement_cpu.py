"""Actual CPU SGD/Gloo over genuine runtime owners; no native CUDA optimizer proof."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.multiprocessing.spawn import spawn

from isoexec.model.v2.sync_state import StageSynchronization, SyncPhase
from isoexec.runtimes.megatron import optimizer_sync, v2
from isoexec.runtimes.megatron.checkpoint import HostTopology
from isoexec.runtimes.megatron.tests.test_v2_cpu import _abi, _carrier, _runtimes
from isoexec.schema import Axis, ShardError


@pytest.mark.parametrize('failed', [False, True])
def test_all_local_owners_prepare_before_any_ready_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                             failed: bool) -> None:
    from isoexec.model.v2 import prepare

    _abi(monkeypatch)
    hosts, syncs, modules = [], [], []
    for index in range(2):
        folder = tmp_path / str(index)
        folder.mkdir()
        (runtime,), _inputs, _checkpoint = _runtimes(folder, pp=1)
        host = v2.build_host(runtime, _carrier(1), topo=HostTopology.from_placement(runtime.prepared.placement))
        sync = StageSynchronization(runtime, f'local-owner-{index}')
        runtime.install_synchronization(sync)
        hosts.append(host)
        syncs.append(sync)
        modules.append(SimpleNamespace(module=host, buffers=[], expert_parallel_buffers=[]))
    original = prepare.refresh_packed_storage
    calls = []
    def refresh(module):
        assert all(sync.phase is SyncPhase.UPDATING for sync in syncs)
        calls.append(module)
        original(module)
        if failed and module is hosts[0].runtime.prepared.module:
            raise ShardError('controlled local preparation failure')
    monkeypatch.setattr(prepare, 'refresh_packed_storage', refresh)
    def transfer():
        with optimizer_sync.native_residency(modules, SimpleNamespace(optimizer=None),
                                              loading=True, move_model=True, move_optimizer=False):
            pass
    if failed:
        with pytest.raises(ShardError, match='local preparation failure'):
            transfer()
        assert all(sync.phase is SyncPhase.FAILED for sync in syncs)
    else:
        transfer()
        assert all(sync.phase is SyncPhase.READY for sync in syncs)
    assert len(calls) == 2  # No packing/accessor work is repeated after agreement.


def _update_worker(rank: int, rendezvous: str, directory: str, missed_copy: bool) -> None:
    torch.distributed.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2,
                                         timeout=timedelta(seconds=8))
    patch = pytest.MonkeyPatch()
    try:
        _abi(patch)
        singleton = [torch.distributed.new_group([peer], backend='gloo') for peer in range(2)][rank]
        local = Path(directory) / str(rank)
        local.mkdir()
        (runtime,), _inputs, _checkpoint = _runtimes(local, pp=1)
        runtime.prepared.placement = replace(runtime.prepared.placement, dp=Axis(2, rank, torch.distributed.group.WORLD))
        groups = SimpleNamespace(tp=singleton, pp=singleton, dp_cp=torch.distributed.group.WORLD)
        host = v2.build_host(runtime, _carrier(1), topo=HostTopology.from_placement(runtime.prepared.placement),
                             pg_collection=groups)
        sync = StageSynchronization(runtime, 'non-distributed-sgd-agreement')
        runtime.install_synchronization(sync)
        pairs = [(parameter, torch.nn.Parameter(parameter.detach().float().clone()))
                 for parameter in host.parameters() if parameter.requires_grad]
        for parameter, master in pairs:
            setattr(parameter, 'main_param', master)
            master.grad = torch.ones_like(master)
        cpu = torch.optim.SGD([master for _parameter, master in pairs], lr=0.125)
        native = SimpleNamespace(optimizer=cpu, config=SimpleNamespace(),
                                 get_grad_stats_parallel_group=lambda: singleton)
        ddp = SimpleNamespace(module=host, buffers=[], expert_parallel_buffers=[], bucket_groups=[],
                              expert_parallel_bucket_groups=[], tp_group=singleton, pp_group=singleton,
                              dp_cp_group=torch.distributed.group.WORLD)
        from isoexec.runtimes.megatron.optimizer_copy import native_execution_groups, require_copy_agreement
        assert torch.distributed.get_world_size(native.get_grad_stats_parallel_group()) == 1
        assert torch.distributed.group.WORLD in native_execution_groups((ddp,))
        with pytest.raises(ShardError, match='DDP.*owner'):
            native_execution_groups((SimpleNamespace(get_grad_stats_parallel_group=lambda: singleton),))
        with pytest.raises(ShardError, match='explicit execution-owner groups'):
            require_copy_agreement([])
        # Native CUDA copy/gather leaves are unavailable here. The real SGD and
        # manual copies below supply the same master/model contract to the real
        # comparator and transaction. No native optimizer body is substituted.
        original_import = optimizer_sync.importlib.import_module
        patch.setattr(optimizer_sync.importlib, 'import_module', lambda name:
                      SimpleNamespace(ChainedOptimizer=type('UnusedCPUChain', (), {}))
                      if name == 'megatron.core.optimizer' else original_import(name))
        patch.setattr(optimizer_sync, '_finish_copies', lambda *_args: None)
        patch.setattr(optimizer_sync, 'copyback_errors',
                      lambda *_args, **_kwargs: pytest.fail('V2 must not call global copyback_errors'))

        def step() -> None:
            with optimizer_sync.optimizer_update(native, (ddp,)) as owned:
                assert owned and sync.phase is SyncPhase.UPDATING
                cpu.step()
                if not missed_copy or rank != 0:
                    with torch.no_grad():
                        for parameter, master in pairs:
                            parameter.copy_(master.to(parameter.dtype))
        step()
        assert sync.phase is SyncPhase.READY
        assert all(
            torch.equal(parameter, master.to(parameter.dtype)) == (not missed_copy or rank != 0)
            for parameter, master in pairs
        )
    finally:
        patch.undo()
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize('missed_copy', [False, True])
def test_nonshared_v2_update_trusts_native_copyback_on_every_data_parallel_owner(
    tmp_path: Path, missed_copy: bool,
) -> None:
    spawn(_update_worker, args=((tmp_path / 'update-rendezvous').as_uri(), str(tmp_path), missed_copy),
          nprocs=2, join=True)
