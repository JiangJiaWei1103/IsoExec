"""Bare native eval ownership with real Gloo; no accelerator allocator proof."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.multiprocessing.spawn import spawn

from isoexec.model.v2.sync_state import StageSynchronization, SyncPhase
from isoexec.runtimes.megatron import v2
from isoexec.runtimes.megatron.checkpoint import HostTopology
from isoexec.runtimes.megatron.optimizer_copy import native_execution_groups
from isoexec.runtimes.megatron.optimizer_sync import native_residency
from isoexec.runtimes.megatron.tests.test_v2_cpu import _abi, _carrier, _run, _runtimes
from isoexec.schema import Axis, ShardError, make_sequence_context


def _v1_host(groups, placement):
    from isoexec.models.qwen3_5_35b_a3b import Model
    from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf as components
    from isoexec.models.qwen3_5_35b_a3b.config import TINY_DENSE_HF, import_hf as carrier
    from isoexec.ops.table import OpTable
    from isoexec.nn.inspect import inventory
    from isoexec.runtimes.megatron import host
    from isoexec.runtimes.parallel import shard_component

    model = Model(components(TINY_DENSE_HF))
    shard_component(model, placement, device='cpu', op_table=OpTable(mode='reference'))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.015625)
    config = carrier(TINY_DENSE_HF)
    topo = HostTopology.from_placement(placement)
    result = host.IsoExecModel(host.make_transformer_config(config, topo), model,
                              surface=host.stage_surface(model, cfg=config, inventory=inventory(model)),
                              topo=topo, pg_collection=groups,
                              pre_process=True, post_process=True)
    result.eval()
    ids = torch.tensor([1, 3, 17, 23], dtype=torch.int64)
    seq = make_sequence_context(cu_seqlens=torch.tensor([0, 4], dtype=torch.int32),
                                max_q=4, max_kv=4, positions=torch.arange(4), input_ids=ids)
    def forward():
        with torch.no_grad():
            return result(ids.unsqueeze(0), packed_seq_params=SimpleNamespace(qkv_format='thd',
                          cu_seqlens_q_padded=seq.cu_seqlens)).detach().clone()
    return result, forward


def _reference_worker(rank: int, world: int, rendezvous: str, directory: str, version: int) -> None:
    torch.distributed.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=world,
                                         timeout=timedelta(seconds=10))
    patch = pytest.MonkeyPatch()
    try:
        singleton = [torch.distributed.new_group([peer], backend='gloo') for peer in range(world)]
        groups = SimpleNamespace(tp=singleton[rank], pp=singleton[rank], dp_cp=torch.distributed.group.WORLD)
        from isoexec.runtimes.parallel import trivial_placement
        placement = replace(trivial_placement(), dp=Axis(world, rank, torch.distributed.group.WORLD))
        sync = None
        if version == 2:
            _abi(patch)  # Only unavailable native model ABI leaves are CPU analogues.
            local = Path(directory) / str(rank)
            local.mkdir()
            (runtime,), inputs, _checkpoint = _runtimes(local, pp=1, training=False)
            runtime.prepared.placement = placement
            model = v2.build_host(runtime, _carrier(1), topo=HostTopology.from_placement(placement), pg_collection=groups)
            model.eval()
            sync = StageSynchronization(runtime, 'bare-eval-residency', training_validator=model.require_training_resources)
            runtime.install_synchronization(sync)
            def forward():
                with torch.no_grad():
                    return _run((model,), inputs).detach().clone()
        else:
            model, forward = _v1_host(groups, placement)
        assert not any(hasattr(model, field) for field in ('tp_group', 'pp_group', 'dp_cp_group'))
        with pytest.raises(ShardError, match='DDP'):
            native_execution_groups((model,))  # Optimizer callers cannot treat bare eval as DDP.
        assert torch.distributed.group.WORLD in native_execution_groups((model,), allow_bare_hosts=True)
        expected = forward()
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        entered = False
        with native_residency((model,), None, loading=True, move_model=True, move_optimizer=False):
            entered = True  # Valid bare reference reaches the existing native transfer body.
            if sync is not None:
                assert sync.phase is SyncPhase.UPDATING
        assert entered and (sync is None or sync.phase is SyncPhase.READY)
        assert torch.equal(forward(), expected) and bool(torch.isfinite(expected).all()) and bool(expected.abs().sum() > 0)
        assert all(torch.equal(parameter, before[name]) for name, parameter in model.named_parameters())
        original = groups.tp
        groups.tp = None
        entered = False
        with pytest.raises(ShardError, match='bare host pg_collection.*tp'):
            with native_residency((model,), None, loading=True, move_model=True, move_optimizer=False):
                entered = True
        assert not entered and (sync is None or sync.phase is SyncPhase.READY)
        groups.tp = original
        if world > 1:
            groups.tp = singleton[(rank + 1) % world]
            with pytest.raises(ShardError, match='membership'):
                with native_residency((model,), None, loading=True, move_model=True, move_optimizer=False):
                    pytest.fail('A nonmember owner must refuse before transfer')
            groups.tp = original
        assert torch.equal(forward(), expected)
    finally:
        patch.undo()
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize('world', [1, 2])
@pytest.mark.parametrize('version', [1, 2])
def test_bare_eval_owner_uses_native_groups_before_reference_transfer(tmp_path: Path, world: int, version: int) -> None:
    if version == 1:
        pytest.importorskip('isoexec.runtimes.megatron.host')
    spawn(_reference_worker, args=(world, (tmp_path / 'reference-rendezvous').as_uri(), str(tmp_path), version),
          nprocs=world, join=True)
