"""Real Gloo agreement for V1 residency transfers on genuine tied stages; no native allocator/GPU proof."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.multiprocessing.spawn import spawn

from isoexec.runtimes.megatron.shared_parameter_sync import install_parameter_sync
from isoexec.runtimes.megatron.optimizer_sync import native_residency
from isoexec.runtimes.megatron.tests._tied_owner import tied_owner
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import Axis, ShardError


def _residency_worker(rank: int, rendezvous: str, fault: str) -> None:
    torch.distributed.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2,
                                         timeout=timedelta(seconds=8))
    try:
        world = torch.distributed.group.WORLD
        singleton = [torch.distributed.new_group([peer], backend='gloo') for peer in range(2)][rank]
        placement = replace(trivial_placement(), pp=Axis(2, rank, world))
        host = tied_owner(placement, SimpleNamespace(pp=world))
        binding = host.parameter_sync
        assert binding is not None
        gradient = torch.arange(8.0)
        buffer = SimpleNamespace(grad_data=gradient)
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
        bucket = SimpleNamespace(ddp_config=config, data_parallel_group=singleton)
        ddp = SimpleNamespace(module=host, buffers=[buffer], expert_parallel_buffers=[], ddp_config=config,
                              force_all_reduce=False, param_to_bucket_group={parameter: bucket for parameter in parameters},
                              tp_group=singleton, pp_group=world, dp_cp_group=singleton)
        optimizer = SimpleNamespace(optimizer=torch.optim.SGD(masters, lr=0.01),
                                    config=SimpleNamespace(optimizer='sgd', clip_grad=0.0))
        install_parameter_sync(host.parameter_sync, host, ddp, optimizer)
        if fault == 'gradient':
            with native_residency((ddp,), optimizer, loading=False, move_model=False, move_optimizer=True):
                gradient.untyped_storage().resize_(0)
            with pytest.raises(ShardError, match='execution-owner'):
                with native_residency((ddp,), optimizer, loading=True, move_model=False, move_optimizer=True):
                    if rank != 0:  # Only one owner restores its gradient buffer.
                        gradient.untyped_storage().resize_(8 * gradient.element_size())
                        gradient.zero_()
        elif fault == 'transfer':
            with pytest.raises(ShardError, match='execution-owner'):
                with native_residency((ddp,), optimizer, loading=True, move_model=True, move_optimizer=False):
                    if rank == 0:
                        raise ValueError('rank-local native transfer refusal')
        else:
            with native_residency((ddp,), optimizer, loading=True, move_model=True, move_optimizer=False):
                pass
            assert binding.ready
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize('fault', ['none', 'transfer', 'gradient'])
def test_residency_local_failure_reaches_every_real_pipeline_peer(tmp_path: Path, fault: str) -> None:
    spawn(_residency_worker, args=((tmp_path / 'residency-rendezvous').as_uri(), fault), nprocs=2, join=True)
