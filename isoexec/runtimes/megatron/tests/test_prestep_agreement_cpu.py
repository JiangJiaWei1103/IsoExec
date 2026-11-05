"""Genuine TP2/PP2 V1 canonical validation; CPU native-owner collaborators, no CUDA step."""

from dataclasses import replace
from datetime import timedelta
import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.multiprocessing.spawn import spawn

from isoexec.runtimes.megatron import optimizer_sync
from isoexec.runtimes.megatron.shared_parameter_sync import install_parameter_sync
from isoexec.runtimes.megatron.tests._tied_owner import tied_owner
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import Axis


def _prestep_worker(rank: int, rendezvous: str, directory: str, mismatch: bool, operation: str) -> None:
    torch.distributed.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4,
                                         timeout=timedelta(seconds=6))
    patch = pytest.MonkeyPatch()
    root = Path(directory)
    try:
        timeout = timedelta(seconds=6)
        tp_groups = [torch.distributed.new_group(peers, backend='gloo', timeout=timeout) for peers in ([0, 1], [2, 3])]
        pp_groups = [torch.distributed.new_group(peers, backend='gloo', timeout=timeout) for peers in ([0, 2], [1, 3])]
        singletons = [torch.distributed.new_group([peer], backend='gloo', timeout=timeout) for peer in range(4)]
        pp, tp = rank // 2, rank % 2
        placement = replace(trivial_placement(), tp=Axis(2, tp, tp_groups[pp]), etp=Axis(2, tp, tp_groups[pp]),
                            pp=Axis(2, pp, pp_groups[tp]))
        groups = SimpleNamespace(tp=tp_groups[pp], pp=pp_groups[tp], dp_cp=singletons[rank])
        host = tied_owner(placement, groups)
        binding = host.parameter_sync
        assert binding is not None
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
        install_parameter_sync(host.parameter_sync, host, ddp, native)
        before = [master.detach().clone() for master in masters]
        entered, error = False, None
        try:
            if operation == 'after_step':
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
            elif operation == 'copyback':
                original_import = optimizer_sync.importlib.import_module
                patch.setattr(optimizer_sync.importlib, 'import_module', lambda name:
                              SimpleNamespace(ChainedOptimizer=type('UnusedCPUChain', (), {}))
                              if name == 'megatron.core.optimizer' else original_import(name))
                entered = True
                for master in masters:
                    master.grad = torch.ones_like(master)
                cpu.step()
                with torch.no_grad():
                    for parameter, master in zip(parameters, masters, strict=True):
                        if not (mismatch and rank == 0):  # One owner misses its model copy.
                            parameter.copy_(master.to(parameter.dtype))
                optimizer_sync.finish_optimizer_step(native, (ddp,))
        except Exception as caught:
            error = str(caught)
        report = dict(rank=rank, operation=operation, mismatch=mismatch, entered=entered,
                      master_changed=any(not torch.equal(old, new)
                      for old, new in zip(before, masters, strict=True)), error=error,
                      binding_ready=binding.ready)
        (root / f'report-{rank}.json').write_text(json.dumps(report))
        # Keep refused processes alive for the counterexample. This filesystem
        # wait is not a collective and does not decide whether a step may start.
        deadline = time.monotonic() + 15
        while len(list(root.glob('report-*.json'))) != 4 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        patch.undo()
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize('mismatch', [False, True])
def test_v1_canonical_tail_refusal_reaches_every_tp_peer(tmp_path: Path, mismatch: bool) -> None:
    spawn(_prestep_worker, args=((tmp_path / 'tail-rendezvous').as_uri(), str(tmp_path), mismatch, 'after_step'),
          nprocs=4, join=True)
    reports = [json.loads((tmp_path / f'report-{rank}.json').read_text()) for rank in range(4)]
    if mismatch:
        assert all(report['error'] is not None and 'execution-owner' in report['error']
                   and report['binding_ready'] is False for report in reports), reports
        assert all('replicas have different' in report['error'] for report in reports), reports
    else:
        assert all(report['error'] is None and report['binding_ready'] is True for report in reports), reports


@pytest.mark.parametrize('mismatch', [False, True])
def test_v1_missed_model_copy_refuses_on_every_owner(tmp_path: Path, mismatch: bool) -> None:
    spawn(_prestep_worker, args=((tmp_path / 'copyback-rendezvous').as_uri(), str(tmp_path), mismatch, 'copyback'),
          nprocs=4, join=True)
    reports = [json.loads((tmp_path / f'report-{rank}.json').read_text()) for rank in range(4)]
    assert all(report['entered'] and report['master_changed'] for report in reports), reports
    if mismatch:
        assert all('model-copy attestation failed' in report['error'] and report['binding_ready'] is False
                   for report in reports), reports
    else:
        assert all(report['error'] is None and report['binding_ready'] is True for report in reports), reports
