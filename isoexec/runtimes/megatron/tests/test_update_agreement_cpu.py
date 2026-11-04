"""Optimizer-update agreement resolves explicit execution owners; real Gloo groups, no CUDA."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from isoexec.runtimes.megatron.optimizer_copy import native_execution_groups, require_copy_agreement
from isoexec.schema import ShardError


def test_update_agreement_requires_explicit_ddp_execution_owners(tmp_path: Path) -> None:
    torch.distributed.init_process_group('gloo', init_method=(tmp_path / 'group').as_uri(), rank=0, world_size=1)
    try:
        world = torch.distributed.group.WORLD
        singleton = torch.distributed.new_group([0], backend='gloo')
        ddp = SimpleNamespace(tp_group=singleton, pp_group=singleton, dp_cp_group=world)
        assert world in native_execution_groups((ddp,))
        # Gradient-statistics groups do not establish execution coverage.
        with pytest.raises(ShardError, match='DDP.*owner'):
            native_execution_groups((SimpleNamespace(get_grad_stats_parallel_group=lambda: singleton),))
        with pytest.raises(ShardError, match='explicit execution-owner groups'):
            require_copy_agreement([])
    finally:
        torch.distributed.destroy_process_group()
