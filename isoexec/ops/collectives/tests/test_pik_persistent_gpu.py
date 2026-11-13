"""GPU qualification entry point; this candidate remains default off until it passes."""

import datetime
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def precompile_sm90():
    from isoexec.ops.collectives.tests.test_pik_bounded_fused_gpu import precompile_sm90 as compile_bounded
    # The comparison includes both the existing atomic and the new protocol.
    return compile_bounded() + compile_bounded(persistent=True)


def check_group(rank, world, group, *, short=False):
    from isoexec.ops.collectives.tests.test_pik_bounded_fused_gpu import check_group as check_bounded
    return check_bounded(rank, world, group, short=short, persistent=True)


def _worker(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=120))
    check_group(rank, world, dist.group.WORLD)
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="four SM90 GPUs required")
def test_persistent_tree_bits_read_completion_and_liveness():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(4, port), nprocs=4, join=True)
