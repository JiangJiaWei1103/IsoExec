"""NCCL + real tree-kernel regression for bf16 reduce-scatter transport.

Run with ``python -m torch.distributed.run --standalone --nproc_per_node=4
isoexec/ops/collectives/tests/rs_bf16_wire_gpu.py``. Compares integer views of
all outputs against the previous fp32-wire expression, including signed zeros,
large exponent differences and cancellation. No model or checkpoint is needed.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

from isoexec.ops.collectives.pik.allreduce import _tree_reduce, tree_reduce_scatter


def reference(partial, root_dtype):
    world = dist.get_world_size()
    widened = partial.float().contiguous()
    chunk = widened.numel() // world
    received = torch.empty((world, chunk), device=partial.device, dtype=torch.float32)
    dist.all_to_all_single(received.view(-1), widened.view(-1))
    root = torch.empty(chunk, device=partial.device, dtype=torch.float32)
    _tree_reduce(received, root)
    return root.to(root_dtype).view(partial.shape[0] // world, *partial.shape[1:])


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    checks = 0
    for rows in (256, 4096, 8192, 16384):
        for wire in (torch.bfloat16, torch.float32):
            torch.manual_seed(1729 + rank)
            x = (torch.randn(rows, 2048, device="cuda") * torch.exp(torch.randn(rows, 2048, device="cuda") * 4)).to(
                wire
            )
            x[:, 0] = -0.0
            x[:, 1] = (1 if rank % 2 == 0 else -1) * 2**20
            for dtype in (torch.bfloat16, torch.float32) if wire == torch.bfloat16 else (torch.float32,):
                want = reference(x, dtype)
                got = tree_reduce_scatter(x, root_dtype=dtype)
                bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
                ok = torch.tensor(int(torch.equal(got.view(bits), want.view(bits))), device="cuda")
                dist.all_reduce(ok, op=dist.ReduceOp.MIN)
                assert ok.item(), (rows, wire, dtype)
                checks += 1
    if rank == 0:
        print(f"PASS: {checks} shapes/dtypes, {dist.get_world_size()} ranks, exact integer views", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
