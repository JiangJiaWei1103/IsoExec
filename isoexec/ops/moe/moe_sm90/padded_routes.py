"""Stable integer expert grouping for bounded padded engine inputs."""

import torch
import triton
import triton.language as tl

from isoexec.ops.moe.engine_dispatch import launch_prefix

from . import ops


@triton.jit(do_not_specialize=["P"])
def _counts(IDS, COUNTS, P: tl.int32, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    expert = tl.program_id(0)
    row = tl.arange(0, BLOCK)
    ids = tl.load(IDS + row * STRIDE, row < P, other=-1)
    count = tl.sum(((row < P) & (ids == expert)).to(tl.int32), 0)
    tl.store(COUNTS + expert, count)


@triton.jit(do_not_specialize=["P", "E"])
def _permutation(IDS, OFFSETS, PERM, P: tl.int32, E: tl.int32,
                 STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    expert = tl.program_id(0)
    row = tl.arange(0, BLOCK)
    ids = tl.load(IDS + row * STRIDE, row < P, other=-1)
    owned = (row < P) & (ids == expert)
    within = tl.cumsum(owned.to(tl.int32)) - 1
    start = tl.load(OFFSETS + expert)
    tl.store(PERM + start + within, row.to(tl.int64), owned)
    if expert == 0:
        padding = (row < P) & (ids < 0)
        within_padding = tl.cumsum(padding.to(tl.int32)) - 1
        end = tl.load(OFFSETS + E)
        tl.store(PERM + end + within_padding, row.to(tl.int64), padding)


def make_plan(ids, experts, *, tile_rows=0):
    """Match stable argsort of nonnegative expert IDs, then all negative padding.

    Engine dispatch supplies IDs in [-1, experts). Both kernels are integer-only;
    offsets and tile counts keep the existing CUB plan and its device assertions.
    Every permutation entry, including the stable padding suffix, is written.
    """
    rows = ids.numel()
    counts = torch.empty(experts, device=ids.device, dtype=torch.int32)
    permutation = torch.empty(rows, device=ids.device, dtype=torch.int64)
    block = triton.next_power_of_2(rows)
    options = {"num_warps": 16 if block > 8192 else 4}
    launch_prefix(_counts, (experts,), ids, counts, rows, ids.stride(0), block, **options)
    plan = ops.make_plan_from_counts(counts, rows, tile_rows=tile_rows)
    launch_prefix(_permutation, (experts,), ids, plan.offsets, permutation, rows, experts,
                   ids.stride(0), block, **options)
    return plan, permutation
