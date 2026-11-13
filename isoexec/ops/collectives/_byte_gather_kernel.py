"""Integer peer loads and stores for rank-ordered gather outputs."""

import torch
import triton
import triton.language as tl

from isoexec.ops.collectives.pik_bootstrap import ensure_pik

ensure_pik()
from pik.fastlaunch import launch_runtime


@triton.jit
def _peer(P0, P1, P2, P3, P4, P5, P6, P7, rank, WORLD: tl.constexpr):
    peer = tl.where(rank == 0, P0, P1)
    if WORLD > 2:
        peer = tl.where(rank == 2, P2, tl.where(rank == 3, P3, peer))
    if WORLD > 4:
        peer = tl.where(rank == 4, P4, tl.where(rank == 5, P5, peer))
        peer = tl.where(rank == 6, P6, tl.where(rank == 7, P7, peer))
    return peer


@triton.jit(do_not_specialize=["ROWS"])
def _columns(P0, P1, P2, P3, P4, P5, P6, P7, OUT, ROWS: tl.int32,
             N: tl.constexpr, WORLD: tl.constexpr, LO: tl.constexpr, HI: tl.constexpr,
             WIDEN: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    width = (HI - LO) * N
    row, column = i // width, i % width
    rank, local_column = LO + column // N, column % N
    peer = _peer(P0, P1, P2, P3, P4, P5, P6, P7, rank, WORLD)
    words = tl.load(peer + row.to(tl.int64) * N + local_column, row < ROWS, other=0)
    if WIDEN:
        words = words.to(tl.bfloat16, bitcast=True).to(tl.float32).to(tl.int32, bitcast=True)
    tl.store(OUT + i, words, row < ROWS)


@triton.jit(do_not_specialize=["ROWS"])
def _owners(P0, P1, P2, P3, P4, P5, P6, P7, OWNER, OUT, ROWS: tl.int32,
            H: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, column = i // H, i % H
    rank = tl.load(OWNER + row, row < ROWS, other=0)
    rank = tl.where(rank < 0, rank + WORLD, rank)
    peer = _peer(P0, P1, P2, P3, P4, P5, P6, P7, rank, WORLD)
    words = tl.load(peer + row.to(tl.int64) * H + column, row < ROWS, other=0)
    tl.store(OUT + i, words, row < ROWS)


def gather(x, peers, world, lo, hi, owner, out_dtype):
    rows, width = x.shape
    output_width = width if owner is not None else (hi-lo)*width
    out = torch.empty((rows, output_width), device=x.device, dtype=out_dtype)
    grid = (triton.cdiv(out.numel(), 1024),)
    words_dtype = torch.int16 if out.element_size() == 2 else torch.int32
    if owner is not None:
        launch_runtime(_owners, grid, *peers, owner, out.view(words_dtype), rows,
                       width, world, 1024, num_warps=4)
    else:
        launch_runtime(_columns, grid, *peers, out.view(words_dtype), rows, width, world, lo, hi,
                       out_dtype != x.dtype, 1024, num_warps=4)
    return out
