"""Launch the unchanged vendored GEMM with explicit geometry and memoized Triton binding."""

import os
from functools import cache

import torch

from isoexec.ops.collectives.pik_bootstrap import ensure_pik
from isoexec.ops.mm import mm_batch_invariant as V

ensure_pik()
from pik.fastlaunch import launch  # noqa: E402


@cache
def _sms(pid, index, reader):
    return reader(index)


def run(a, b, cfg, bias=None):
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    assert a.dtype == b.dtype, "Incompatible dtypes"
    assert bias is None or bias.dim() == 1, "Currently assuming bias is 1D, let Horace know if you run into this"
    m, k = a.shape
    n = b.shape[1]
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    sms = _sms(os.getpid(), a.device.index, V.num_compute_units)
    grid = (min(sms, ((m + cfg["BLOCK_SIZE_M"] - 1) // cfg["BLOCK_SIZE_M"])
                * ((n + cfg["BLOCK_SIZE_N"] - 1) // cfg["BLOCK_SIZE_N"])),)
    launch(V.matmul_kernel_persistent, grid, a, b, c, bias, m, n, k,
           a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
           _specialized_indices=(4,),
           NUM_SMS=sms, A_LARGE=a.numel() > 2**31, B_LARGE=b.numel() > 2**31,
           C_LARGE=c.numel() > 2**31, HAS_BIAS=bias is not None, **cfg)
    return c
