"""L1 (GPU): the COLUMN-SLICE exactness decision 1 rests on.

The trainer branch of decision 1 splits a kv projection's output columns into ``tp`` equal blocks,
each rank computes ``mm_trainer(x, W[a:b])``, and ``Attention.kv_gather`` concatenates the blocks
back. That reassembly is only bitwise correct if

    mm_trainer(x, W[a:b]) == mm_trainer(x, W)[:, a:b]

exactly -- i.e. the GEMM's K-reduction does not depend on N. It should not: the batch-invariant
kernel fixes its K schedule per (K, dtype) and tiles the output, so a column's value is decided by
the K loop alone. But "should not" is the same sentence that has been wrong twice in this tree, and
the failure mode is a kv head that is silently a few ULPs off on a trainer at TP=4 and nowhere else,
which no forward gate compares (they all run whole heads).

The shapes are the ones the shipped configurations actually produce, per rank:
``(K, N_local)`` for the tiny MoE at TP=2/4, the h8 tiny at TP=8 and the 9B/35B at TP=8.

This is deliberately NOT an extension of ``ops/mm/gemm_census``: the census is frozen and describes
what the MODEL calls. This is a property of the kernel, proven where kernel properties are proven.
"""

from __future__ import annotations

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

#: ``(K, N_full, tp)`` -- the full projection width and the TP degree that slices it.
CASES = (
    (256, 128, 2),  # tiny MoE, k/v: 2 kv heads x 64, TP=2 -> 64 cols per rank
    (256, 128, 4),  # tiny MoE at TP=4 -> 32 cols per rank (a FRACTION of a head)
    (256, 512, 8),  # h8 tiny value projection at TP=8 -> 64
    (4096, 1024, 8),  # 9B k/v: 4 kv heads x 256, TP=8 -> 128
    (2048, 512, 8),  # a narrower 9B-shaped block
)


@pytest.fixture(scope="module")
def installed():
    ckpt = os.environ.get("ISOEXEC_ORACLE_ROOT", "/mnt/local_store/isoexec-fixtures") + "/tiny_qwen35_moe"
    if not os.path.isdir(ckpt):
        pytest.skip(f"needs the tiny oracle checkpoint at {ckpt}")
    from isoexec.runtimes.eager.host import (
        install_trainer_kernels,
    )

    return install_trainer_kernels(ckpt)


@pytest.mark.parametrize("K,N,tp", CASES)
def test_column_slice_is_exact(installed, K, N, tp):
    """Every rank's block of ``mm(x, W_full)`` equals its own ``mm(x, W_block)``, bit for bit."""
    from isoexec.runtimes.eager.host import mm_trainer

    del installed
    g = torch.Generator(device="cuda").manual_seed(20260907 + K + N + tp)
    for T in (1, 37, 230, 1024):
        x = (torch.randn(T, K, generator=g, device="cuda", dtype=torch.float32) * 0.05).to(torch.bfloat16)
        w = (torch.randn(N, K, generator=g, device="cuda", dtype=torch.float32) * 0.05).to(torch.bfloat16)
        full = mm_trainer(x, w)
        per = N // tp
        for r in range(tp):
            block = mm_trainer(x, w[r * per : (r + 1) * per].contiguous())
            want = full[:, r * per : (r + 1) * per]
            assert torch.equal(block.view(torch.int16), want.contiguous().view(torch.int16)), (
                f"K={K} N={N} tp={tp} T={T} rank={r}: the column block of the full GEMM is not the "
                f"GEMM of the column block -- max |d| "
                f"{float((block.float() - want.float()).abs().max())}"
            )


def test_the_provider_actually_used_is_reported(installed, capsys):
    """Which kernel served these shapes, in the report, so a green run says WHAT it proved.

    A shape outside the pinned cuBLASLt census falls through to the vendored Triton
    ``matmul_persistent``; both are exact in N by construction (the admission rule in
    ``ops/mm/mm_cublaslt.py`` requires non-split-K), and this records which one ran."""
    from isoexec.ops.mm import mm_cublaslt

    served = mm_cublaslt.cublaslt_census()
    assert installed  # the installs ran
    print(f"[mm-column-slice] cuBLASLt served counts: {served}")
