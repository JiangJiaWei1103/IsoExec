"""CPU proofs for the cuBLASLt probe budget: the accounting, not the arithmetic.

``_probe_bytes`` decides which census shapes ever get measured against the Triton reference, so an
under-counting bound silently refuses a site (this is what kept ``lm_head`` -- the ONE uncovered
site on the 9B, worth +3.97 ms per forward -- on Triton at TP=1: 645 MiB priced for a probe whose
measured peak is 3163 MiB, 4.9x low) and an over-counting one refuses sites that would fit. It is a
pure function of ``(K, N)``, so it is checkable without a GPU; the measured-peak half of the claim
lives in ``mm_cublaslt_battery_gpu.py::gate_probe_budget``.
"""

from __future__ import annotations

import pytest

from isoexec.ops.mm import mm_cublaslt as MC

# (label, K, N) -- the census shapes of both models at the parallelisms the recipes run.
CENSUS_SHAPES = [
    ("qwen35_9b lm_head @ TP=1", 4096, 248320),
    ("qwen35_35b lm_head @ TP=1", 2048, 248320),
    ("qwen35_9b lm_head @ TP=2", 4096, 124160),
    ("qwen35_9b lm_head @ TP=8", 4096, 31040),
    ("qwen35_35b lm_head @ TP=8", 2048, 31040),
    ("qwen35_9b mlp.fc1 @ TP=1", 4096, 24576),
    ("qwen35_9b gdn.in_proj_qkvzba @ TP=1", 4096, 12352),
    ("qwen35_9b attn.qkv @ TP=1", 4096, 10240),
]


@pytest.mark.parametrize("label,K,N", CENSUS_SHAPES, ids=[c[0] for c in CENSUS_SHAPES])
def test_probe_budget_admits_every_census_shape_of_both_models(label, K, N):
    assert MC._probe_bytes(K, N) <= MC._PROBE_BUDGET_BYTES, (
        f"{label} ({K},{N}) would be dropped before it is ever measured against Triton: "
        f"{MC._probe_bytes(K, N) / (1 << 20):.0f} MiB > the "
        f"{MC._PROBE_BUDGET_BYTES / (1 << 20):.0f} MiB budget"
    )


def test_probe_bytes_counts_the_weight_that_dominates_a_vocabulary_wide_head():
    # The [N, K] operand is the largest single allocation of the probe at a head shape, and leaving
    # it out is how an outputs-only bound priced (4096, 248320) at 645 MiB against a measured peak
    # of 3163 MiB -- 4.9x low, and enough to drop the shape before it was ever measured.
    K, N = 4096, 248320
    weight_bytes = 2 * K * N
    assert MC._probe_bytes(K, N) > weight_bytes
    # ...and it must scale with K, which an outputs-only bound does not do.
    assert MC._probe_bytes(2 * K, N) > MC._probe_bytes(K, N) + weight_bytes


def test_probe_bytes_is_monotone_in_both_dimensions():
    base = MC._probe_bytes(4096, 31040)
    assert MC._probe_bytes(8192, 31040) > base
    assert MC._probe_bytes(4096, 62080) > base


def test_trainer_probe_m_never_leaves_the_trainer_bucket():
    # The provider pins a different algo per M bucket, so the bit-equality compare has to run at a
    # trainer-bucket M; that floor is why a wide head cannot be made cheap by shrinking M.
    for N in (1024, 10240, 24576, 31040, 124160, 248320):
        assert MC._trainer_probe_m(N) >= 1024


def test_admission_driver_calls_do_not_count_as_forward_engagement():
    import torch

    class Driver:
        def mm(self, a, w, out):
            out.zero_()

    a = torch.zeros((2, 4), dtype=torch.bfloat16, device="cpu")
    w = torch.zeros((3, 4), dtype=torch.bfloat16, device="cpu")
    before = MC.cublaslt_census()
    result = MC._call(Driver(), a, w.t())
    assert result.shape == (2, 3)
    assert MC.cublaslt_census() == before


def test_extension_cache_isolates_checkouts_and_source_revisions(tmp_path, monkeypatch):
    monkeypatch.setenv("ISOEXEC_MM_CUBLASLT_CACHE", str(tmp_path / "cache"))
    trees = [tmp_path / name for name in ("checkout_a", "checkout_b")]
    for tree in trees:
        (tree / "csrc").mkdir(parents=True)
        (tree / "csrc" / "cublaslt_pinned.cpp").write_bytes(b"same kernel source")
    monkeypatch.setattr(MC, "_HERE", trees[0])
    original = MC._build_dir()
    assert MC._build_dir() == original
    monkeypatch.setattr(MC, "_HERE", trees[1])
    assert MC._build_dir() != original
    monkeypatch.setattr(MC, "_HERE", trees[0])
    (trees[0] / "csrc" / "cublaslt_pinned.cpp").write_bytes(b"changed kernel source")
    assert MC._build_dir() != original
