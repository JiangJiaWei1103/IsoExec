"""L0: ``profile.gemm_census`` is snapshotted at tp 1/2/4 in ``fixtures/gemm_census.json``.

The census is the list of dense 2-D GEMM shapes the model runs through the batch-invariant matmul;
it is what decides which sites may take the cuBLASLt pinned provider. A shape that silently leaves
the census stops being bit-compared against the Triton kernel and starts running an unproven
provider, which no forward gate would notice. So the site list is pinned, and any change to how the
census is derived has to be re-recorded deliberately.
"""

import json
import os

import pytest

from isoexec.models.qwen3_5_9b.config import HF_9B
from isoexec.models.qwen3_5_35b_a3b import (
    import_hf,
    tiny_configs,
)
from isoexec.models.qwen3_5_35b_a3b.profile import (
    gemm_census,
)
from isoexec.models.qwen3_6_27b.config import HF_27B

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
TPS = (1, 2, 4)


def load(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return json.load(f)


def configs():
    tiny = tiny_configs()
    return {
        "qwen3_5_35b_a3b": import_hf(load("qwen3_5_35b_a3b_config.json")),
        "qwen3_5_9b": import_hf(HF_9B),
        "qwen3_6_27b": import_hf(HF_27B),
        "tiny_moe": tiny["tiny_moe"],
        "tiny_dense": tiny["tiny_dense"],
    }


def census_rows(cfg, tp: int) -> list[list]:
    """``gemm_census`` as JSON rows: ``[name, K, N, dtype, axis, calls]``."""
    return [
        [g.name, g.K, g.N, str(g.dtype).replace("torch.", ""), g.axis, g.calls] for g in gemm_census(cfg, tp=tp, etp=tp)
    ]


def snapshot() -> dict:
    return {name: {str(tp): census_rows(cfg, tp) for tp in TPS} for name, cfg in configs().items()}


@pytest.mark.parametrize("name", sorted(configs()))
def test_gemm_census_matches_snapshot(name):
    pinned = load("gemm_census.json")[name]
    got = {str(tp): census_rows(configs()[name], tp) for tp in TPS}
    assert got == pinned, "the cuBLASLt-eligible GEMM site list moved; re-record deliberately"


def test_every_site_has_a_positive_width():
    for name, per_tp in snapshot().items():
        for tp, rows in per_tp.items():
            assert rows, f"{name} at tp={tp} censuses no GEMM at all"
            assert all(K > 0 and N > 0 and calls > 0 for _, K, N, _, _, calls in rows), f"{name} tp={tp}"
