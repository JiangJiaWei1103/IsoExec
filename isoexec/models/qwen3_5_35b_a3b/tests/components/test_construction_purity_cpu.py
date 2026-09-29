"""Subprocess checks that Qwen3.5-35B-A3B meta construction imports no kernels, initializes no CUDA
and performs no architecture selection. Placement is checked separately through the shared
purity driver.
"""

from __future__ import annotations

from isoexec.models.tests._ported_purity import (  # noqa: F401  (the cases this folder owes)
    build_probe,
    placement_probe,
    test_arch_selection_happens_at_placement_and_not_before,
    test_building_the_real_model_on_meta_is_pure,
)

from isoexec.models.qwen3_5_35b_a3b.tests.components import _fixtures as F

BUILD_PROBE = build_probe(
    f"""
from isoexec.models.qwen3_5_35b_a3b import Model
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf

cfg = import_hf(json.load(open({F.REAL_CONFIG_PATH!r})))
model = Model(cfg)                                   # device="meta" by default

assert cfg.num_layers == 40 and cfg.num_experts == 256, cfg
assert sum(1 for _ in model.parameters()) == 32189, sum(1 for _ in model.parameters())
"""
)

PLACEMENT_PROBE = placement_probe(
    """
from isoexec.models.qwen3_5_35b_a3b import Model
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF

model = Model(import_hf(TINY_MOE_HF))
"""
)

# 3 + 4 * 5 placed components; held MTP components are skipped by execution walks.
PLACEMENT_EXPECT = ("BEFORE:False", "AFTER:True", "PLACED:23")
