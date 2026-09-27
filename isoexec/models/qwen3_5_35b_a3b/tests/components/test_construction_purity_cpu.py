"""PROOF 4 (L0, CPU): building this model on meta imports no kernel, initializes no CUDA, and
triggers no arch selection.

The driver, and why the proof exists at all, is
:mod:`isoexec.models.tests._ported_purity`. This file is the probes it runs against the 35B-A3B.
"""

from __future__ import annotations

from isoexec.models.tests._ported_purity import (  # noqa: F401  (the cases this folder owes)
    build_probe,
    placement_probe,
    test_arch_selection_happens_at_placement_and_not_before,
    test_building_the_real_model_on_meta_is_pure,
)

from . import _fixtures as F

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

#: 4 decoder rows x (the block, its two norms, its mixer, its MLP), plus the embedding, the final
#: norm and the head. The MTP row is the one subtree the walk skips ON PURPOSE:
#: ``_MtpRow.unexecuted_subtree`` says nothing under it runs, so its five components are never
#: placed (they ARE still in the inventory; see PROOF 1).
PLACEMENT_EXPECT = ("BEFORE:False", "AFTER:True", "PLACED:23")
