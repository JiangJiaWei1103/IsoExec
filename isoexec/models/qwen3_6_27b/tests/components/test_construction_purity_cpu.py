"""PROOF 4 (L0, CPU): building this model on meta imports no kernel, initializes no CUDA, and
triggers no arch selection.

The driver, and why the proof exists at all, is :mod:`isoexec.models.tests._ported_purity`.

A Tier-0 folder still owes this proof, and for a reason that is its own: purity is a property of
the IMPORT GRAPH, and this folder adds an edge the base folder does not have -- a package that
imports the family package and a ``config.json`` sized dict. The probes below therefore enter
through THIS package's names, so an entry point that reached for a kernel on the way to
re-exporting ``Model`` would be caught here and nowhere else.

The build probe also asserts the gate, because the 27B's one delta is a value that has to survive
the trip from a committed dict through an importer this folder does not own -- and because a probe
that only counted parameters would pass on a 27B that had silently become a 9B-with-more-rows.
"""

from __future__ import annotations

from isoexec.models.tests._ported_purity import (  # noqa: F401  (the cases this folder owes)
    build_probe,
    import_probe,
    placement_probe,
    test_arch_selection_happens_at_placement_and_not_before,
    test_building_the_real_model_on_meta_is_pure,
    test_importing_the_package_constructs_nothing_and_touches_no_device,
)

BUILD_PROBE = build_probe(
    """
from isoexec.models.qwen3_6_27b import Model
from isoexec.models.qwen3_6_27b.component_config import config

cfg = config()                                       # the committed config.json, imported
model = Model(cfg)                                   # device="meta" by default

assert cfg.num_layers == 64 and cfg.hidden == 5120 and not cfg.is_moe, cfg
assert cfg.intermediate == 17408 and cfg.mtp_depth == 1, cfg
assert cfg.out_gate == "swish", cfg              # the delta, read from the committed config.json
assert sum(1 for _ in model.parameters()) == 979, sum(1 for _ in model.parameters())
"""
)

IMPORT_PROBE = import_probe("isoexec.models.qwen3_6_27b")

PLACEMENT_PROBE = placement_probe(
    """
from isoexec.models.qwen3_6_27b import Model
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf
from isoexec.models.qwen3_5_35b_a3b.config import TINY_DENSE_HF

model = Model(import_hf(TINY_DENSE_HF))
"""
)

#: 4 decoder rows x (the block, its two norms, its mixer, its MLP), plus the embedding, the final
#: norm and the head. The MTP row is the one subtree the walk skips ON PURPOSE --
#: ``_MtpRow.unexecuted_subtree`` says nothing under it runs -- so its five components are never
#: placed, and they ARE still in the inventory (PROOF 1).
PLACEMENT_EXPECT = ("BEFORE:False", "AFTER:True", "PLACED:23")
