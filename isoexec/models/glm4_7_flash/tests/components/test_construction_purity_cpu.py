"""PROOF 4 (L0, CPU): building this model on meta imports no kernel, initializes no CUDA, and
triggers no arch selection.

The driver, and why the proof exists at all, is :mod:`isoexec.models.tests._ported_purity`.

THIS FOLDER'S OWN REASON FOR THE PROOF
======================================

The other ported folders compose components the tier already ships, so their construction purity is
mostly the tier's. This one writes a component of its own (``mla.py``), and a component is exactly
the kind of file that acquires a module-scope kernel import by accident -- a rope table, a core, a
dtype helper reached through a package that pulls a dispatch table with it. Both probes below
therefore run against the REAL 47-row model, whose every row holds that mixer.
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

from . import _fixtures as F

BUILD_PROBE = build_probe(
    f"""
from isoexec.models.glm4_7_flash import Model
from isoexec.models.glm4_7_flash.component_config import import_hf

cfg = import_hf(json.load(open({F.REAL_CONFIG_PATH!r})))
model = Model(cfg)                                   # device="meta" by default

assert cfg.num_layers == 47 and cfg.hidden == 2048 and cfg.num_experts == 64, cfg
assert cfg.rope_style == "interleaved" and cfg.declared_mtp_depth == 1, cfg
assert sum(1 for _ in model.parameters()) == 9445, sum(1 for _ in model.parameters())
assert sum(1 for _ in model.buffers()) == 46, sum(1 for _ in model.buffers())
assert not hasattr(model, "mtp")                     # GLM excludes the MTP head at import
"""
)

#: Including ``mla.py``, which is imported by ``__init__`` and by ``weights.py``.
IMPORT_PROBE = import_probe("isoexec.models.glm4_7_flash")

PLACEMENT_PROBE = placement_probe(
    f"""
import json
from isoexec.models.glm4_7_flash import Model
from isoexec.models.glm4_7_flash.component_config import import_hf

# Placing 47 rows on meta costs nothing and makes the contrast the shipped model's.
model = Model(import_hf(json.load(open({F.REAL_CONFIG_PATH!r}))))
"""
)

#: 3 + 47 x 5: 47 rows x (the block, its two norms, its mixer, its MLP), plus the embedding, the
#: final norm and the head. GLM holds no MTP row, so -- unlike Qwen3.5 -- there is no unexecuted
#: subtree for the walk to skip and the placed count is every component in the tree.
PLACEMENT_EXPECT = ("BEFORE:False", "AFTER:True", "PLACED:238")
