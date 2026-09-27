"""Subprocess checks that MiMo-7B meta construction imports no kernels, initializes no CUDA and
performs no architecture selection. Placement is checked separately through the shared purity
driver.
"""

from __future__ import annotations

from isoexec.models.tests._ported_purity import (  # noqa: F401  (the cases this folder owes)
    build_probe,
    import_probe,
    test_arch_selection_happens_at_placement_and_not_before,
    test_building_the_real_model_on_meta_is_pure,
    test_importing_the_package_constructs_nothing_and_touches_no_device,
)

from isoexec.models.mimo_7b.tests.components import _fixtures as F

BUILD_PROBE = build_probe(
    f"""
from isoexec.models.mimo_7b import Model
from isoexec.models.mimo_7b.component_config import import_hf

cfg = import_hf(json.load(open({F.REAL_CONFIG_PATH!r})))
model = Model(cfg)                                   # device="meta" by default

assert cfg.num_layers == 36 and cfg.hidden == 4096 and cfg.declared_mtp_depth == 1, cfg
assert sum(1 for _ in model.parameters()) == 435, sum(1 for _ in model.parameters())
assert not hasattr(model, "mtp")                     # MiMo excludes the MTP head at import
"""
)

IMPORT_PROBE = import_probe("isoexec.models.mimo_7b")

#: Placed through this folder's own ``_fixtures.component``, so the count is of components carrying
#: a site rather than of slots the walk returned.
PLACEMENT_PROBE = """
import sys
from isoexec.models.mimo_7b.tests.components import _fixtures as F

model = F.component(F.tiny_hf(), device="meta")
print("AFTER:" + str("isoexec.core.arch" in sys.modules))
print("PLACED:" + str(sum(1 for c in model.modules() if getattr(c, "site", None) is not None)))
"""

# 3 + 2 * 5 placed components; MiMo holds no MTP subtree.
PLACEMENT_EXPECT = ("AFTER:True", "PLACED:13")
