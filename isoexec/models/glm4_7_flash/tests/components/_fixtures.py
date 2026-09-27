"""GLM-4.7-Flash tiny and released checkpoint fixtures for composed/incumbent parity. Both
importers read the same HF data; shared helpers provide placement, packed batches, weight
mirroring and bit comparison.
"""

from __future__ import annotations

from isoexec.ops.table import OpTable

import json
import os

from isoexec.tests.incumbent.stack import Stack
from isoexec.models.glm4_7_flash.config import config_from_hf as incumbent_import
from isoexec.models.glm4_7_flash import Model
from isoexec.models.glm4_7_flash.component_config import import_hf
from isoexec.models.tests.test_glm4_7_flash_cpu import HF as TINY_GLM_HF
from isoexec.models.tests._ported_fixtures import (  # noqa: F401  (re-exported for the proof files)
    CU_SEQLENS,
    GROUP,
    bits,
    placement,
    sequence,
    set_both,
    token_ids,
)

# Use text-only positions and mirror synced buffers, including the router correction bias.
from isoexec.models.tests._ported_fixtures import mirror_weights_and_buffers as mirror_weights  # noqa: F401
from isoexec.nn import place
from isoexec.tests.incumbent.bindings import reference_table

#: The released GLM-4.7-Flash ``config.json``, committed beside these tests. See the module docstring.
REAL_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "glm4_7_flash_config.json")

# Select plain gamma for decoder norms; norms.mla already declares only rms.
PLAIN_RMS_OPS: tuple[str, ...] = ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final")
GLM_NORM_CONVENTIONS: dict[str, str] = {op: "rms" for op in PLAIN_RMS_OPS}


def tiny_hf() -> dict:
    """The incumbent suite's tiny GLM: 2 rows (1 dense, 1 MoE), 4 experts top-2, one shared."""
    return dict(TINY_GLM_HF)


def real_hf() -> dict:
    """The released GLM-4.7-Flash ``config.json``."""
    with open(REAL_CONFIG_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def configs(hf: dict):
    """``(this folder's config, the incumbent's ModelConfig)`` from one HF dict."""
    return import_hf(hf), incumbent_import(hf)


def incumbent(hf: dict, *, device: str = "cpu") -> Stack:
    """Build the independent incumbent stack using the reference table with explicit plain-gamma
    norm conventions.
    """
    return Stack(incumbent_import(hf), reference_table(conventions=GLM_NORM_CONVENTIONS), device=device)


def component(hf: dict, *, device: str = "cpu", tp: int = 1, side: str = "trainer") -> Model:
    """Build and place the composed model through the public placement walk, without injecting test
    callables.
    """
    model = Model(import_hf(hf), device=device)
    place(model, placement(tp, side=side), op_table=OpTable(mode="reference"))  # isoexec.nn.place: the tier's own walk, not a fixture's
    return model
