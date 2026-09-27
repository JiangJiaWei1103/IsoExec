"""Qwen3.5-35B-A3B tiny and released checkpoint fixtures for composed/incumbent parity. Both
importers read the same HF data; shared helpers provide placement, packed batches, weight
mirroring and bit comparison.
"""

from __future__ import annotations

from isoexec.ops.table import OpTable

import json
import os

from isoexec.tests.incumbent.bindings import reference_table
from isoexec.tests.incumbent.stack import Stack
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.models.qwen3_5_35b_a3b.config import import_hf as incumbent_import
from isoexec.models.qwen3_5_35b_a3b import Model
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf
from isoexec.models.tests._ported_fixtures import (  # noqa: F401  (re-exported for the proof files)
    CU_SEQLENS,
    GROUP,
    bits,
    mirror_weights,
    placement,
    set_both,
    token_ids,
)
from isoexec.models.tests._ported_fixtures import mrope_sequence as sequence  # noqa: F401
from isoexec.nn import place

#: The real 35B-A3B ``config.json``, read from the oracle track's fixtures so that the decisive
#: inventory comparison runs against the SHIPPED geometry and not a shrunken stand-in.
REAL_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "qwen3_5_35b_a3b",
    "tests",
    "fixtures",
    "qwen3_5_35b_a3b_config.json",
)


def tiny_hf() -> dict:
    """The tiny synthetic MoE checkpoint: 4 rows (3 GDN, 1 attention), 8 experts, 1 MTP row."""
    return TINY_MOE_HF


def real_hf() -> dict:
    """The shipped Qwen3.5-35B-A3B ``config.json``."""
    with open(REAL_CONFIG_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def configs(hf: dict):
    """``(this folder's config, the incumbent's ModelConfig)`` from one HF dict."""
    return import_hf(hf), incumbent_import(hf)


def incumbent(hf: dict, *, device: str = "cpu") -> Stack:
    """Build the independent incumbent stack using the reference table's zero-centered norm
    conventions.
    """
    return Stack(incumbent_import(hf), reference_table(), device=device)


def component(hf: dict, *, device: str = "cpu", tp: int = 1) -> Model:
    """Build and place the composed model through the public placement walk, without injecting test
    callables.
    """
    model = Model(import_hf(hf), device=device)
    place(model, placement(tp), op_table=OpTable(mode="reference"))  # isoexec.nn.place: the tier's own walk, not a fixture's
    return model
