"""Qwen3.5-9B tiny and released checkpoint fixtures for composed/incumbent parity. Both importers
read the same HF data; shared helpers provide placement, packed batches, weight mirroring and
bit comparison.
"""

from __future__ import annotations

from isoexec.ops.table import OpTable

from isoexec.tests.incumbent.bindings import reference_table
from isoexec.tests.incumbent.stack import Stack
from isoexec.models.qwen3_5_35b_a3b.config import TINY_DENSE_HF
from isoexec.models.qwen3_5_35b_a3b.config import import_hf as incumbent_import
from isoexec.models.qwen3_5_9b import Model
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf
from isoexec.models.qwen3_5_9b.component_config import HF_9B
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


def tiny_hf() -> dict:
    """The oracle track's tiny dense hybrid: 4 rows (3 GDN, 1 attention), dense ffn 512, 1 MTP row."""
    return TINY_DENSE_HF


def real_hf() -> dict:
    """The released Qwen3.5-9B ``config.json`` this folder commits."""
    return HF_9B


def configs(hf: dict):
    """``(this family's config, the incumbent's ModelConfig)`` from one HF dict."""
    return import_hf(hf), incumbent_import(hf)


def incumbent(hf: dict, *, device: str = "cpu") -> Stack:
    """Build the independent incumbent stack using the reference table's zero-centered norm
    conventions.
    """
    return Stack(incumbent_import(hf), reference_table(), device=device)


def component(hf: dict, *, device: str = "cpu", tp: int = 1, side: str = "trainer") -> Model:
    """Build and place the composed model through the public placement walk, without injecting test
    callables.
    """
    model = Model(import_hf(hf), device=device)
    place(model, placement(tp, side=side), op_table=OpTable(mode="reference"))  # isoexec.nn.place: the tier's own walk, not a fixture's
    return model
