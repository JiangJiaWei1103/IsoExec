"""Qwen3.6-27B tiny and released checkpoint fixtures for composed/incumbent parity. Both importers
read the same HF data; shared helpers provide placement, packed batches, weight mirroring and
bit comparison.
"""

from __future__ import annotations

import copy

from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf
from isoexec.models.qwen3_5_35b_a3b.config import TINY_DENSE_HF
from isoexec.models.qwen3_5_35b_a3b.config import import_hf as incumbent_import
from isoexec.models.qwen3_6_27b import Model
from isoexec.models.qwen3_6_27b.component_config import HF_27B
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
from isoexec.ops.table import OpTable
from isoexec.tests.incumbent.bindings import reference_table
from isoexec.tests.incumbent.stack import Stack

#: The oracle track's tiny dense hybrid, declaring this checkpoint's output gate and nothing else.
#: Built by copy so that importing this module cannot change what the shared dict means for the
#: 9B's proofs, which read the same object.
TINY_27B_HF: dict = copy.deepcopy(TINY_DENSE_HF)
TINY_27B_HF["text_config"]["output_gate_type"] = "swish"


def tiny_hf() -> dict:
    """The tiny dense hybrid at the 27B's gate: 4 rows (3 GDN, 1 attention), dense ffn 512, 1 MTP row."""
    return TINY_27B_HF


def real_hf() -> dict:
    """The released Qwen3.6-27B ``config.json`` this folder commits."""
    return HF_27B


def configs(hf: dict):
    """``(this family's config, the incumbent's ModelConfig)`` from one HF dict."""
    return import_hf(hf), incumbent_import(hf)


def incumbent(hf: dict, *, device: str = "cpu") -> Stack:
    """Independent stack composition using the checkpoint's reference gate variant."""
    cfg = incumbent_import(hf)
    gates = {mixer.out_gate for mixer, _ in cfg.layers if getattr(mixer, "out_gate", None) is not None}
    if len(gates) != 1:
        raise ValueError(f"Qwen3.6 reference oracle expects one gate variant, got {gates}")
    return Stack(cfg, reference_table(selectors={"attention.gate": {"gate": gates.pop()}}), device=device)


def component(hf: dict, *, device: str = "cpu", tp: int = 1, side: str = "trainer") -> Model:
    """Build and place the composed model through the public placement walk, without injecting test
    callables.
    """
    model = Model(import_hf(hf), device=device)
    place(
        model, placement(tp, side=side), op_table=OpTable(mode="reference")
    )  # isoexec.nn.place: the tier's own walk, not a fixture's
    return model
