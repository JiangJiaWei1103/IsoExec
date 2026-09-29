"""MiMo-7B tiny and released checkpoint fixtures for composed/incumbent parity. Both importers read
the same HF data; shared helpers provide placement, packed batches, weight mirroring and bit
comparison.
"""

from __future__ import annotations

from isoexec.ops.table import OpTable

import json
import os

from isoexec.tests.incumbent.bindings import reference_table
from isoexec.tests.incumbent.stack import Stack
from isoexec.models.mimo_7b.config import import_hf as incumbent_import
from isoexec.models.mimo_7b import Model
from isoexec.models.mimo_7b.component_config import import_hf
from isoexec.models.tests._ported_fixtures import (  # noqa: F401  (re-exported for the proof files)
    CU_SEQLENS,
    GROUP,
    bits,
    mirror_weights,
    placement,
    sequence,
    set_both,
    token_ids,
)
from isoexec.nn import place

#: The real MiMo-7B-RL ``config.json``, read from the incumbent folder's fixtures so that the
#: decisive inventory comparison runs against the SHIPPED geometry and not a shrunken stand-in.
REAL_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "mimo_7b",
    "tests",
    "config.json",
)

#: The three decoder norm sites, and the convention MiMo holds their gammas in. This is what the
#: incumbent's table is built with -- ``ops/reference.py``'s own selection argument, reaching the
#: same entries ``isoexec.ops.table.OpTable.bind`` selects out of when the component tier places the model.
PLAIN_RMS_OPS: tuple[str, ...] = ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final")
MIMO_NORM_CONVENTIONS: dict[str, str] = {op: "rms" for op in PLAIN_RMS_OPS}

# Tiny two-row checkpoint with declared-but-excluded MTP.
# o_proj K=32 and fc2 K=64 both divide the reference plan's eight leaves.
TINY_MIMO_HF: dict = {
    "architectures": ["MiMoForCausalLM"],
    "model_type": "mimo",
    "hidden_act": "silu",
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "rms_norm_eps": 1e-5,
    "rope_theta": 640000,
    "vocab_size": 128,
    "attention_bias": True,
    "tie_word_embeddings": False,
    "num_nextn_predict_layers": 1,
    "torch_dtype": "bfloat16",
}


def tiny_hf() -> dict:
    """The tiny synthetic MiMo checkpoint."""
    return dict(TINY_MIMO_HF)


def real_hf() -> dict:
    """The shipped MiMo-7B-RL ``config.json``."""
    with open(REAL_CONFIG_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def configs(hf: dict):
    """``(this folder's config, the incumbent's ModelConfig)`` from one HF dict."""
    return import_hf(hf), incumbent_import(hf)


def incumbent(hf: dict, *, device: str = "cpu") -> Stack:
    """Build the independent incumbent stack using the reference table with explicit plain-gamma
    norm conventions.
    """
    return Stack(incumbent_import(hf), reference_table(conventions=MIMO_NORM_CONVENTIONS), device=device)


def component(hf: dict, *, device: str = "cpu", tp: int = 1, side: str = "trainer") -> Model:
    """Build and place the composed model through the public placement walk, without injecting test
    callables.
    """
    model = Model(import_hf(hf), device=device)
    place(model, placement(tp, side=side), op_table=OpTable(mode="reference"))  # isoexec.nn.place: the tier's own walk, not a fixture's
    return model
