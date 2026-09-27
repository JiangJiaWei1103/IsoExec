"""What every proof in this folder is written against: the two configs, the oracle, the placed
model, and one statement of the gamma convention MiMo holds.

The incumbent is the oracle, so both sides of every comparison start from the SAME HF dict: a tiny
synthetic MiMo checkpoint and the real MiMo-7B-RL ``config.json`` the incumbent folder's own tests
ship. Each is read twice -- once by this folder's importer into its family config, once by the
incumbent's into a ``ModelConfig`` -- and a case that drifted into comparing two different models
would have to make both importers drift the same way.

Everything that is not about WHICH model this is -- the placement, the packed batch, the weight
mirror, the bit comparator -- comes from
:mod:`isoexec.models.tests._ported_fixtures` and is re-exported below.

THE PLAIN-``rms`` CONVENTION
============================

MiMo's decoder norms hold gamma itself (``config.py::NORM == "rms"``), and NOTHING in this folder
states what that means arithmetically. ``ops/reference.py`` states one implementation per gamma
convention under each ``norms.*`` op id (``NORM_CONVENTIONS``), and each tier reaches it through the
door that tier already had: the component tier through the convention it constructs its
``isoexec.nn.RMSNorm`` with, which ``isoexec.ops.table.OpTable.bind`` SELECTS on; the incumbent through
``reference_table(conventions=...)``, because a caller handed a flat ``OpTable`` has no selector.
:data:`MIMO_NORM_CONVENTIONS` is the one place this folder says which convention MiMo holds, and it
is a name, not arithmetic.

No binding table is built here and nothing inside ``isoexec.nn`` is redirected around the placement
walk: every callable a component ends up holding was put there by ``isoexec.ops.table.OpTable.bind``.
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
#: incumbent's table is BUILT with -- ``ops/reference.py``'s own selection argument, reaching the
#: same entries ``isoexec.ops.table.OpTable.bind`` selects out of when the component tier places the model.
PLAIN_RMS_OPS: tuple[str, ...] = ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final")
MIMO_NORM_CONVENTIONS: dict[str, str] = {op: "rms" for op in PLAIN_RMS_OPS}

#: A tiny synthetic MiMo checkpoint: 2 rows, 4 q heads over 2 kv heads of width 8, dense ffn 64.
#: ``num_nextn_predict_layers`` is 1 here too, so the MTP-declared-and-excluded path is exercised on
#: both cases rather than only on the real one. The geometry is chosen so that every row-parallel
#: contraction (o_proj K=32, fc2 K=64) divides the reference leaf plan's 8 leaves.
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
    """``common.Stack`` over the plain-torch reference table -- the parity oracle.

    ``conventions=`` is what makes the oracle run MiMo's plain-gamma norm rather than the
    zero-centred one the Qwen families hold; it is the whole content of this folder's norm proof.
    """
    return Stack(incumbent_import(hf), reference_table(conventions=MIMO_NORM_CONVENTIONS), device=device)


def component(hf: dict, *, device: str = "cpu", tp: int = 1, side: str = "trainer") -> Model:
    """This folder's ``Model``, placed. Nothing is installed afterwards, and that is the point."""
    model = Model(import_hf(hf), device=device)
    place(model, placement(tp, side=side), op_table=OpTable(mode="reference"))  # isoexec.nn.place: the tier's own walk, not a fixture's
    return model
