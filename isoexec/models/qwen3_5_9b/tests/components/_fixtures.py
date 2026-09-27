"""What every proof in this folder is written against: the two configs, the oracle and the placed
model.

The incumbent is the oracle, so both sides of every comparison start from the SAME HF dict: the
released ``Qwen/Qwen3.5-9B`` ``config.json`` this folder commits, and the oracle track's tiny DENSE
synthetic. Each is read twice -- once by the family importer into a ``Qwen35Config``, once by the
incumbent's into a ``ModelConfig`` -- and a case that drifted into comparing two different models
would have to make both importers drift the same way.

Everything that is not about WHICH model this is -- the placement, the packed batch, the weight
mirror, the bit comparator -- comes from :mod:`isoexec.models.tests._ported_fixtures`.

WHY THE TINY CASE IS THE ORACLE TRACK'S OWN
===========================================

``qwen3_5_35b_a3b.config.TINY_DENSE_HF`` is the shrunken DENSE member of this family that the
incumbent already ships beside ``TINY_MOE_HF``: the same hybrid pattern, the same gated GQA, the
same zero-centred norms, the same MRoPE and the same MTP row as the 9B, over four rows of width 256
with a dense fc1 of 512. Writing a second tiny dict here would have been a second statement of what
"a small Qwen3.5 dense checkpoint" is, and the only thing a second statement can do is disagree
with the first. Its row-parallel contractions (o_proj K=256, fc2 K=512) both divide
``ops/reference.py``'s own eight-leaf plan, which is the geometric condition the bitwise
comparison needs.

The real 9B is where the shipped geometry is proved -- 32 rows, 4096 wide, 248320 vocabulary -- and
it runs on meta, so it costs no bytes.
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
    """The oracle track's tiny DENSE hybrid: 4 rows (3 GDN, 1 attention), dense ffn 512, 1 MTP row."""
    return TINY_DENSE_HF


def real_hf() -> dict:
    """The released Qwen3.5-9B ``config.json`` this folder commits."""
    return HF_9B


def configs(hf: dict):
    """``(this family's config, the incumbent's ModelConfig)`` from one HF dict."""
    return import_hf(hf), incumbent_import(hf)


def incumbent(hf: dict, *, device: str = "cpu") -> Stack:
    """``common.Stack`` over the plain-torch reference table -- the parity oracle.

    No ``conventions`` argument: this family holds every gamma zero-centred, which is the default
    ``reference_table`` binds. MiMo's fixture passes one because MiMo does not; the difference is
    the whole content of that folder's norm-convention proof and is worth reading beside this line.
    """
    return Stack(incumbent_import(hf), reference_table(), device=device)


def component(hf: dict, *, device: str = "cpu", tp: int = 1, side: str = "trainer") -> Model:
    """The family ``Model`` at this checkpoint's config, placed. Nothing is installed afterwards."""
    model = Model(import_hf(hf), device=device)
    place(model, placement(tp, side=side), op_table=OpTable(mode="reference"))  # isoexec.nn.place: the tier's own walk, not a fixture's
    return model
