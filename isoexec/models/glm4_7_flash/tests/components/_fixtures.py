"""What every proof in this folder is written against: the two configs, the oracle, the placed
model, and one statement of the gamma convention GLM holds.

The incumbent is the oracle, so both sides of every comparison start from the SAME HF dict: the
tiny synthetic checkpoint the incumbent's own GLM suite ships, and the released
``zai-org/GLM-4.7-Flash`` ``config.json``. Each is read twice -- once by this folder's importer into
a :class:`~isoexec.models.glm4_7_flash.component_config.GLMConfig`, once by the incumbent's into
a ``ModelConfig`` -- and a case that drifted into comparing two different models would have to make
both importers drift the same way.

Everything that is not about WHICH model this is -- the placement, the packed batch, the weight
mirror, the bit comparator -- comes from :mod:`isoexec.models.tests._ported_fixtures`.

THE TINY DICT IS IMPORTED, NOT COPIED
=====================================

``isoexec/models/tests/test_glm4_7_flash_cpu.py::HF`` is where this repo already states what a
small GLM checkpoint is, and two other suites already import it
(``runtimes/sglang/tests/test_mla_cpu.py`` writes it out as a ``config.json``). Restating it here
would be a second statement that can disagree with the first about a routing flag or a head width,
and the one thing a parity fixture must not do is describe a model the oracle is not running.

THE REAL CONFIG IS COMMITTED
============================

``fixtures/glm4_7_flash_config.json`` is the released checkpoint's own ``config.json``, byte for
byte. The decisive inventory and mapping proofs are about the SHIPPED geometry (47 rows, 2048 wide,
64 experts, 154880 vocabulary), so the file is here; it is 1 KB and it runs on meta.

THE PLAIN-``rms`` CONVENTION
============================

GLM's decoder norms and its two MLA latent norms hold gamma itself
(``config.py::NORM == "rms"``), and NOTHING in this folder states what that means arithmetically.
``ops/reference.py`` states one implementation per gamma convention under each ``norms.*`` op id,
and each tier reaches it through the door that tier already had: the component tier through the
convention it constructs its ``isoexec.nn.RMSNorm`` and its MLA mixer with, which
``isoexec.ops.table.OpTable.bind`` SELECTS on; the incumbent through ``reference_table(conventions=...)``,
because a caller handed a flat ``OpTable`` has no selector. :data:`GLM_NORM_CONVENTIONS` is the one
place this folder says which convention GLM holds, and it is a name, not arithmetic.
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

#: GLM's rope is text-only and has no MRoPE section, so :func:`sequence` above -- the 1-D packed
#: batch -- is the right one, where the Qwen3.5 families import the ``[3, T]`` variant. And the
#: mirror has to cover BUFFERS here, because the router's correction bias is a parameter on the
#: incumbent and a synced buffer on the component; the shared helper says what skipping it misses.
from isoexec.models.tests._ported_fixtures import mirror_weights_and_buffers as mirror_weights  # noqa: F401
from isoexec.nn import place
from isoexec.tests.incumbent.bindings import reference_table

#: The released GLM-4.7-Flash ``config.json``, committed beside these tests. See the module docstring.
REAL_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "glm4_7_flash_config.json")

#: The three decoder norm sites, and the convention GLM holds their gammas in. This is what the
#: incumbent's table is BUILT with -- ``ops/reference.py``'s own selection argument, reaching the
#: same entries ``isoexec.ops.table.OpTable.bind`` selects out of when the component tier places the model.
#: ``norms.mla``, which the latent norms run, states ``rms`` as its only convention, so it needs no
#: entry here and the MLA mixer asks for the same word through the same door.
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
    """``common.Stack`` over the plain-torch reference table -- the parity oracle.

    ``conventions=`` is what makes the oracle run GLM's plain-gamma norm rather than the
    zero-centred one the Qwen families hold.
    """
    return Stack(incumbent_import(hf), reference_table(conventions=GLM_NORM_CONVENTIONS), device=device)


def component(hf: dict, *, device: str = "cpu", tp: int = 1, side: str = "trainer") -> Model:
    """This folder's ``Model``, placed. Nothing is installed afterwards, and that is the point."""
    model = Model(import_hf(hf), device=device)
    place(model, placement(tp, side=side), op_table=OpTable(mode="reference"))  # isoexec.nn.place: the tier's own walk, not a fixture's
    return model
