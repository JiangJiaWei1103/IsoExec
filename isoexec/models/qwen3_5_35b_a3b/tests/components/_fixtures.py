"""What every proof in this folder is written against: the two configs, the oracle and the placed
model.

The incumbent is the oracle, so both sides of every comparison start from the SAME HF dict: the
tiny synthetic checkpoint the Qwen oracle track ships and the real Qwen3.5-35B-A3B ``config.json``.
Each is read twice -- once by this folder's importer into its family config, once by the incumbent's
into a ``ModelConfig`` -- and a case that drifted into comparing two different models would have to
make both importers drift the same way.

Everything that is not about WHICH model this is -- the placement, the packed batch, the weight
mirror, the bit comparator -- comes from :mod:`isoexec.models.tests._ported_fixtures`.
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
    """``common.Stack`` over the plain-torch reference table -- the parity oracle.

    No ``conventions`` argument: this family holds every gamma zero-centred, which is the default
    ``reference_table`` binds. MiMo's and GLM's fixtures pass one because those models do not.
    """
    return Stack(incumbent_import(hf), reference_table(), device=device)


def component(hf: dict, *, device: str = "cpu", tp: int = 1) -> Model:
    """This folder's ``Model``, placed. Nothing is installed afterwards, and that is the point.

    A trainer's row selection and log-softmax are resolved by ``LMHead._place`` itself (they are a
    function of the side and of ``Placement.tp.group``, and of nothing a host holds), so this
    fixture has no bare callables left to assign. A fixture that has to inject production stages,
    which ``OpSlots`` would record as ``provider="test"``, is a fixture standing in for a missing
    resolution -- in a proof whose subject is the record a peer reads, that would be the bug.
    """
    model = Model(import_hf(hf), device=device)
    place(model, placement(tp), op_table=OpTable(mode="reference"))  # isoexec.nn.place: the tier's own walk, not a fixture's
    return model
