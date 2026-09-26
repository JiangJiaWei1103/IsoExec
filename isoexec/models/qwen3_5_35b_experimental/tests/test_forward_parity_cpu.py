"""PROOF 2 (L0, CPU): the composed model and ``common.Stack`` are BITWISE the same forward.

The driver and the shared cases are :mod:`isoexec.models.tests._ported_parity`. What is this
model's about the composition is the hybrid's choice of mixer per row, and the router scores every
mixture row writes into ``aux``.
"""

from __future__ import annotations

from isoexec.models.qwen3_5_35b_experimental import Model
from isoexec.models.tests._ported_parity import (  # noqa: F401  (the cases this folder owes)
    assert_aux_entries_are,
    assert_two_mechanisms,
    test_every_host_stage_is_bit_identical_to_the_incumbent,
    test_signed_zeros_and_nans_agree_bit_for_bit,
    test_the_bit_comparator_sees_what_allclose_cannot,
)

from . import _fixtures as F

FIXTURES = F
#: The gamma is held ZERO-CENTERED and the op runs ``(1 + w)``, so w = -1 is the exact zero gain.
FLAT_GAMMA = -1.0
LABEL = "qwen3_5_35b_experimental.Model"


def test_the_parity_oracle_is_not_comparing_a_model_against_itself():
    """A guard on the proof: these are two different classes over two different mechanisms."""
    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    assert_two_mechanisms(left, right, Model)
    assert set(right.lm.layers[0].mixer.slots.resolved()) >= {"mm", "core", "out_norm", "row_parallel"}
    # And they really are different mechanisms for the same rows: the incumbent's blocks are built
    # by a generic interpreter over a materialized layer table; this model's are ordinary Python.
    assert len(left.cfg.layers) == 5 and len(right.cfg.layer_types) == 4  # 4 decoder rows + 1 MTP row
    assert [type(b.mixer).__name__ for b in right.lm.layers] == ["GDN", "GDN", "GDN", "Attention"]


def test_the_forward_writes_the_aux_entries_the_incumbent_writes():
    """Every row of this checkpoint routes, so every row writes its full router scores."""
    assert_aux_entries_are(F, {f"lm.layers.{i}.mlp.router.scores_full" for i in range(4)})
