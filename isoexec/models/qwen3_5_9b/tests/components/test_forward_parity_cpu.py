"""Bitwise CPU parity between the composed Qwen3.5-9B model and the independent incumbent
composition. The shared family importer selects dense MLPs and a sigmoid output gate.
"""

from __future__ import annotations

import torch

from isoexec.models.qwen3_5_9b import Model
from isoexec.models.tests._ported_parity import (  # noqa: F401  (the cases this folder owes)
    assert_two_mechanisms,
    test_every_host_stage_is_bit_identical_to_the_incumbent,
    test_no_row_writes_an_aux_entry_because_no_row_of_this_checkpoint_is_a_mixture,
    test_signed_zeros_and_nans_agree_bit_for_bit,
    test_the_bit_comparator_sees_what_allclose_cannot,
)

from isoexec.models.qwen3_5_9b.tests.components import _fixtures as F

FIXTURES = F
#: The gamma is held zero-CENTERED and the op runs ``(1 + w)``, so w = -1 is the exact zero gain.
FLAT_GAMMA = -1.0
LABEL = "the family Model at the 9B's config"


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
    # The hybrid is the base member's; the MLP is this checkpoint's.
    assert [type(b.mlp).__name__ for b in right.lm.layers] == ["MLP"] * 4


def test_the_dense_mlp_is_the_stage_that_differs_and_it_is_bit_identical_on_its_own(capsys):
    """Compare the dense MLP independently to isolate its projection, activation and fixed-tree
    stages.
    """
    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    F.mirror_weights(left, right, seed=17)
    seen: dict[str, list[torch.Tensor]] = {"left": [], "right": []}

    def spy(where, inner):
        def mlp(*args, **kwargs):
            out = inner(*args, **kwargs)
            seen[where].append(out.clone())
            return out

        return mlp

    left.lm.layers[0].mlp.forward = spy("left", left.lm.layers[0].mlp.forward)
    right.lm.layers[0].mlp.forward = spy("right", right.lm.layers[0].mlp.forward)
    ids = F.token_ids(left.cfg.vocab, seed=18)
    with torch.no_grad():
        left(left.embed_input_ids(ids), F.sequence())
        right(right.embed_input_ids(ids), F.sequence())
    assert len(seen["left"]) == len(seen["right"]) == 1
    lo, ro = seen["left"][0], seen["right"][0]
    assert lo.shape == ro.shape == (F.CU_SEQLENS[-1], right.cfg.hidden)
    assert torch.equal(F.bits(lo), F.bits(ro))
    with capsys.disabled():
        print(f"\n  dense MLP output {tuple(lo.shape)}: bit-identical, {int((lo != 0).sum())} non-zero lanes")
    assert int((lo != 0).sum()) > 0, "a stage that returned zeros would compare equal for the wrong reason"
