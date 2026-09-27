"""The component and independent stack have bitwise equal reference forwards.

The Qwen3.6 swish gate is included. The local gate regression also checks actual
model operands against independent mathematical swish, so agreement between the
two compositions is not the only evidence for gate correctness.
"""

from __future__ import annotations

import torch

from isoexec.models.qwen3_6_27b import Model
from isoexec.models.tests._ported_parity import (  # noqa: F401  (the cases this folder owes)
    assert_two_mechanisms,
    test_every_host_stage_is_bit_identical_to_the_incumbent,
    test_no_row_writes_an_aux_entry_because_no_row_of_this_checkpoint_is_a_mixture,
    test_signed_zeros_and_nans_agree_bit_for_bit,
    test_the_bit_comparator_sees_what_allclose_cannot,
)

from . import _fixtures as F

FIXTURES = F
#: The gamma is held ZERO-CENTERED and the op runs ``(1 + w)``, so w = -1 is the exact zero gain.
FLAT_GAMMA = -1.0
LABEL = "the family Model at the 27B's config"


def test_the_parity_oracle_is_not_comparing_a_model_against_itself():
    """A guard on the proof: these are two different classes over two different mechanisms."""
    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    assert_two_mechanisms(left, right, Model)
    assert set(right.lm.layers[0].mixer.slots.resolved()) >= {"mm", "core", "out_norm", "row_parallel"}
    assert len(left.cfg.layers) == 5 and len(right.cfg.layer_types) == 4  # 4 decoder rows + 1 MTP row
    assert [type(b.mixer).__name__ for b in right.lm.layers] == ["GDN", "GDN", "GDN", "Attention"]
    assert [type(b.mlp).__name__ for b in right.lm.layers] == ["MLP"] * 4
    assert right.cfg.out_gate == "swish"


def test_the_model_executes_mathematical_swish_on_its_gate_operands():
    from isoexec.ops.attention.reference import ref_attention_gate, ref_attention_gate_swish

    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    F.mirror_weights(left, right, seed=19)
    assert left.lm.layers[3].mixer.ops["attention.gate"].fn is ref_attention_gate_swish
    assert right.lm.layers[3].mixer.slots.gate is ref_attention_gate_swish
    seen = {}

    def gate(o, g):
        result = ref_attention_gate_swish(o, g)
        seen.update(o=o.clone(), g=g.clone(), result=result.clone())
        return result

    right.lm.layers[3].mixer.slots.gate = gate
    ids = F.token_ids(right.cfg.vocab, seed=20)
    with torch.no_grad():
        right(right.embed_input_ids(ids), F.sequence())
    o, g, result = seen["o"], seen["g"], seen["result"]
    assert o.shape == g.shape and o.numel() > 0
    expected = (o.double() * g.double() / (1 + torch.exp(-g.double()))).to(o.dtype)
    torch.testing.assert_close(result, expected, rtol=0.008, atol=0)
    sigmoid = ref_attention_gate(o, g)
    assert int((F.bits(sigmoid) != F.bits(result)).sum()) > 0.9 * o.numel()
