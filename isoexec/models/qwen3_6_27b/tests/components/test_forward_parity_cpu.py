"""Bitwise CPU parity between the composed Qwen3.6-27B model and the independent incumbent
composition. The shared family importer retains the checkpoint's swish output gate.
"""

from __future__ import annotations

import torch

from isoexec.models.qwen3_6_27b import Model
from isoexec.nn import Attention, DecoderBlock, GDN
from isoexec.tests.incumbent.attention import Attention as IncumbentAttention
from isoexec.tests.incumbent.block import Block as IncumbentBlock
from isoexec.models.tests._ported_parity import (  # noqa: F401  (the cases this folder owes)
    assert_two_mechanisms,
    test_every_host_stage_is_bit_identical_to_the_incumbent,
    test_no_row_writes_an_aux_entry_because_no_row_of_this_checkpoint_is_a_mixture,
    test_signed_zeros_and_nans_agree_bit_for_bit,
)

from isoexec.models.qwen3_6_27b.tests.components import _fixtures as F

FIXTURES = F
#: The gamma is held zero-CENTERED and the op runs ``(1 + w)``, so w = -1 is the exact zero gain.
FLAT_GAMMA = -1.0
LABEL = "the family Model at the 27B's config"


def test_the_parity_oracle_is_not_comparing_a_model_against_itself():
    """A guard on the proof: these are two different classes over two different mechanisms."""
    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    assert_two_mechanisms(left, right, Model)
    block = right.lm.layers[0]
    assert isinstance(block, DecoderBlock) and isinstance(block.mixer, GDN)
    assert set(block.mixer.slots.resolved()) >= {"mm", "core", "out_norm", "row_parallel"}
    assert len(left.cfg.layers) == 5 and len(right.cfg.layer_types) == 4  # 4 decoder rows + 1 MTP row
    assert [type(b.mixer).__name__ for b in right.lm.layers] == ["GDN", "GDN", "GDN", "Attention"]
    assert [type(b.mlp).__name__ for b in right.lm.layers] == ["MLP"] * 4
    assert right.cfg.out_gate == "sigmoid"


def test_the_model_executes_sigmoid_on_attention_even_with_a_swish_gdn_config():
    from isoexec.ops.attention.reference import ref_attention_gate, ref_attention_gate_swish

    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    F.mirror_weights(left, right, seed=19)
    incumbent, component = left.lm.layers[3], right.lm.layers[3]
    assert isinstance(incumbent, IncumbentBlock) and isinstance(incumbent.mixer, IncumbentAttention)
    assert isinstance(component, DecoderBlock) and isinstance(component.mixer, Attention)
    assert incumbent.mixer.ops["attention.gate"].fn is ref_attention_gate
    assert component.mixer.slots.gate is ref_attention_gate
    seen: dict[str, torch.Tensor] = {}

    def gate(o: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        result = ref_attention_gate(o, g)
        seen.update(o=o.clone(), g=g.clone(), result=result.clone())
        return result

    component.mixer.slots.gate = gate
    ids = F.token_ids(right.cfg.vocab, seed=20)
    with torch.no_grad():
        right(right.embed_input_ids(ids), F.sequence())
    o, g, result = seen["o"], seen["g"], seen["result"]
    assert o.shape == g.shape and o.numel() > 0
    expected = (o.double() / (1 + torch.exp(-g.double()))).to(o.dtype)
    torch.testing.assert_close(result, expected, rtol=0.008, atol=0)
    swish = ref_attention_gate_swish(o, g)
    assert int((F.bits(swish) != F.bits(result)).sum()) > 0.9 * o.numel()
