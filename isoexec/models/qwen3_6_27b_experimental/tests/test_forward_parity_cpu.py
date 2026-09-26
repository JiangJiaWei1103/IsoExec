"""PROOF 2 (L0, CPU): the composed model and ``common.Stack`` are BITWISE the same forward --
EXCEPT for one stage, which is named here rather than quietly counted as covered.

The driver and the shared cases are :mod:`isoexec.models.tests._ported_parity`.

WHAT THIS FILE DOES NOT PROVE
=============================

The attention OUTPUT GATE. Qwen3.6-27B declares ``output_gate_type: "swish"``;
``ops/reference.py`` binds one ``attention.gate`` implementation and it is the sigmoid, and the
reference arms of BOTH tiers reach it (``test_resolved_ops_cpu.py`` asserts this in both halves).
So on a non-accelerator host the two sides agree about the gate for the same wrong reason, and a
bitwise equality between them is silent about it. The gap is in ``ops/reference.py``, outside
this folder; the accelerator family does select ``eager_swish`` and its own bit-equality suite
(``ops/attention/tests/attention_gate_biteq_gpu.py``) covers it there.

Writing the comparison at the SIGMOID gate to make it honest would have been worse: it would prove
the composition of a checkpoint that does not exist, and it would hide the gap instead of stating
it. So the comparison runs at the checkpoint's real configuration, and the gate stage is excluded
from its claim in this docstring and asserted to be excluded in the last case below.
"""

from __future__ import annotations

import torch

from isoexec.models.qwen3_6_27b_experimental import Model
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


def test_the_gate_stage_is_excluded_from_this_proof_and_the_exclusion_is_checked(capsys):
    """The docstring's caveat, made executable.

    Two things are asserted, and they are different claims:

    1. The two sides really do run the SAME gate callable, so their agreement about it is
       tautological and this file's bitwise equality carries no information about the gate.
    2. The sigmoid and the swish gate are DIFFERENT FUNCTIONS on this data -- checked directly,
       against ``ops/attention``'s own swish implementation, on the actual gate operands the tiny
       model produces. Without (2) the exclusion would be theoretical; with it, the size of what
       is not covered is on the record.

    The swish function is imported from the ops family and not restated here: a second copy of the
    arithmetic in a test folder is exactly the drift this tier removes.
    """
    from isoexec.ops.attention.reference import ref_attention_gate
    from isoexec.ops.attention.attention_gate import attention_gate_swish

    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    F.mirror_weights(left, right, seed=19)
    # (1) one callable, reached by both tiers.
    assert left.lm.layers[3].mixer.ops["attention.gate"].fn is ref_attention_gate
    assert right.lm.layers[3].mixer.slots.gate is ref_attention_gate

    seen: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def spy(inner):
        def gate(o, g):
            seen["operands"] = (o.clone(), g.clone())
            return inner(o, g)

        return gate

    right.lm.layers[3].mixer.slots.gate = spy(right.lm.layers[3].mixer.slots.gate)
    ids = F.token_ids(right.cfg.vocab, seed=20)
    with torch.no_grad():
        right(right.embed_input_ids(ids), F.sequence())
    o, g = seen["operands"]
    assert o.shape == g.shape and o.numel() > 0

    # (2) the two functions disagree on these very operands, lane for lane where the gate is not 0.
    sigmoid_out, swish_out = ref_attention_gate(o, g), attention_gate_swish(o, g)
    differing = int((F.bits(sigmoid_out) != F.bits(swish_out)).sum())
    with capsys.disabled():
        print(
            f"\n  attention.gate operands {tuple(o.shape)}: sigmoid and swish differ in "
            f"{differing}/{o.numel()} lanes -- the stage this file's equality does NOT cover"
        )
    assert differing > 0.9 * o.numel(), "the two gate functions must be different functions here"
