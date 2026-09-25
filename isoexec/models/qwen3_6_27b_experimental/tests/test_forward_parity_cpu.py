"""PROOF 2 (L0, CPU): the composed model and ``common.Stack`` are BITWISE the same forward --
EXCEPT for one stage, which is named here rather than quietly counted as covered.

Both sides resolve the same plain-torch references, so what is under test is the COMPOSITION: the
row order, the hybrid's choice of mixer per row, the two residual seams, which MLP each row runs,
where the final norm sits, what the head is handed and what the log-softmax divides. A
rounding-schedule change hides in exactly those places and in nothing a shape assertion would catch.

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

Everything else IS proved: the embedding, the decoder, the final-norm stage on its own (the entry
point a pipeline host uses), the logits and the log probabilities, because a model that agreed on
the hidden state and disagreed on the head would still fail the zero-KL check it exists to pass.

The comparison is on BIT PATTERNS, not ``allclose``. The signed-zero case drives the final norm to
exact zero so the output carries both signed zeros, with a NaN planted inside the second packed
sequence; an equality that could not tell ``-0.0`` from ``+0.0``, or one NaN from another, would
pass that case while agreeing about nothing. The lane counts are asserted, so it cannot go quietly
vacuous.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.tests.incumbent.stack import Stack
from isoexec.models.qwen3_6_27b_experimental import Model

from . import _fixtures as F


def _pair(*, seed: int, plant_nan: bool = False, flatten_final_norm: bool = False):
    """Both models, same weights, same tokens -> everything the host surface returns from each."""
    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    F.mirror_weights(left, right, seed=seed)
    if flatten_final_norm:
        # The gamma is held ZERO-CENTERED and the op runs (1 + w), so w = -1 is an exact zero gain:
        # the output is x_hat * 0.0, which keeps the SIGN of x_hat. That is the whole reason this
        # comparison reads integers.
        F.set_both(left, right, "lm.final_norm.weight", -1.0)
    ids = F.token_ids(left.cfg.vocab, seed=seed + 1)
    with torch.no_grad():
        le, re = left.embed_input_ids(ids), right.embed_input_ids(ids)
        if plant_nan:  # inside the SECOND packed sequence, so the first sequence stays finite
            le[5, 3] = re[5, 3] = float("nan")
        lh, rh = left(le, F.sequence()), right(re, F.sequence())
        ll, rl = left.compute_logits(lh), right.compute_logits(rh)
        targets = F.token_ids(left.cfg.vocab, seed=seed + 2)
        out = {
            "embed": (le, re),
            "hidden": (lh, rh),
            "final_norm_stage": (left.final_norm(le), right.final_norm(re)),
            "logits": (ll, rl),
            "logprobs": (left.compute_logprobs(ll, targets), right.log_probs(rl, targets)),
            "logprobs_t07": (left.compute_logprobs(ll, targets, 0.7), right.log_probs(rl, targets, 0.7)),
        }
    return out


@pytest.mark.parametrize("seed", [3, 7, 11])
def test_every_host_stage_is_bit_identical_to_the_incumbent(seed):
    for stage, (left, right) in _pair(seed=seed).items():
        assert torch.equal(F.bits(left), F.bits(right)), f"{stage} differs"


def test_signed_zeros_and_nans_agree_bit_for_bit(capsys):
    """Both signed zeros and NaN lanes in one output, compared as integers."""
    stages = _pair(seed=5, plant_nan=True, flatten_final_norm=True)
    left, right = stages["hidden"]
    lo, ro = F.bits(left), F.bits(right)
    assert torch.equal(lo, ro)
    neg_zero = torch.tensor(-0.0, dtype=torch.bfloat16).view(torch.int16)
    nan_lanes, minus_zero, plus_zero = int(left.isnan().sum()), int((lo == neg_zero).sum()), int((lo == 0).sum())
    with capsys.disabled():
        print(
            f"\n  hidden lanes {left.numel()}: NaN {nan_lanes}, -0.0 {minus_zero}, +0.0 {plus_zero} "
            f"-- all bit-identical between common.Stack and the family Model at the 27B's config"
        )
    assert nan_lanes > 0 and minus_zero > 0 and plus_zero > 0
    for stage, (a, b) in stages.items():
        assert torch.equal(F.bits(a), F.bits(b)), f"{stage} differs"


def test_the_bit_comparator_sees_what_allclose_cannot():
    """The comparator itself, on the two differences a float equality is blind to."""
    zeros = torch.tensor([0.0, -0.0], dtype=torch.bfloat16)
    assert torch.allclose(zeros[:1], zeros[1:]) and not torch.equal(F.bits(zeros[:1]), F.bits(zeros[1:]))
    nan, same_nan = (torch.tensor([float("nan")], dtype=torch.bfloat16) for _ in range(2))
    assert not (nan == same_nan).item() and torch.equal(F.bits(nan), F.bits(same_nan))


def test_the_parity_oracle_is_not_comparing_a_model_against_itself():
    """A guard on the proof: these are two different classes over two different mechanisms."""
    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    assert type(left) is Stack and type(right) is Model and type(left) is not type(right)
    assert hasattr(left, "ops") and not hasattr(right, "ops")
    assert hasattr(left.lm.layers[0], "ops") and not hasattr(right.lm.layers[0], "ops")
    assert set(right.lm.layers[0].slots.resolved()) == {"residual_attn", "residual_mlp"}
    assert set(right.lm.layers[0].mixer.slots.resolved()) >= {"mm", "core", "out_norm", "row_parallel"}
    assert len(left.cfg.layers) == 5 and len(right.cfg.layer_types) == 4  # 4 decoder rows + 1 MTP row
    assert [type(b.mixer).__name__ for b in right.lm.layers] == ["GDN", "GDN", "GDN", "Attention"]
    assert [type(b.mlp).__name__ for b in right.lm.layers] == ["MLP"] * 4
    assert right.cfg.out_gate == "swish"


def test_no_row_writes_an_aux_entry_because_no_row_of_this_checkpoint_is_a_mixture():
    """``aux`` is threaded and written IN PLACE by the rows that produce one, and no dense row does.

    The SAME family ``Model`` at the 35B-A3B's config writes one router-scores entry per row, so
    the emptiness here is what "dense" means at the trainer's output boundary rather than a
    statement about the tier.
    """
    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    F.mirror_weights(left, right, seed=13)
    ids = F.token_ids(left.cfg.vocab, seed=14)
    laux, raux = {}, {}
    with torch.no_grad():
        lh = left(left.embed_input_ids(ids), F.sequence(), laux)
        rh = right(right.embed_input_ids(ids), F.sequence(), raux)
    assert laux == raux == {}
    assert torch.equal(F.bits(lh), F.bits(rh))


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
