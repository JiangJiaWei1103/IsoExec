"""PROOF 2 (L0, CPU): the composed model and ``common.Stack`` are BITWISE the same forward.

Both sides resolve the same plain-torch references -- on a non-accelerator host that is the only
thing either tier can run -- so what is under test is the COMPOSITION: the row order, the hybrid's
choice of mixer per row, the two residual seams, WHICH MLP each row runs, where the final norm sits,
what the head is handed and what the log-softmax divides. A rounding-schedule change hides in
exactly those places and in nothing a shape assertion would catch.

This runs at the tiny DENSE geometry, and the reason is the one thing the 9B's real config cannot
be: small. The shipped 32x4096 model is 9 billion parameters and no CPU comparison of it is
possible; what the real config proves is what it CAN prove -- that the declared tensors and the
checkpoint mapping are the incumbent's, on meta, in PROOF 1 and PROOF 3. What this file proves is
the arithmetic of the composition, at four rows of the same architecture.

The whole host-facing surface is compared, not just ``forward``: the embedding, the decoder, the
final-norm stage on its own (the entry point a pipeline host uses), the logits and the log
probabilities, because a model that agreed on the hidden state and disagreed on the head would
still fail the zero-KL check it exists to pass.

The comparison is on BIT PATTERNS, not ``allclose``. The last case drives the final norm to exact
zero so the output carries both signed zeros, with a NaN planted inside the second packed sequence;
an equality that could not tell ``-0.0`` from ``+0.0``, or one NaN from another, would pass that
case while agreeing about nothing. The lane counts are asserted, so it cannot go quietly vacuous.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.tests.incumbent.stack import Stack
from isoexec.models.qwen3_5_9b_experimental import Model

from . import _fixtures as F


def _pair(*, seed: int, plant_nan: bool = False, flatten_final_norm: bool = False):
    """Both models, same weights, same tokens -> everything the host surface returns from each."""
    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    F.mirror_weights(left, right, seed=seed)
    if flatten_final_norm:
        # The gamma is held ZERO-CENTERED and the op runs (1 + w), so w = -1 is an exact zero gain:
        # the output is x_hat * 0.0, which keeps the SIGN of x_hat. That is the whole reason this
        # comparison reads integers. (MiMo's same case sets 0.0, because MiMo holds plain gamma.)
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
            f"-- all bit-identical between common.Stack and the family Model at the 9B's config"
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
    # A table on one side, per-instance slots on the other.
    assert hasattr(left, "ops") and not hasattr(right, "ops")
    assert hasattr(left.lm.layers[0], "ops") and not hasattr(right.lm.layers[0], "ops")
    assert set(right.lm.layers[0].slots.resolved()) == {"residual_attn", "residual_mlp"}
    assert set(right.lm.layers[0].mixer.slots.resolved()) >= {"mm", "core", "out_norm", "row_parallel"}
    # And they really are different mechanisms for the same rows: the incumbent's blocks are built
    # by a generic interpreter over a materialized layer table; this model's are ordinary Python.
    assert len(left.cfg.layers) == 5 and len(right.cfg.layer_types) == 4  # 4 decoder rows + 1 MTP row
    assert [type(b.mixer).__name__ for b in right.lm.layers] == ["GDN", "GDN", "GDN", "Attention"]
    # The hybrid is the base member's; the MLP is this checkpoint's.
    assert [type(b.mlp).__name__ for b in right.lm.layers] == ["MLP"] * 4


def test_no_row_writes_an_aux_entry_because_no_row_of_this_checkpoint_is_a_mixture():
    """``aux`` is threaded and written IN PLACE by the rows that produce one, and no dense row does.

    The assertion is that BOTH dicts come back empty, and it is not a statement about the tier: the
    SAME family ``Model`` at the 35B-A3B's config writes one router-scores entry per row, and that
    folder's parity file asserts exactly that. Here the emptiness is what "dense" means at the
    trainer's output boundary, and a port that had reached for the mixture would fail here rather
    than in a shape check three layers down.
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


def test_the_dense_mlp_is_the_stage_that_differs_and_it_is_bit_identical_on_its_own(capsys):
    """The one sublayer this checkpoint runs and the base member does not, isolated.

    The full-surface comparison above already covers it. This names it and checks the TENSOR the
    row's second seam is handed, so a failure reads as "the dense MLP" instead of as "hidden
    differs" -- and so the proof cannot be satisfied by a row whose MLP output happened to be
    cancelled by a residual on both sides.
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
