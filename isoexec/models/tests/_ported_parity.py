"""Shared bitwise CPU checks for embedding, decoder, final norm, logits and log probabilities.
Families supply ``FIXTURES``, ``FLAT_GAMMA`` and ``LABEL``; zero gain is gamma 0 for plain norms
and stored weight -1 for zero-centered norms.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.tests.incumbent.stack import Stack

from isoexec.models.tests._ported_fixtures import bits


def _pair(fixtures, *, seed: int, flat_gamma: float, plant_nan: bool = False, flatten_final_norm: bool = False):
    """Both models, same weights, same tokens -> everything the host surface returns from each."""
    f = fixtures
    hf = f.tiny_hf()
    left, right = f.incumbent(hf), f.component(hf)
    f.mirror_weights(left, right, seed=seed)
    if flatten_final_norm:
        # An exact zero gain: the output is x_hat * 0.0, which keeps the sign of x_hat. That is the
        # whole reason this comparison reads integers.
        f.set_both(left, right, "lm.final_norm.weight", flat_gamma)
    ids = f.token_ids(left.cfg.vocab, seed=seed + 1)
    with torch.no_grad():
        le, re = left.embed_input_ids(ids), right.embed_input_ids(ids)
        if plant_nan:  # inside the second packed sequence, so the first sequence stays finite
            le[5, 3] = re[5, 3] = float("nan")
        lh, rh = left(le, f.sequence()), right(re, f.sequence())
        ll, rl = left.compute_logits(lh), right.compute_logits(rh)
        targets = f.token_ids(left.cfg.vocab, seed=seed + 2)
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
def test_every_host_stage_is_bit_identical_to_the_incumbent(request, seed):
    module = request.module
    for stage, (left, right) in _pair(module.FIXTURES, seed=seed, flat_gamma=module.FLAT_GAMMA).items():
        assert torch.equal(bits(left), bits(right)), f"{stage} differs"


def test_signed_zeros_and_nans_agree_bit_for_bit(request, capsys):
    """Both signed zeros and NaN lanes in one output, compared as integers."""
    module = request.module
    stages = _pair(
        module.FIXTURES, seed=5, flat_gamma=module.FLAT_GAMMA, plant_nan=True, flatten_final_norm=True
    )
    left, right = stages["hidden"]
    lo, ro = bits(left), bits(right)
    assert torch.equal(lo, ro)
    neg_zero = torch.tensor(-0.0, dtype=torch.bfloat16).view(torch.int16)
    nan_lanes, minus_zero, plus_zero = int(left.isnan().sum()), int((lo == neg_zero).sum()), int((lo == 0).sum())
    with capsys.disabled():
        print(
            f"\n  hidden lanes {left.numel()}: NaN {nan_lanes}, -0.0 {minus_zero}, +0.0 {plus_zero} "
            f"-- all bit-identical between common.Stack and {module.LABEL}"
        )
    assert nan_lanes > 0 and minus_zero > 0 and plus_zero > 0
    for stage, (a, b) in stages.items():
        assert torch.equal(bits(a), bits(b)), f"{stage} differs"


def test_the_bit_comparator_sees_what_allclose_cannot():
    """The comparator itself, on the two differences a float equality is blind to."""
    zeros = torch.tensor([0.0, -0.0], dtype=torch.bfloat16)
    assert torch.allclose(zeros[:1], zeros[1:]) and not torch.equal(bits(zeros[:1]), bits(zeros[1:]))
    nan, same_nan = (torch.tensor([float("nan")], dtype=torch.bfloat16) for _ in range(2))
    assert not (nan == same_nan).item() and torch.equal(bits(nan), bits(same_nan))


def assert_two_mechanisms(left, right, model_cls) -> None:
    """Require distinct classes and execution mechanisms: the incumbent table and composed
    per-instance slots.
    """
    assert type(left) is Stack and type(right) is model_cls and type(left) is not type(right)
    assert hasattr(left, "ops") and not hasattr(right, "ops")
    assert hasattr(left.lm.layers[0], "ops") and not hasattr(right.lm.layers[0], "ops")
    assert set(right.lm.layers[0].slots.resolved()) == {"residual_attn", "residual_mlp"}


def _aux_run(fixtures):
    """Run both sides with an ``aux`` dict threaded through, and return everything produced."""
    f = fixtures
    hf = f.tiny_hf()
    left, right = f.incumbent(hf), f.component(hf)
    f.mirror_weights(left, right, seed=13)
    ids = f.token_ids(left.cfg.vocab, seed=14)
    laux, raux = {}, {}
    with torch.no_grad():
        lh = left(left.embed_input_ids(ids), f.sequence(), laux)
        rh = right(right.embed_input_ids(ids), f.sequence(), raux)
    return lh, rh, laux, raux


def assert_no_aux_entry_is_written(fixtures) -> None:
    """Pass auxiliary dictionaries through both models and require empty outputs plus equal
    hidden-state bits.
    """
    lh, rh, laux, raux = _aux_run(fixtures)
    assert laux == raux == {}
    assert torch.equal(bits(lh), bits(rh))


def assert_aux_entries_are(fixtures, expected) -> None:
    """Check the exact auxiliary keys and values written in place by both models."""
    _, _, laux, raux = _aux_run(fixtures)
    assert set(laux) == set(raux) == set(expected)
    for name, scores in laux.items():
        assert torch.equal(bits(scores), bits(raux[name])), name


def test_no_row_writes_an_aux_entry_because_no_row_of_this_checkpoint_is_a_mixture(request):
    """Dense family members produce no router-score auxiliary entries."""
    assert_no_aux_entry_is_written(request.module.FIXTURES)
