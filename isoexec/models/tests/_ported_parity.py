"""PROOF 2 (L0, CPU): a composed model and ``common.Stack`` are BITWISE the same forward -- the
driver, shared by the five ported folders.

Both sides resolve the same plain-torch references -- on a non-accelerator host that is the only
thing either tier can run -- so what is under test is the COMPOSITION: the row order, the two
residual seams, where the final norm sits, what the head is handed and what the log-softmax
divides. A rounding-schedule change hides in exactly those places and in nothing a shape assertion
would catch. Each folder's docstring names the stages that are ITS composition's.

The whole host-facing surface is compared, not just ``forward``: the embedding, the decoder, the
final-norm stage on its own (the entry point a pipeline host uses), the logits and the log
probabilities, because a model that agreed on the hidden state and disagreed on the head would
still fail the zero-KL check it exists to pass.

The comparison is on BIT PATTERNS, not ``allclose``. The signed-zero case drives the final norm to
exact zero so the output carries both signed zeros, with a NaN planted inside the second packed
sequence; an equality that could not tell ``-0.0`` from ``+0.0``, or one NaN from another, would
pass that case while agreeing about nothing. The lane counts are asserted, so it cannot go quietly
vacuous.

A folder supplies two module-level names and imports the cases it owes:

``FIXTURES``
    Its ``_fixtures`` module -- the oracle, the placed model and the tiny checkpoint.
``FLAT_GAMMA``
    The final-norm weight that is an EXACT zero gain under this model's gamma convention. MiMo and
    GLM hold gamma plain and the op runs ``x_hat * gamma``, so it is ``0.0``; the Qwen families
    hold it zero-centred and the op runs ``(1 + w)``, so it is ``-1.0``. One number apart, and the
    two would agree about nothing if they were swapped -- which is why the value is per model and
    not a default here.
``LABEL``
    What the signed-zero case prints as the right-hand side of the comparison.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.tests.incumbent.stack import Stack

from ._ported_fixtures import bits


def _pair(fixtures, *, seed: int, flat_gamma: float, plant_nan: bool = False, flatten_final_norm: bool = False):
    """Both models, same weights, same tokens -> everything the host surface returns from each."""
    f = fixtures
    hf = f.tiny_hf()
    left, right = f.incumbent(hf), f.component(hf)
    f.mirror_weights(left, right, seed=seed)
    if flatten_final_norm:
        # An exact zero gain: the output is x_hat * 0.0, which keeps the SIGN of x_hat. That is the
        # whole reason this comparison reads integers.
        f.set_both(left, right, "lm.final_norm.weight", flat_gamma)
    ids = f.token_ids(left.cfg.vocab, seed=seed + 1)
    with torch.no_grad():
        le, re = left.embed_input_ids(ids), right.embed_input_ids(ids)
        if plant_nan:  # inside the SECOND packed sequence, so the first sequence stays finite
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
    """The half of the oracle guard that is the same for every port: two classes, two mechanisms.

    A table on one side and per-instance slots on the other. Each folder adds what its own rows
    are -- the mixer types, the MLP kinds, the row count -- because a guard that only checked the
    classes would pass on a port comparing the right tier against the wrong model.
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
    """BOTH dicts come back empty, and the hidden states still agree.

    A port that had reached for the mixture's MLP -- the only one in the tier that writes an aux
    entry -- would fail here rather than in a shape check three layers down, and a port that never
    threaded ``aux`` at all would pass this and fail the day a MoE row appeared, which is why the
    argument is passed rather than omitted.
    """
    lh, rh, laux, raux = _aux_run(fixtures)
    assert laux == raux == {}
    assert torch.equal(bits(lh), bits(rh))


def assert_aux_entries_are(fixtures, expected) -> None:
    """The rows that produce an aux entry wrote exactly ``expected``, bit-identically on both sides.

    ``aux`` is threaded and written IN PLACE, so a port that dropped it would score identically on
    the hidden state while writing nothing a trainer could read.
    """
    _, _, laux, raux = _aux_run(fixtures)
    assert set(laux) == set(raux) == set(expected)
    for name, scores in laux.items():
        assert torch.equal(bits(scores), bits(raux[name])), name


def test_no_row_writes_an_aux_entry_because_no_row_of_this_checkpoint_is_a_mixture(request):
    """The dense members of the Qwen3.5 family, where the emptiness is what "dense" means.

    It is not a statement about the tier: the SAME family ``Model`` at the 35B-A3B's config writes
    one router-scores entry per row, and that folder's parity file asserts exactly that.
    """
    assert_no_aux_entry_is_written(request.module.FIXTURES)
