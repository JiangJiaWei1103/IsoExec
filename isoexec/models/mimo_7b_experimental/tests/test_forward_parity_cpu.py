"""PROOF 2 (L0, CPU): the composed model and ``common.Stack`` are BITWISE the same forward.

Both sides resolve the same plain-torch references -- on a non-accelerator host that is the only
thing either tier can run -- so what is under test is the COMPOSITION: the row order, the two
residual seams, where the bias is added relative to the head view and the rotation, where the final
norm sits, what the head is handed and what the log-softmax divides. A rounding-schedule change
hides in exactly those places and in nothing a shape assertion would catch.

Both sides also run the SAME plain-``rms`` implementation at the three decoder norms, because MiMo's
gammas are not zero-centered and ``ops/reference.py`` states one implementation per convention.
Each tier asks for it the way that tier asks for anything -- the component tier through the
convention its ``RMSNorm`` was constructed with, the incumbent through ``reference_table``'s
``conventions`` argument -- and neither reaches a callable this folder wrote. See ``_fixtures`` and
``test_resolved_ops_cpu.py``.

The whole host-facing surface is compared, not just ``forward``: the embedding, the decoder, the
final-norm stage on its own (the entry point a pipeline host uses), the logits and the log
probabilities, because a model that agreed on the hidden state and disagreed on the head would
still fail the zero-KL check it exists to pass.

The comparison is on BIT PATTERNS, not ``allclose``. The last case drives the final norm to exact
zero so the output carries both signed zeros, with a NaN planted inside the second packed sequence;
an equality that could not tell ``-0.0`` from ``+0.0``, or one NaN from another, would pass that
case while agreeing about nothing. The lane counts are asserted, so it cannot go quietly vacuous.

Driving the gain to zero is where MiMo's norm convention shows up in a test rather than in prose:
the op computes ``x_hat * gamma``, so an exact zero gain is ``gamma = 0.0``. The same case on
Qwen3.5 sets the gamma to ``-1.0``, because that op computes ``x_hat * (1 + w)``. One number apart,
and the two would agree about nothing if they were swapped.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.tests.incumbent.stack import Stack
from isoexec.models.mimo_7b_experimental import Model

from . import _fixtures as F


def _pair(*, seed: int, plant_nan: bool = False, flatten_final_norm: bool = False):
    """Both models, same weights, same tokens -> everything the host surface returns from each."""
    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    F.mirror_weights(left, right, seed=seed)
    if flatten_final_norm:
        # MiMo's gamma is held PLAIN and the op runs ``x_hat * gamma``, so gamma = 0 is an exact
        # zero gain: the output is x_hat * 0.0, which keeps the SIGN of x_hat. That is the whole
        # reason this comparison reads integers.
        F.set_both(left, right, "lm.final_norm.weight", 0.0)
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
            f"-- all bit-identical between common.Stack and mimo_7b_experimental.Model"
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
    assert set(right.lm.layers[0].mixer.slots.resolved()) >= {"mm", "core", "qk_rope", "row_parallel"}
    # And they really are different mechanisms for the same rows: the incumbent's blocks are built
    # by a generic interpreter over a materialized layer table; this model's are ordinary Python.
    assert len(left.cfg.layers) == 2 and right.cfg.num_layers == 2
    assert [type(b.mixer).__name__ for b in right.lm.layers] == ["Attention", "Attention"]
    assert [type(b.mlp).__name__ for b in right.lm.layers] == ["MLP", "MLP"]


def test_neither_side_writes_an_aux_entry_because_no_row_produces_one():
    """``aux`` is threaded and written IN PLACE by the rows that produce one, and no MiMo row does.

    The assertion is that BOTH dicts come back empty. A port that had reached for the mixture's MLP
    -- the only one in the tier that writes an aux entry -- would fail here rather than in a shape
    check three layers down, and a port that never threaded ``aux`` at all would pass this and fail
    the day a MoE row appeared, which is why the argument is passed rather than omitted.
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


def test_the_bias_is_added_where_the_incumbent_adds_it():
    """The one stage of this row the Qwen folder never exercises, isolated.

    ``q + q_bias.view(heads, head_dim)`` happens AFTER the projection is viewed as heads and BEFORE
    the rotation. Adding it to the flat ``[T, heads*head_dim]`` output instead is the same numbers
    and the same shapes; adding it after the rotation is different numbers and the same shapes. The
    full-surface comparison above already covers it -- this names it, and checks the tensor the core
    is handed rather than only the row's output.
    """
    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    F.mirror_weights(left, right, seed=17)
    seen: dict[str, dict] = {"left": {}, "right": {}}

    def spy(where, inner):
        def core(q, k, v, *args, **kwargs):
            seen[where].update(q=q.clone(), k=k.clone(), v=v.clone())
            return inner(q, k, v, *args, **kwargs)

        return core

    left.lm.layers[0].mixer.core = spy("left", left.lm.layers[0].mixer.core)
    right.lm.layers[0].mixer.slots.core = spy("right", right.lm.layers[0].mixer.slots.core)
    ids = F.token_ids(left.cfg.vocab, seed=18)
    with torch.no_grad():
        left(left.embed_input_ids(ids), F.sequence())
        right(right.embed_input_ids(ids), F.sequence())
    for role in ("q", "k", "v"):
        assert torch.equal(F.bits(seen["left"][role]), F.bits(seen["right"][role])), role
    # v never rotates, so its bias is directly observable in the tensor the core receives.
    mixer = right.lm.layers[0].mixer
    assert seen["right"]["v"].shape == (9, mixer.kv_heads, mixer.head_dim)
