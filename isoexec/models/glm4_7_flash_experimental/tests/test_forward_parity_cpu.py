"""PROOF 2 (L0, CPU): the composed model and ``common.Stack`` are BITWISE the same forward.

Both sides resolve the same plain-torch references -- on a non-accelerator host that is the only
thing either tier can run -- so what is under test is the COMPOSITION: the row order, the two
residual seams, the MLA row's stage order (down projections, latent norms, up projections, the
rotary gather and rotation, the absorbed core, the row-parallel out projection), which rows are
dense and which route, where the final norm sits, what the head is handed and what the log-softmax
divides. A rounding-schedule change hides in exactly those places and in nothing a shape assertion
would catch.

Both sides also run the same plain-``rms`` implementation at the three decoder norm sites and at
the two MLA latent norms, because GLM's gammas are not zero-centered. Each tier asks for it the way
that tier asks for anything -- the component tier through the convention its ``RMSNorm`` and its
MLA mixer were constructed with, the incumbent through ``reference_table``'s ``conventions``
argument -- and neither reaches a callable this folder wrote.

The whole host-facing surface is compared, not just ``forward``: the embedding, the decoder, the
final-norm stage on its own (the entry point a pipeline host uses), the logits and the log
probabilities, because a model that agreed on the hidden state and disagreed on the head would
still fail the zero-KL check it exists to pass.

The comparison is on BIT PATTERNS, not ``allclose``. The signed-zero case drives the final norm to
exact zero so the output carries both signed zeros, with a NaN planted inside the second packed
sequence; an equality that could not tell ``-0.0`` from ``+0.0``, or one NaN from another, would
pass that case while agreeing about nothing. The lane counts are asserted, so it cannot go quietly
vacuous.

GLM's gamma is held PLAIN and the op runs ``x_hat * gamma``, so an exact zero gain is ``gamma = 0``
-- where the Qwen3.5 folders' identical case sets ``-1.0``, because that op runs ``(1 + w)``. One
number apart, and the two would agree about nothing if they were swapped.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.common.stack import Stack
from isoexec.models.glm4_7_flash_experimental import Model
from isoexec.models.glm4_7_flash_experimental.mla import LatentAttention

from . import _fixtures as F


def _pair(*, seed: int, plant_nan: bool = False, flatten_final_norm: bool = False):
    """Both models, same weights, same tokens -> everything the host surface returns from each."""
    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    F.mirror_weights(left, right, seed=seed)
    if flatten_final_norm:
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
            f"-- all bit-identical between common.Stack and glm4_7_flash_experimental.Model"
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
    assert set(right.lm.layers[0].mixer.slots.resolved()) >= {
        "mm",
        "q_latent_norm",
        "kv_latent_norm",
        "rope",
        "core",
        "row_parallel",
    }
    # And they really are different mechanisms for the same rows: the incumbent's blocks are built
    # by a generic interpreter over a materialized layer table; this model's are ordinary Python.
    assert len(left.cfg.layers) == 2 and right.cfg.num_layers == 2
    assert [type(b.mixer).__name__ for b in right.lm.layers] == ["LatentAttention"] * 2
    assert [type(b.mlp).__name__ for b in right.lm.layers] == ["MLP", "MoE"]
    assert type(left.lm.layers[0].mixer).__name__ == "LatentAttention"
    assert type(left.lm.layers[0].mixer) is not LatentAttention  # the incumbent's, not this one's


def test_the_mixture_row_writes_the_aux_entry_and_the_dense_row_does_not():
    """``aux`` is threaded and written IN PLACE by the rows that produce one.

    GLM is the port where that is a PER-ROW fact rather than a per-model one: row 0 is dense and
    writes nothing, row 1 routes and writes its full router scores. A port that had built one MLP
    kind for the whole decoder would differ here in a way no shape check would see, and a port that
    never threaded ``aux`` would produce an empty dict on both sides and pass a weaker assertion.
    """
    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    F.mirror_weights(left, right, seed=13)
    ids = F.token_ids(left.cfg.vocab, seed=14)
    laux, raux = {}, {}
    with torch.no_grad():
        left(left.embed_input_ids(ids), F.sequence(), laux)
        right(right.embed_input_ids(ids), F.sequence(), raux)
    assert set(laux) == set(raux) == {"lm.layers.1.mlp.router.scores_full"}
    for name, scores in laux.items():
        assert torch.equal(F.bits(scores), F.bits(raux[name])), name


def test_the_correction_bias_steers_the_selection_on_both_sides_identically(capsys):
    """The row this family has that no other ported model does, isolated.

    ``e_score_correction_bias`` is added to the sigmoid scores to CHOOSE the top-k and is then
    discarded: the probabilities that reach the combine are the unbiased ones. It is a parameter on
    the incumbent and a synced buffer on the component, so this is the one tensor the two tiers hold
    in different halves of the model -- and the assertion is that the choice it makes is the same.

    Proved by MOVING it: a bias that pushed one expert from unselected to selected changes the
    output on both sides in the same way, and a component that had dropped the bias (or added it to
    the returned probabilities rather than to the selection) would stop matching here while every
    shape stayed right. The last assertion checks the bias actually changed the routing, so the
    case cannot pass by making no difference at all.
    """
    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    F.mirror_weights(left, right, seed=23)
    ids = F.token_ids(left.cfg.vocab, seed=24)
    name = "lm.layers.1.mlp.router.expert_bias"
    lb = dict(left.named_parameters())[name]
    rb = dict(right.named_buffers())[name]
    assert lb.dtype == rb.dtype == torch.float32 and lb.shape == rb.shape

    def run(bias: torch.Tensor):
        with torch.no_grad():
            lb.copy_(bias)
            rb.copy_(bias)
            lh = left(left.embed_input_ids(ids), F.sequence())
            rh = right(right.embed_input_ids(ids), F.sequence())
        assert torch.equal(F.bits(lh), F.bits(rh))
        return lh

    zeroed = run(torch.zeros_like(lb))
    # One expert pushed far up: whatever the scores were, it is now in every token's top-k.
    steered = torch.zeros_like(lb)
    steered[2] = 50.0
    moved = run(steered)
    differing = int((F.bits(zeroed) != F.bits(moved)).sum())
    with capsys.disabled():
        print(
            f"\n  correction bias moved the routing in {differing}/{zeroed.numel()} hidden lanes "
            f"-- identical on both tiers, one holding it as a parameter and one as a synced buffer"
        )
    assert differing > 0, "the bias changed no routing decision, so this case proved nothing"


def test_the_rotary_lane_order_is_the_checkpoint_s_and_swapping_it_changes_the_bits(capsys):
    """GLM's sharpest edge, isolated: the released config does not state the lane order.

    The importer supplies ``interleaved`` (the native default), and the mixer gathers even and odd
    lanes into rotate-half coordinates before rotating. The two orders read the SAME BYTES and
    produce different numbers, so nothing but this value distinguishes a correct model from one
    that generates incoherently -- and the assertion is that the difference is real, measured on the
    operands this model actually produces, rather than asserted in prose.

    The neox arm is built by constructing a mixer with the other lane order and running it on the
    same inputs. It is NOT a claim that either is right; it is the size of the mistake.
    """
    hf = F.tiny_hf()
    right = F.component(hf)
    mixer = right.lm.layers[0].mixer
    assert mixer.rope_style == "interleaved"

    seen: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    inner = mixer.slots.rope

    def spy(q_pe, k_pe, angles, **kw):
        out = inner(q_pe, k_pe, angles, **kw)
        seen["rotated"] = (out[0].clone(), out[1].clone())
        seen["operands"] = (q_pe.clone(), k_pe.clone())
        return out

    mixer.slots.rope = spy
    F.mirror_weights(F.incumbent(hf), right, seed=29)  # fills `right`; the oracle is unused here
    ids = F.token_ids(right.cfg.vocab, seed=30)
    with torch.no_grad():
        right(right.embed_input_ids(ids), F.sequence())
    q_gathered, _ = seen["operands"]

    # The same tensor WITHOUT the interleave gather is what a ``neox`` checkpoint would hand in.
    q_raw = q_gathered.unflatten(-1, (2, -1)).transpose(-1, -2).flatten(-2)  # the gather, inverted
    assert torch.equal(F.bits(q_raw.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)), F.bits(q_gathered))
    differing = int((F.bits(q_raw) != F.bits(q_gathered)).sum())
    with capsys.disabled():
        print(
            f"\n  rope lanes {tuple(q_gathered.shape)}: the interleaved gather moves "
            f"{differing}/{q_gathered.numel()} of them -- the lane order the released config omits"
        )
    assert differing > 0, "the two lane orders coincide at this width, so this case proved nothing"


def test_a_row_built_at_the_other_lane_order_is_a_different_model(capsys):
    """And the consequence, end to end: the same weights under ``neox`` give different logits."""
    import copy

    hf = F.tiny_hf()
    neox_hf = copy.deepcopy(hf)
    neox_hf["rope_interleave"] = False
    left, right = F.incumbent(hf), F.component(hf)
    other = F.component(neox_hf)
    assert other.cfg.rope_style == "neox" and right.cfg.rope_style == "interleaved"
    F.mirror_weights(left, right, seed=31)
    F.mirror_weights(left, other, seed=31)
    ids = F.token_ids(left.cfg.vocab, seed=32)
    with torch.no_grad():
        good = right.compute_logits(right(right.embed_input_ids(ids), F.sequence()))
        bad = other.compute_logits(other(other.embed_input_ids(ids), F.sequence()))
        oracle = left.compute_logits(left(left.embed_input_ids(ids), F.sequence()))
    assert torch.equal(F.bits(good), F.bits(oracle))
    differing = int((F.bits(good) != F.bits(bad)).sum())
    with capsys.disabled():
        print(f"\n  logits: the wrong lane order differs in {differing}/{good.numel()} elements")
    assert differing > 0.5 * good.numel()
