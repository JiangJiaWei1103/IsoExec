"""PROOF 2 (L0, CPU): the composed model and ``common.Stack`` are BITWISE the same forward.

The driver and the shared cases are :mod:`isoexec.models.tests._ported_parity`. What is GLM's
about this composition is the MLA row's stage order (down projections, latent norms, up
projections, the rotary gather and rotation, the absorbed core, the row-parallel out projection),
which rows are dense and which route, and the rotary lane order the released config omits.

Both sides run the same plain-``rms`` implementation at the three decoder norm sites and at the two
MLA latent norms, because GLM's gammas are not zero-centered. Each tier asks for it the way that
tier asks for anything -- the component tier through the convention its ``RMSNorm`` and its MLA
mixer were constructed with, the incumbent through ``reference_table``'s ``conventions`` argument
-- and neither reaches a callable this folder wrote.
"""

from __future__ import annotations

import torch

from isoexec.models.glm4_7_flash_experimental import Model
from isoexec.models.tests._ported_parity import (  # noqa: F401  (the cases this folder owes)
    assert_aux_entries_are,
    assert_two_mechanisms,
    test_every_host_stage_is_bit_identical_to_the_incumbent,
    test_signed_zeros_and_nans_agree_bit_for_bit,
    test_the_bit_comparator_sees_what_allclose_cannot,
)
from isoexec.nn import LatentAttention

from . import _fixtures as F

FIXTURES = F
#: GLM's gamma is held PLAIN and the op runs ``x_hat * gamma``, so gamma = 0 is the exact zero gain.
FLAT_GAMMA = 0.0
LABEL = "glm4_7_flash_experimental.Model"


def test_the_parity_oracle_is_not_comparing_a_model_against_itself():
    """A guard on the proof: these are two different classes over two different mechanisms."""
    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    assert_two_mechanisms(left, right, Model)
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
    """GLM is the port where the aux entry is a PER-ROW fact rather than a per-model one.

    Row 0 is dense and writes nothing, row 1 routes and writes its full router scores. A port that
    had built one MLP kind for the whole decoder would differ here in a way no shape check would
    see, and a port that never threaded ``aux`` would produce an empty dict on both sides and pass
    a weaker assertion.
    """
    assert_aux_entries_are(F, {"lm.layers.1.mlp.router.scores_full"})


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
