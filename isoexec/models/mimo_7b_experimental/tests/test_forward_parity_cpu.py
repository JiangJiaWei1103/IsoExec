"""PROOF 2 (L0, CPU): the composed model and ``common.Stack`` are BITWISE the same forward.

The driver and the shared cases are :mod:`isoexec.models.tests._ported_parity`. What is MiMo's
about this composition is where the bias is added relative to the head view and the rotation --
isolated in the last case below -- and the norm convention.

Both sides run the SAME plain-``rms`` implementation at the three decoder norms, because MiMo's
gammas are not zero-centered and ``ops/reference.py`` states one implementation per convention.
Each tier asks for it the way that tier asks for anything -- the component tier through the
convention its ``RMSNorm`` was constructed with, the incumbent through ``reference_table``'s
``conventions`` argument -- and neither reaches a callable this folder wrote. See ``_fixtures`` and
``test_resolved_ops_cpu.py``.
"""

from __future__ import annotations

import torch

from isoexec.models.mimo_7b_experimental import Model
from isoexec.models.tests._ported_parity import (  # noqa: F401  (the cases this folder owes)
    assert_no_aux_entry_is_written,
    assert_two_mechanisms,
    test_every_host_stage_is_bit_identical_to_the_incumbent,
    test_signed_zeros_and_nans_agree_bit_for_bit,
    test_the_bit_comparator_sees_what_allclose_cannot,
)

from . import _fixtures as F

FIXTURES = F
#: MiMo's gamma is held PLAIN and the op runs ``x_hat * gamma``, so gamma = 0 is the exact zero gain.
FLAT_GAMMA = 0.0
LABEL = "mimo_7b_experimental.Model"


def test_the_parity_oracle_is_not_comparing_a_model_against_itself():
    """A guard on the proof: these are two different classes over two different mechanisms."""
    hf = F.tiny_hf()
    left, right = F.incumbent(hf), F.component(hf)
    assert_two_mechanisms(left, right, Model)
    assert set(right.lm.layers[0].mixer.slots.resolved()) >= {"mm", "core", "qk_rope", "row_parallel"}
    # And they really are different mechanisms for the same rows: the incumbent's blocks are built
    # by a generic interpreter over a materialized layer table; this model's are ordinary Python.
    assert len(left.cfg.layers) == 2 and right.cfg.num_layers == 2
    assert [type(b.mixer).__name__ for b in right.lm.layers] == ["Attention", "Attention"]
    assert [type(b.mlp).__name__ for b in right.lm.layers] == ["MLP", "MLP"]


def test_neither_side_writes_an_aux_entry_because_no_row_produces_one():
    """``aux`` is threaded and written IN PLACE by the rows that produce one, and no MiMo row does."""
    assert_no_aux_entry_is_written(F)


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
