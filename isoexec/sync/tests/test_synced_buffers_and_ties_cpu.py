"""Declared synced buffers and TieDecl-aware emission (00 A5 item 11)."""

import pytest

from isoexec.schema import TieDecl
from isoexec.sync import weights as ws


def test_declared_synced_buffers():
    assert ws.is_synced_buffer("decoder.layers.3.mlp.router.expert_bias")
    assert not ws.is_synced_buffer("decoder.layers.3.mlp.router.expert_bias", declared=())
    assert ws.is_synced_buffer("lm.layers.3.mlp.router.expert_bias", declared=("mlp.router.expert_bias",))
    assert ws.is_synced_buffer("lm.layers.3.mixer.A_log", declared=("lm.layers.3.mixer.A_log",))
    assert not ws.is_synced_buffer("lm.layers.3.mixer.rope_cache", declared=("mlp.router.expert_bias",))


def test_tie_owner_emits_once():
    ties = (TieDecl("lm.embed.weight", ("lm.head.weight", "mtp.0.embed.weight")),)
    assert ws.tie_owner("lm.embed.weight", ties) == "lm.embed.weight"
    assert ws.tie_owner("lm.head.weight", ties) == "lm.embed.weight"
    assert ws.tie_owner("lm.layers.0.mixer.q", ties) is None
    assert ws.emits_under_ties("lm.embed.weight", ties) and not ws.emits_under_ties("lm.head.weight", ties)
    explicit = (TieDecl("lm.embed.weight", ("lm.head.weight",), owner="lm.head.weight"),)
    assert ws.tie_owner("lm.embed.weight", explicit) == "lm.head.weight"
    with pytest.raises(ValueError, match="not a member"):
        ws.tie_owner("lm.embed.weight", (TieDecl("lm.embed.weight", ("lm.head.weight",), owner="x"),))
