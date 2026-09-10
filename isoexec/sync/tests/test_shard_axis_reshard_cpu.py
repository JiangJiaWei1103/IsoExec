"""ShardAxis-driven reshard, declared synced buffers, TieDecl-aware emission (00 A5 item 11)."""

import pytest
import torch

from isoexec.schema import (
    ShardAxis,
    TieDecl,
    col,
    expert,
    replicated,
)
from isoexec.sync import native_weight_sync as ws


def _shards(full, axis, tp):
    return [ws.shard_for_rank(full, axis, tp, r) for r in range(tp)]


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("kind,dim", [("col", 0), ("row", 1)])
def test_split_then_gather_round_trips_with_megatron_convention(kind, dim, stride):
    full = torch.arange(8 * 8, dtype=torch.int32).reshape(8, 8)
    axis = ShardAxis(kind, dim, stride=stride)
    shards = _shards(full, axis, 2)
    assert torch.equal(ws.full_from_shards(shards, axis), full)
    # matches the attribute-driven path exactly
    for r, s in enumerate(shards):
        assert torch.equal(s, ws._split_full_to_shard(full, dim, stride, 2, r))


def test_reshard_by_axis_from_shards_to_smaller_tp():
    full = torch.arange(16 * 4, dtype=torch.int32).reshape(16, 4)
    axis = col(stride=2)
    src = _shards(full, axis, 4)
    for r in range(2):
        got = ws.reshard_by_shard_axis(src[r], axis, 4, 2, shards=src, dst_rank=r)
        assert torch.equal(got, ws.shard_for_rank(full, axis, 2, r))
    whole = ws.reshard_by_shard_axis(src[0], axis, 4, 1, shards=src)
    assert torch.equal(whole, full)
    with pytest.raises(ValueError, match="needs src_group"):
        ws.reshard_by_shard_axis(src[0], axis, 4, 1)
    with pytest.raises(ValueError, match="shards for src_tp"):
        ws.reshard_by_shard_axis(src[0], axis, 4, 1, shards=src[:2])


def test_replicated_expert_and_below_units_pass_through():
    t = torch.ones(4, 4)
    assert ws.reshard_by_shard_axis(t, replicated(), 4, 1) is t
    assert ws.reshard_by_shard_axis(t, expert(), 4, 1) is t
    kv = torch.arange(2 * 3, dtype=torch.int32).reshape(2, 3)  # 2 kv heads at TP=4 -> whole units replicate
    assert ws.shard_for_rank(kv, col(units=1), 4, 3) is kv
    with pytest.raises(ValueError, match="cannot split"):
        ws.shard_for_rank(kv, col(), 4, 3)
    with pytest.raises(ValueError, match="needs a dim"):
        ws.shard_for_rank(kv, ShardAxis("col"), 2, 0)
    with pytest.raises(ValueError, match="is not one of"):
        ws.shard_for_rank(kv, ShardAxis("diagonal", 0), 2, 0)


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
    named = [("lm.head.weight", 1), ("lm.embed.weight", 2), ("other", 3)]
    assert list(ws.filter_tied(named, ties)) == [("lm.embed.weight", 2), ("other", 3)]
    explicit = (TieDecl("lm.embed.weight", ("lm.head.weight",), owner="lm.head.weight"),)
    assert ws.tie_owner("lm.embed.weight", explicit) == "lm.head.weight"
    with pytest.raises(ValueError, match="not a member"):
        ws.tie_owner("lm.embed.weight", (TieDecl("lm.embed.weight", ("lm.head.weight",), owner="x"),))
