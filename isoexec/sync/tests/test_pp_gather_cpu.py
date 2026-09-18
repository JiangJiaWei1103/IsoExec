"""The pipeline weight gather's lockstep schedule (sync/pp_gather): pure, no process group."""

import pytest

from isoexec.runtimes.parallel import ShardError
from isoexec.sync.pp_gather import agreed_destination, destination_identity, stage_schedule


def test_schedule_walks_stages_in_order_and_keeps_each_stream_order():
    s0 = [("lm.embed.weight", "bfloat16", [8, 4]), ("layers.0.w", "bfloat16", [4, 4])]
    s1 = [("layers.1.w", "bfloat16", [4, 4]), ("lm.head.weight", "bfloat16", [8, 4])]
    assert stage_schedule([s0, s1]) == [
        (0, "lm.embed.weight", "bfloat16", [8, 4]),
        (0, "layers.0.w", "bfloat16", [4, 4]),
        (1, "layers.1.w", "bfloat16", [4, 4]),
        (1, "lm.head.weight", "bfloat16", [8, 4]),
    ]


def test_schedule_refuses_a_name_advertised_by_two_stages():
    with pytest.raises(ShardError, match="advertised by stages 0 and 1"):
        stage_schedule([[("w", "bfloat16", [1])], [("w", "bfloat16", [1])]])


def test_schedule_normalises_shapes_to_ints():
    (row,) = stage_schedule([[("w", "torch.float32", (2, 3))]])
    assert row == (0, "w", "torch.float32", [2, 3]) and all(isinstance(d, int) for d in row[3])


def _dst(tp_size, tp_rank):
    from isoexec import api
    from isoexec.schema.run import PlacementSpec

    spec = PlacementSpec(tp=tp_size, ep=1, dp=1, leaves=8, leaf_dtype="bf16", side="engine", etp=tp_size)
    return api.destination(spec, rank=tp_rank)


def test_pipeline_peers_that_cut_for_one_destination_agree():
    peers = [destination_identity(_dst(2, 1)), destination_identity(_dst(2, 1))]
    assert agreed_destination(peers) == (2, 1, 1, 0, 2, 1)


def test_pipeline_peers_that_cut_for_different_engine_tp_ranks_refuse():
    """Trainer TP1 x PP2 against an engine TP2 under the local layout: global ranks 0 and 1 are
    pipeline peers and pair with engine TP ranks 0 and 1. Stage 0 cut for rank 0 must not be forwarded
    to engine rank 1 -- the digest would match and the weights would be wrong."""
    peers = [destination_identity(_dst(2, 0)), destination_identity(_dst(2, 1))]
    with pytest.raises(ShardError, match="different destination ranks"):
        agreed_destination(peers)
