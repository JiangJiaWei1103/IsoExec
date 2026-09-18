"""The pipeline weight gather's lockstep schedule (sync/pp_gather): pure, no process group."""

import pytest

from isoexec.runtimes.parallel import ShardError
from isoexec.sync.pp_gather import stage_schedule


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
