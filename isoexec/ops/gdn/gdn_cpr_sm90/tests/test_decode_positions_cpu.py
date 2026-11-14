"""The GDN benchmark separates slot order from open-chunk positions."""

import pytest

from isoexec.ops.gdn.gdn_cpr_sm90.tests.bench_decode_late_gpu import prefix_lengths


def test_synchronized_positions_start_at_a_chunk_boundary():
    assert prefix_lengths(219,False)==[64]*219


@pytest.mark.parametrize("n",[64,219,493])
def test_mixed_positions_visit_every_position_without_sorting_the_requests(n):
    positions=[length%64 for length in prefix_lengths(n,True)]
    assert sorted(positions[:64])==list(range(64))
    counts=[positions.count(j) for j in range(64)]
    assert max(counts)-min(counts)<=1
    assert positions!=sorted(positions) and positions!=sorted(positions,reverse=True)
