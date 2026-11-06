"""Expert data parallelism: which EP degrees tile a TP x DP mesh, and what the live mesh must show."""

from __future__ import annotations

import pytest

from isoexec.ops.moe.expert_parallel import ep_routing_census
from isoexec.runtimes import parallel as P


def test_ep_equal_to_tp_times_dp_is_one_replica_per_shard():
    assert P.expert_data_parallel_degree(2, 2, 4) == 1  # composite C2: the mesh every EP gate ran on
    assert P.expert_data_parallel_degree(2, 1, 2) == 1
    assert P.expert_data_parallel_degree(1, 4, 4) == 1
    assert P.expert_data_parallel_degree(2, 2, 1) == 1  # no expert parallelism: nothing to replicate


def test_a_smaller_ep_that_tiles_the_mesh_with_whole_tp_groups_replicates_shards():
    assert P.expert_data_parallel_degree(2, 2, 2) == 2  # case T12: each DP replica is its own EP group
    assert P.expert_data_parallel_degree(2, 4, 4) == 2
    assert P.expert_data_parallel_degree(1, 4, 2) == 2


@pytest.mark.parametrize("tp, dp, ep", [(2, 2, 3), (4, 2, 2), (2, 3, 4), (2, 2, 8)])
def test_an_ep_that_splits_a_tp_group_or_does_not_tile_the_mesh_refuses(tp, dp, ep):
    with pytest.raises(P.ShardError, match="union of whole TP groups"):
        P.expert_data_parallel_degree(tp, dp, ep)


def test_the_live_mesh_must_agree_and_an_unproved_degree_needs_a_qualification_run():
    ok = dict(expert_dp=2, live_expert_dp=2, ep_group_ranks=[0, 1], tp_group_ranks=[0, 1])
    assert P.expert_data_parallel_refusal(**ok, qualifying=True) is None
    # two replicas per shard GRADUATED (campaign case C9 passed): no qualification flag needed
    assert P.EXPERT_DP_PROVEN == {
        2: "qualification:psc-bridges2/2026-09-17-parallelism/C9"
    }
    assert P.expert_data_parallel_refusal(**ok, qualifying=False) is None
    # a degree no run has proved is still admitted only inside a qualification run
    four = dict(expert_dp=4, live_expert_dp=4, ep_group_ranks=[0, 1], tp_group_ranks=[0, 1])
    assert "under qualification" in P.expert_data_parallel_refusal(**four, qualifying=False)
    assert P.expert_data_parallel_refusal(**four, qualifying=True) is None
    assert "different mesh" in P.expert_data_parallel_refusal(**{**ok, "live_expert_dp": 1}, qualifying=True)
    # an EP group {0, 2} that holds one rank of each TP group: TP peers 0 and 1 would dispatch apart
    assert "does not contain this rank's TP group" in P.expert_data_parallel_refusal(
        **{**ok, "ep_group_ranks": [0, 2]}, qualifying=True
    )
    # one replica per shard is the qualified mesh: nothing to refuse, qualification run or not
    assert P.expert_data_parallel_refusal(1, 1, [0, 1, 2, 3], [0, 1], qualifying=False) is None


def test_the_census_names_its_ep_group():
    line = ep_routing_census([3, 5], [2, 6], ep_rank=0, ep=2, emit=False, group="g2")
    assert line.endswith("routes_received=[2, 6] group=g2") or " group=g2" in line
    assert " group=" not in ep_routing_census([1, 1], [1, 1], ep_rank=0, ep=2, emit=False)
