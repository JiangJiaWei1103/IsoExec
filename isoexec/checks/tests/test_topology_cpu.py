"""L0 (CPU) -- check 7: the topology envelope."""

from __future__ import annotations

import pytest

from isoexec.checks import Refusal
from isoexec.checks.topology import (
    ADMITTED,
    TOPOLOGY_PROOFS,
    Topology,
    check_topology,
    degrees_from_placement,
    resolved_topology,
)


def test_every_admitted_row_names_the_gate_that_proved_it():
    assert set(ADMITTED) == set(TOPOLOGY_PROOFS)
    assert all(TOPOLOGY_PROOFS[row] for row in ADMITTED)


def test_the_shipped_production_shapes_are_admitted():
    check_topology(Topology("megatron", "sm90", 4, 8, 1, 1, 1, 2))
    check_topology(Topology("vllm", "sm90", 8, 1, 1, 1, 1, 1))
    check_topology(Topology("eager", "sm90", 1, 1, 1, 1, 1, 1))


def test_data_parallelism_is_free():
    # The FSDP2 host's TP axis IS its expert-tensor axis (``placement_from_mesh``), so the TP=2 row
    # it can actually produce is the etp=2 one.
    for dp in (1, 2, 16):
        check_topology(Topology("fsdp2", "sm90", 2, 1, 2, 1, 1, dp))


def test_an_unproven_degree_refuses_naming_the_tuple_and_the_nearest_row():
    with pytest.raises(Refusal, match=r"topology: \(host, arch, tp, ep, etp, pp, cp\)=\('vllm', 'sm90', 3,"):
        check_topology(Topology("vllm", "sm90", 3, 1, 1, 1, 1, 1))
    with pytest.raises(Refusal, match="nearest admitted"):
        check_topology(Topology("megatron", "sm90", 8, 8, 1, 1, 1, 1))


def test_an_unknown_host_refuses():
    with pytest.raises(Refusal, match="unknown host"):
        resolved_topology("torchtitan", arch="sm90")


class _ServerArgs:
    """SGLang after ``__post_init__``: an A2A MoE backend has already set ep_size = tp_size."""

    tp_size = 2
    ep_size = 2
    pp_size = 1
    dp_size = 1


def test_sglangs_resolved_ep_is_read_not_the_request():
    topology = resolved_topology("sglang", arch="sm90", server_args=_ServerArgs())
    assert (topology.tp, topology.ep) == (2, 2)
    with pytest.raises(Refusal, match="topology"):
        check_topology(topology)


def test_sglang_tp4_gate_admits_only_the_proved_parallelism():
    args = _ServerArgs()
    args.tp_size, args.ep_size = 4, 1
    topology = resolved_topology("sglang", arch="sm90", server_args=args)
    assert topology.envelope == ("sglang", "sm90", 4, 1, 1, 1, 1)
    check_topology(topology)
    assert "--tp 4" in TOPOLOGY_PROOFS[topology.envelope][0]
    args.tp_size = 3
    with pytest.raises(Refusal, match="topology"):
        check_topology(resolved_topology("sglang", arch="sm90", server_args=args))


class _ParallelConfig:
    tensor_parallel_size = 4
    pipeline_parallel_size = 1
    data_parallel_size = 1
    enable_expert_parallel = False


class _VllmConfig:
    parallel_config = _ParallelConfig()


def test_vllm_topology_comes_from_the_resolved_parallel_config():
    topology = resolved_topology("vllm", arch="sm90", vllm_config=_VllmConfig())
    assert topology.envelope == ("vllm", "sm90", 4, 1, 1, 1, 1)
    check_topology(topology)


class _Axis:
    def __init__(self, size):
        self.size = size


class _Placement:
    tp = _Axis(2)
    ep = _Axis(1)
    dp = _Axis(4)


def test_the_placement_seam_defaults_the_axes_it_does_not_carry_yet():
    degrees = degrees_from_placement(_Placement())
    assert degrees == {"tp": 2, "ep": 1, "etp": 1, "pp": 1, "cp": 1, "dp": 4}


def test_only_one_source_may_be_given():
    with pytest.raises(Refusal, match="more than one source"):
        resolved_topology("vllm", arch="sm90", vllm_config=_VllmConfig(), placement=_Placement())
