"""L0 (CPU) -- check 7: the topology envelope."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from isoexec.checks import Refusal
from isoexec.checks.topology import (
    ADMITTED,
    ADMITTED_SP,
    QUALIFYING,
    TOPOLOGY_PROOFS,
    TOPOLOGY_PROOFS_SP,
    Topology,
    check_topology,
    degrees_from_placement,
    resolved_topology,
)

CAMPAIGN = "qualification:psc-bridges2/2026-09-17-parallelism/"


def axes(**degrees):
    """A framework-free placement: the trainer's own statement of its parallel degrees."""
    sp = degrees.pop("sp", False)
    return SimpleNamespace(sp=sp, **{name: SimpleNamespace(size=size) for name, size in degrees.items()})


def vllm(*, tp=1, pp=1, dp=1, pcp=1, dcp=1, expert_parallel=False, isoexec=None):
    """A resolved vLLM config, the shape ``resolved_topology`` reads an engine's degrees off."""
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            data_parallel_size=dp,
            enable_expert_parallel=expert_parallel,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
        ),
        additional_config={} if isoexec is None else {"isoexec": isoexec},
    )


def test_every_admitted_row_names_the_gate_that_proved_it():
    # ADMITTED is COMPUTED (`_rows(...) + _etp_rows(...)`), so "shrinks to empty" is a live path,
    # and two empty tables compare equal while `all()` over nothing is True.
    assert ADMITTED, "no admitted topology row; this proof has no subject"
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


def test_vllm_topology_comes_from_the_resolved_parallel_config():
    topology = resolved_topology("vllm", arch="sm90", vllm_config=vllm(tp=4))
    assert topology.envelope == ("vllm", "sm90", 4, 1, 1, 1, 1)
    check_topology(topology)


# The graduated shapes. Every one is five identical steps -- build the source, resolve it, check
# the envelope, admit it with no qualification flag, read back the campaign case that admitted it
# -- so they are one table and one body. The case id in each key IS the citation: it is how a
# reader finds the run whose evidence graduated the shape, and it is the only place that run is
# named.
GRADUATED = {
    # host, source, expected envelope, sp, the campaign cases whose evidence admitted it
    "vllm-tp2xpp2-C5-C7": ("vllm", dict(vllm_config=vllm(tp=2, pp=2)), ("vllm", "sm90", 2, 1, 1, 2, 1), False, ("C5", "C7")),
    "vllm-pp2-alone-I05": ("vllm", dict(vllm_config=vllm(pp=2)), ("vllm", "sm90", 1, 1, 1, 2, 1), False, ("I05",)),
    # The engine's EP is IsoExec's own dispatch over vLLM's EP group with vLLM's own switch OFF, so
    # the degree travels in additional_config["isoexec"]["engine_ep"]. Reading only
    # `enable_expert_parallel` would attest EP=1 and walk straight past these rows.
    "vllm-tp1xdp2xep2-engine-owned-I06": (
        "vllm", dict(vllm_config=vllm(dp=2, isoexec={"engine_ep": 2})), ("vllm", "sm90", 1, 2, 1, 1, 1), False,
        ("I06", "C17"),
    ),
    "vllm-tp2xdp2xep4-engine-owned-C16": (
        "vllm", dict(vllm_config=vllm(tp=2, dp=2, isoexec={"engine_ep": 4})), ("vllm", "sm90", 2, 4, 1, 1, 1), False,
        ("C16",),
    ),
    "vllm-tp2-sequence-parallel-O-ISP2": (
        "vllm", dict(vllm_config=vllm(tp=2, isoexec={"engine_sp": True})), ("vllm", "sm90", 2, 1, 1, 1, 1), True,
        ("O-ISP2",),
    ),
    "megatron-pp2-C12": ("megatron", dict(placement=axes(tp=1, pp=2)), ("megatron", "sm90", 1, 1, 1, 2, 1), False, ("C12",)),
    "megatron-cp2-T06": ("megatron", dict(placement=axes(tp=1, cp=2)), ("megatron", "sm90", 1, 1, 1, 1, 2), False, ("T06",)),
    "megatron-tp2-sequence-parallel-C17": (
        "megatron", dict(placement=axes(tp=2, ep=1, etp=2, dp=1, sp=True)), ("megatron", "sm90", 2, 1, 2, 1, 1), True,
        ("C17",),
    ),
    "megatron-tp2-sp-x-pp2-C1-C5": (
        "megatron", dict(placement=axes(tp=2, ep=1, etp=2, dp=1, pp=2, sp=True)), ("megatron", "sm90", 2, 1, 2, 2, 1),
        True, ("C1", "C5"),
    ),
}


@pytest.mark.parametrize("case", GRADUATED)
def test_a_graduated_shape_resolves_its_envelope_and_names_the_run_that_proved_it(case):
    host, source, envelope, sp, cases = GRADUATED[case]
    topology = resolved_topology(host, arch="sm90", **source)
    assert topology.envelope == envelope
    assert topology.sp is sp
    assert check_topology(topology) is topology, "a graduated row needs no qualification flag"
    proofs = TOPOLOGY_PROOFS_SP if sp else TOPOLOGY_PROOFS
    assert proofs[envelope] == tuple(CAMPAIGN + c for c in cases)
    # One table answers for a shape, never two: a row that graduated is no longer qualifying.
    assert envelope + (sp,) not in QUALIFYING


#: Degrees beyond every proved shape. Refused with the qualification flag ON, which is the point:
#: the flag admits the rows somebody is qualifying, not everything past the envelope.
BEYOND_THE_ENVELOPE = {
    "vllm-tp2xpp4": ("vllm", dict(vllm_config=vllm(tp=2, pp=4))),
    "vllm-tp4xdp2xep8": ("vllm", dict(vllm_config=vllm(tp=4, dp=2, isoexec={"engine_ep": 8}))),
    "megatron-cp4": ("megatron", dict(placement=axes(tp=1, cp=4))),
    "megatron-tp8-sp-x-pp4": ("megatron", dict(placement=axes(tp=8, ep=1, etp=8, dp=1, pp=4, sp=True))),
}


@pytest.mark.parametrize("case", BEYOND_THE_ENVELOPE)
def test_a_shape_no_run_has_proved_is_refused_even_under_the_qualification_flag(case):
    host, source = BEYOND_THE_ENVELOPE[case]
    with pytest.raises(Refusal):
        check_topology(resolved_topology(host, arch="sm90", **source), qualifying=True)


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("pcp,dcp", [(2, 1), (1, 2), (2, 2)])
def test_inference_cp_is_refused_instead_of_being_reported_as_cp_one(tp, pcp, dcp):
    with pytest.raises(Refusal, match="inference context parallelism is not supported"):
        check_topology(resolved_topology("vllm", arch="sm90", vllm_config=vllm(tp=tp, pcp=pcp, dcp=dcp)), qualifying=True)


@pytest.mark.parametrize("tp", [1, 2])
def test_no_inference_cp_row_can_be_enabled_by_the_qualification_switch(tp):
    rows = [*ADMITTED, *ADMITTED_SP, *(row[:-1] for row in QUALIFYING)]
    # "no vllm row carries cp != 1" is free if there are no vllm rows at all.
    assert [row for row in rows if row[0] == "vllm"], "no vllm row in any table; nothing to refuse"
    assert not [row for row in rows if row[0] == "vllm" and row[6] != 1]
    with pytest.raises(Refusal):
        check_topology(Topology("vllm", "sm90", tp, 1, 1, 1, 2, 1), qualifying=True)


class _Axis:
    def __init__(self, size):
        self.size = size


class _PartialPlacement:
    """A placement carrying only the axes the trainer has always carried."""

    tp = _Axis(2)
    ep = _Axis(1)
    dp = _Axis(4)


def test_the_placement_seam_defaults_the_axes_it_does_not_carry_yet():
    degrees = degrees_from_placement(_PartialPlacement())
    assert degrees == {"tp": 2, "ep": 1, "etp": 1, "pp": 1, "cp": 1, "dp": 4}


def test_sequence_parallelism_is_its_own_admission_dimension():
    """A TP row proved with the replicated residual stream does not admit the sequence-sharded one."""
    plain = resolved_topology("megatron", arch="sm90", placement=_PartialPlacement())
    assert plain.sp is False and check_topology(plain) is plain  # (2,1,1,1,1) is an admitted TP row

    # TP=8 + SP: no run has proved the sequence-sharded stream at this degree.
    sp = resolved_topology("megatron", arch="sm90", placement=axes(tp=8, ep=1, etp=8, dp=1, sp=True))
    assert sp.sp is True and sp.envelope == ("megatron", "sm90", 8, 1, 8, 1, 1)
    assert sp.envelope in ADMITTED  # ... the same envelope IS admitted without SP
    with pytest.raises(Refusal, match="WITH sequence parallelism"):
        check_topology(sp)
    # only the framework-free placement can state it
    assert resolved_topology("vllm", arch="sm90", vllm_config=vllm(tp=4)).sp is False


def test_qualifying_rows_are_admitted_only_when_the_host_declares_a_qualification_run(capsys):
    # TP=2 + SP x PP=2 x CP=2: under qualification by composite C8.
    sp = resolved_topology("megatron", arch="sm90", placement=axes(tp=2, ep=1, etp=2, dp=1, pp=2, cp=2, sp=True))
    assert sp.envelope + (True,) in QUALIFYING and sp.envelope not in ADMITTED_SP
    with pytest.raises(Refusal, match="under qualification"):
        check_topology(sp)
    assert check_topology(sp, qualifying=True) is sp
    assert "[ISOEXEC-TOPOLOGY] QUALIFYING" in capsys.readouterr().out


def test_graduated_rows_carry_their_evidence_and_left_the_qualifying_table():
    """A campaign row graduates WITH the evidence ID of the attempt that passed, and a graduated
    row is no longer a qualifying one (one table answers for a shape, never two)."""
    # `ADMITTED_SP = frozenset(TOPOLOGY_PROOFS_SP)`, so the equality is near-tautological and the
    # `all()` is True on an empty mapping; the content is what has to be there.
    assert TOPOLOGY_PROOFS_SP, "no SP topology proof; this proof has no subject"
    assert set(ADMITTED_SP) == set(TOPOLOGY_PROOFS_SP) and all(TOPOLOGY_PROOFS_SP.values())
    campaign = [
        proof
        for proofs in (*TOPOLOGY_PROOFS_SP.values(), *TOPOLOGY_PROOFS.values())
        for proof in proofs
        if proof.startswith(CAMPAIGN)
    ]
    assert campaign and all(proof.rsplit("/", 1)[-1] for proof in campaign)
    assert QUALIFYING, "no qualifying row; 'a graduated row is no longer qualifying' has no subject"
    for key in QUALIFYING:
        assert key[:-1] not in (ADMITTED_SP if key[-1] else ADMITTED), key


def test_only_one_source_may_be_given():
    with pytest.raises(Refusal, match="more than one source"):
        resolved_topology("vllm", arch="sm90", vllm_config=vllm(tp=4), placement=_PartialPlacement())


def test_an_engine_without_an_isoexec_block_attests_the_plain_degrees():
    """``additional_config`` may be absent entirely; that is EP=1, not a crash."""
    plain = SimpleNamespace(parallel_config=vllm(dp=2).parallel_config, additional_config=None)
    assert resolved_topology("vllm", arch="sm90", vllm_config=plain).envelope == ("vllm", "sm90", 1, 1, 1, 1, 1)
