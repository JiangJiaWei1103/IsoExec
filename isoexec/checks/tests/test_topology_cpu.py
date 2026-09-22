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


def test_unlisted_megatron_and_vllm_degrees_are_allowed_but_unverified(capsys):
    for topology in (
        Topology("vllm", "sm90", 3, 1, 1, 1, 1, 1),
        Topology("megatron", "sm90", 8, 8, 1, 1, 1, 1),
    ):
        assert check_topology(topology) is topology
        assert topology.envelope not in ADMITTED
    assert "ADMITTED_UNVERIFIED_UNLISTED" in capsys.readouterr().out


@pytest.mark.parametrize("topology", [
    Topology("vllm", "sm90", 1, 1, 1, 1, 1, 1, sp=True),
    Topology("megatron", "sm90", 1, 1, 1, 1, 1, 1, sp=True),
    Topology("vllm", "sm90", 2, 1, 1, 1, 2, 1),
    Topology("vllm", "sm90", 2, 1, 2, 1, 1, 1),
    Topology("megatron", "sm90", 2, 2, 1, 1, 2, 1),
    Topology("megatron", "sm90", 2, 1, 1, 1, 4, 1),
    Topology("vllm", "sm90", 0, 1, 1, 1, 1, 1),
])
def test_unverified_policy_does_not_bypass_hard_feature_refusals(topology):
    with pytest.raises(Refusal, match="topology"):
        check_topology(topology)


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
    prefill_context_parallel_size = 1
    decode_context_parallel_size = 1


class _VllmConfig:
    parallel_config = _ParallelConfig()
    additional_config: dict = {}


def test_vllm_topology_comes_from_the_resolved_parallel_config():
    topology = resolved_topology("vllm", arch="sm90", vllm_config=_VllmConfig())
    assert topology.envelope == ("vllm", "sm90", 4, 1, 1, 1, 1)
    check_topology(topology)


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("pcp,dcp", [(2, 1), (1, 2), (2, 2)])
def test_inference_cp_is_refused_instead_of_being_reported_as_cp_one(tp, pcp, dcp):
    from types import SimpleNamespace

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
        ),
        additional_config={},
    )
    with pytest.raises(Refusal, match="inference context parallelism is not supported"):
        check_topology(resolved_topology("vllm", arch="sm90", vllm_config=config), qualifying=True)


@pytest.mark.parametrize("tp", [1, 2])
def test_no_inference_cp_row_can_be_enabled_by_the_qualification_switch(tp):
    from isoexec.checks.topology import ADMITTED_SP, QUALIFYING

    rows = [*ADMITTED, *ADMITTED_SP, *(row[:-1] for row in QUALIFYING)]
    assert not [row for row in rows if row[0] == "vllm" and row[6] != 1]
    with pytest.raises(Refusal):
        check_topology(Topology("vllm", "sm90", tp, 1, 1, 1, 2, 1), qualifying=True)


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


class _SpPlacement:
    tp = _Axis(2)
    ep = _Axis(1)
    etp = _Axis(2)
    dp = _Axis(1)
    sp = True


def test_sequence_parallelism_is_its_own_admission_dimension():
    """A TP proof for the replicated layout does not prove SP, even when SP may run."""
    plain = resolved_topology("megatron", arch="sm90", placement=_Placement())
    assert plain.sp is False and check_topology(plain) is plain  # (2,1,1,1,1) is an admitted TP row
    class _Sp8(_SpPlacement):  # TP=8 + SP: no run has proved the sequence-sharded stream at this degree
        tp = _Axis(8)
        etp = _Axis(8)

    sp = resolved_topology("megatron", arch="sm90", placement=_Sp8())
    assert sp.sp is True and sp.envelope == ("megatron", "sm90", 8, 1, 8, 1, 1)
    assert sp.envelope in ADMITTED  # ... the same envelope IS admitted without SP
    assert check_topology(sp) is sp  # permitted but not an ADMITTED_SP proof
    # TP=2 + SP graduated with campaign case C17: the SAME dimension, now proved at that shape
    proved = resolved_topology("megatron", arch="sm90", placement=_SpPlacement())
    assert proved.envelope == ("megatron", "sm90", 2, 1, 2, 1, 1) and check_topology(proved) is proved
    # only the framework-free placement can state it
    assert resolved_topology("vllm", arch="sm90", vllm_config=_VllmConfig()).sp is False


def test_vllm_tp2_sequence_parallelism_graduated_with_online_evidence():
    from isoexec.checks.topology import ADMITTED_SP, QUALIFYING, TOPOLOGY_PROOFS_SP

    class _EngineSpParallel(_ParallelConfig):
        tensor_parallel_size = 2

    class _EngineSp(_VllmConfig):
        parallel_config = _EngineSpParallel()
        additional_config = {"isoexec": {"engine_sp": True}}

    topology = resolved_topology("vllm", arch="sm90", vllm_config=_EngineSp())
    assert topology.sp is True
    assert topology.envelope in ADMITTED_SP
    assert topology.envelope + (True,) not in QUALIFYING
    assert check_topology(topology) is topology
    assert TOPOLOGY_PROOFS_SP[topology.envelope] == (
        "qualification:psc-bridges2/2026-09-17-parallelism/O-ISP2",
    )


def test_explicit_unverified_rows_are_admitted_without_a_qualification_flag(capsys):
    from isoexec.checks.topology import ADMITTED_SP, QUALIFYING

    class _SpStagedCp(_SpPlacement):  # TP=2 + SP x PP=2 x CP=2: under qualification by composite C8
        pp = _Axis(2)
        cp = _Axis(2)

    sp = resolved_topology("megatron", arch="sm90", placement=_SpStagedCp())
    assert sp.envelope + (True,) in QUALIFYING and sp.envelope not in ADMITTED_SP
    assert check_topology(sp) is sp
    assert check_topology(sp, qualifying=True) is sp
    assert "[ISOEXEC-TOPOLOGY] ADMITTED_UNVERIFIED" in capsys.readouterr().out
    # An unlisted trainer shape is also permitted but never gains a proof.
    class _Wild(_SpPlacement):
        tp = _Axis(8)
        etp = _Axis(8)
        pp = _Axis(4)

    wild = resolved_topology("megatron", arch="sm90", placement=_Wild())
    assert check_topology(wild) is wild
    assert wild.envelope not in ADMITTED_SP
    # Explicit PP/expert candidates are runnable without borrowing C10 or C13's proof.
    for envelope in (
        ("megatron", "sm90", 1, 2, 1, 2, 1),
        ("megatron", "sm90", 1, 4, 1, 2, 1),
        ("megatron", "sm90", 2, 2, 1, 2, 1),
        ("megatron", "sm90", 2, 4, 1, 2, 1),
        ("vllm", "sm90", 4, 1, 1, 2, 1),
    ):
        candidate = Topology(*envelope, dp=1, sp=False)
        assert check_topology(candidate) is candidate
        assert check_topology(candidate, qualifying=True) is candidate
        assert envelope not in (ADMITTED_SP if candidate.sp else ADMITTED)
    for key in QUALIFYING:
        candidate = Topology(*key[:-1], dp=1, sp=key[-1])
        assert check_topology(candidate) is candidate
        assert candidate.envelope not in (ADMITTED_SP if candidate.sp else ADMITTED)
    # the pipeline-only trainer shape GRADUATED with campaign case C12: no flag, and the proof is named
    class _Pp2:
        tp = _Axis(1)
        pp = _Axis(2)

    pp2 = resolved_topology("megatron", arch="sm90", placement=_Pp2())
    assert check_topology(pp2) is pp2
    assert TOPOLOGY_PROOFS[pp2.envelope] == (
        "qualification:psc-bridges2/2026-09-17-parallelism/C12",
    )


def test_engine_pipeline_stages_are_admitted_at_the_shapes_runs_proved():
    """vLLM's RESOLVED pipeline degree reaches the envelope. TP=2 x PP=2 graduated with campaign cases
    C5 / C7 and PP=2 alone with I05; a deeper pipeline may run but remains unverified."""

    class _StagedParallel(_ParallelConfig):
        tensor_parallel_size = 2
        pipeline_parallel_size = 2

    class _Staged(_VllmConfig):
        parallel_config = _StagedParallel()

    staged = resolved_topology("vllm", arch="sm90", vllm_config=_Staged())
    assert staged.envelope == ("vllm", "sm90", 2, 1, 1, 2, 1)
    assert check_topology(staged) is staged  # no qualification flag needed any more
    assert TOPOLOGY_PROOFS[staged.envelope] == (
        "qualification:psc-bridges2/2026-09-17-parallelism/C5",
        "qualification:psc-bridges2/2026-09-17-parallelism/C7",
    )

    class _StagesOnlyParallel(_StagedParallel):
        tensor_parallel_size = 1

    class _StagesOnly(_VllmConfig):
        parallel_config = _StagesOnlyParallel()

    alone = resolved_topology("vllm", arch="sm90", vllm_config=_StagesOnly())
    assert check_topology(alone) is alone  # PP=2 alone graduated with campaign case I05
    assert TOPOLOGY_PROOFS[alone.envelope] == (
        "qualification:psc-bridges2/2026-09-17-parallelism/I05",
    )

    class _DeeperParallel(_StagedParallel):
        pipeline_parallel_size = 4

    class _Deeper(_VllmConfig):
        parallel_config = _DeeperParallel()

    deeper = resolved_topology("vllm", arch="sm90", vllm_config=_Deeper())
    assert check_topology(deeper) is deeper
    assert deeper.envelope not in TOPOLOGY_PROOFS


def test_graduated_rows_carry_their_evidence_and_left_the_qualifying_table():
    """A campaign row graduates WITH the evidence ID of the attempt that passed, and a graduated
    row is no longer a qualifying one (one table answers for a shape, never two)."""
    from isoexec.checks.topology import ADMITTED_SP, QUALIFYING, TOPOLOGY_PROOFS_SP

    assert set(ADMITTED_SP) == set(TOPOLOGY_PROOFS_SP) and all(TOPOLOGY_PROOFS_SP.values())
    campaign = [
        proof
        for proofs in (*TOPOLOGY_PROOFS_SP.values(), *TOPOLOGY_PROOFS.values())
        for proof in proofs
        if proof.startswith("qualification:psc-bridges2/")
    ]
    assert campaign and all(proof.rsplit("/", 1)[-1] for proof in campaign)
    for key in QUALIFYING:
        assert key[:-1] not in (ADMITTED_SP if key[-1] else ADMITTED), key

    class _SpStaged(_SpPlacement):  # TP=2 + SP x PP=2: campaign cases C1 / C5
        pp = _Axis(2)

    staged = resolved_topology("megatron", arch="sm90", placement=_SpStaged())
    assert staged.sp is True and check_topology(staged) is staged


def test_trainer_context_parallelism_is_admitted_at_degree_two_only():
    class _Cp2:
        tp = _Axis(1)
        cp = _Axis(2)

    cp2 = resolved_topology("megatron", arch="sm90", placement=_Cp2())
    assert cp2.envelope == ("megatron", "sm90", 1, 1, 1, 1, 2)
    assert check_topology(cp2) is cp2  # graduated with campaign case T06
    assert TOPOLOGY_PROOFS[cp2.envelope] == (
        "qualification:psc-bridges2/2026-09-17-parallelism/T06",
    )

    class _Cp4(_Cp2):
        cp = _Axis(4)

    with pytest.raises(Refusal):
        check_topology(resolved_topology("megatron", arch="sm90", placement=_Cp4()), qualifying=True)


def test_only_one_source_may_be_given():
    with pytest.raises(Refusal, match="more than one source"):
        resolved_topology("vllm", arch="sm90", vllm_config=_VllmConfig(), placement=_Placement())


def test_engine_owned_expert_parallelism_is_attested_from_the_resolved_config():
    """The engine's EP is IsoExec's own dispatch over vLLM's EP group with vLLM's switch OFF: the degree
    travels in ``additional_config["isoexec"]["engine_ep"]``. Reading only ``enable_expert_parallel``
    would attest EP=1 and walk past the qualifying row."""

    class _DpParallel(_ParallelConfig):
        tensor_parallel_size = 1
        data_parallel_size = 2

    class _OwnedEp(_VllmConfig):
        parallel_config = _DpParallel()
        additional_config = {"isoexec": {"engine_ep": 2}}

    owned = resolved_topology("vllm", arch="sm90", vllm_config=_OwnedEp())
    assert owned.envelope == ("vllm", "sm90", 1, 2, 1, 1, 1)
    assert check_topology(owned) is owned  # graduated: campaign case I06 passed at TP=1 x DP=2 x EP=2

    # the wider shape (TP=2 x DP=2 x EP=4) graduated with campaign case C16
    class _WideParallel(_DpParallel):
        tensor_parallel_size = 2

    class _WideOwnedEp(_VllmConfig):
        parallel_config = _WideParallel()
        additional_config = {"isoexec": {"engine_ep": 4}}

    wide = resolved_topology("vllm", arch="sm90", vllm_config=_WideOwnedEp())
    assert wide.envelope == ("vllm", "sm90", 2, 4, 1, 1, 1)
    assert check_topology(wide) is wide
    assert TOPOLOGY_PROOFS[wide.envelope] == (
        "qualification:psc-bridges2/2026-09-17-parallelism/C16",
    )

    # A degree no run has proved (TP=4 x DP=2 x EP=8) is permitted without a proof.
    class _WiderParallel(_DpParallel):
        tensor_parallel_size = 4

    class _WiderOwnedEp(_VllmConfig):
        parallel_config = _WiderParallel()
        additional_config = {"isoexec": {"engine_ep": 8}}

    wider = resolved_topology("vllm", arch="sm90", vllm_config=_WiderOwnedEp())
    assert check_topology(wider) is wider
    assert wider.envelope not in TOPOLOGY_PROOFS

    class _NoIsoExec(_VllmConfig):
        parallel_config = _DpParallel()
        additional_config = None

    assert resolved_topology("vllm", arch="sm90", vllm_config=_NoIsoExec()).envelope == ("vllm", "sm90", 1, 1, 1, 1, 1)
