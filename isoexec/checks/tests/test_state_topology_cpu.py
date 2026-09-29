"""Admission uses host-owned degrees and the verified live execution placement."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from torch import nn

from isoexec.checks import Refusal
from isoexec.checks.config import config_snapshot
from isoexec.checks.handshake import state_for
from isoexec.nn import RMSNorm, place
from isoexec.ops.table import OpTable

from isoexec.checks.tests._trees import placement
from isoexec.checks.tests.test_topology_cpu import vllm


def _mpu(*, tp=2, etp=1, ep=1):
    degrees = {
        "tensor_model_parallel": tp,
        "expert_model_parallel": ep,
        "expert_tensor_parallel": etp,
        "pipeline_model_parallel": 1,
        "context_parallel": 1,
        "data_parallel": 1,
    }
    return SimpleNamespace(**{f"get_{axis}_world_size": lambda value=value: value for axis, value in degrees.items()})


def _admit(monkeypatch, host, live, **sources):
    # Only the environment fingerprint is stubbed. Placement, binding checks,
    # topology resolution/admission, and execution coverage all run normally.
    monkeypatch.setattr("isoexec.checks.toolchain.toolchain_fingerprint", lambda **kwargs: {})
    model = nn.ModuleDict({"norm": RMSNorm(hidden=256)})
    snapshot = config_snapshot(model)
    place(model, live, op_table=OpTable(mode="reference"))
    return state_for(
        model=model,
        config=snapshot,
        precision={},
        scoring="contracted",
        host=host,
        arch="sm90",
        placement=live,
        **sources,
    )


@pytest.mark.parametrize(
    "host,live,sources",
    [
        ("vllm", placement(tp=8, side="engine"), {"vllm_config": vllm(tp=8)}),
        (
            "sglang",
            placement(tp=2, side="engine"),
            {"server_args": SimpleNamespace(tp_size=2, ep_size=1, pp_size=1, dp_size=1)},
        ),
        ("megatron", placement(tp=2), {"mpu": _mpu()}),
        ("megatron", placement(tp=2, sp=True), {"mpu": _mpu()}),
        (
            "vllm",
            placement(tp=2, side="engine", sp=True),
            {"vllm_config": vllm(tp=2, isoexec={"engine_sp": True})},
        ),
    ],
)
def test_state_for_verifies_live_placement_without_making_it_a_second_owner(monkeypatch, host, live, sources):
    state = _admit(monkeypatch, host, live, **sources)
    assert state.topology.tp == live.tp.size
    assert state.topology.etp == 1  # The authoritative host spelling survives the EP=1 alias.
    assert state.topology.sp == live.sp
    assert state.coverage["complete"]


@pytest.mark.parametrize("axis", ["tp", "ep", "pp", "cp", "dp"])
def test_state_for_refuses_disagreement_before_pipeline_collection(monkeypatch, axis):
    live = placement(tp=8, side="engine")
    updates = {axis: replace(getattr(live, axis), size=2)}
    if axis == "tp":
        updates["etp"] = updates[axis]
    elif axis == "ep":
        updates["etp"] = replace(live.etp, size=1)
    live = placement(tp=8, cp=2) if axis == "cp" else replace(live, **updates)
    with pytest.raises(Refusal, match=rf"placement\.{axis}=2 disagrees with host {axis}="):
        _admit(monkeypatch, "vllm", live, vllm_config=vllm(tp=8))


@pytest.mark.parametrize("placed_sp,host_sp", [(True, False), (False, True)])
def test_state_for_refuses_engine_layout_disagreement(monkeypatch, placed_sp, host_sp):
    with pytest.raises(Refusal, match="placement.sp=.*disagrees with host sp="):
        _admit(
            monkeypatch,
            "vllm",
            placement(tp=2, side="engine", sp=placed_sp),
            vllm_config=vllm(tp=2, isoexec={"engine_sp": host_sp}),
        )


def test_state_for_does_not_alias_expert_tp_when_experts_are_partitioned(monkeypatch):
    live = placement(tp=2, ep=2)
    with pytest.raises(Refusal, match="placement.etp=1 disagrees with host etp=2"):
        _admit(monkeypatch, "megatron", live, mpu=_mpu(ep=2, etp=2))


def test_state_for_does_not_alias_arbitrary_expert_tp_at_ep_one(monkeypatch):
    with pytest.raises(Refusal, match="placement.etp=8 disagrees with host etp=4"):
        _admit(monkeypatch, "megatron", placement(tp=8), mpu=_mpu(tp=8, etp=4))


@pytest.mark.parametrize(
    "host,sources",
    [
        ("megatron", {"mpu": _mpu()}),
        ("sglang", {"server_args": SimpleNamespace(tp_size=2, ep_size=1, pp_size=1, dp_size=1)}),
    ],
)
def test_state_for_checks_other_host_placements_too(monkeypatch, host, sources):
    with pytest.raises(Refusal, match="placement.tp=1 disagrees with host tp=2"):
        _admit(monkeypatch, host, placement(), **sources)


def test_state_for_keeps_the_live_group_for_host_owned_pipeline_census(monkeypatch):
    from isoexec.checks.tests.test_site_identity_cpu import _pipeline

    local, snapshot, live, _ = _pipeline(monkeypatch)
    monkeypatch.setattr("isoexec.checks.toolchain.toolchain_fingerprint", lambda **kwargs: {})
    state = state_for(
        model=local,
        config=snapshot,
        precision={},
        scoring="contracted",
        host="vllm",
        arch="sm90",
        placement=live,
        vllm_config=vllm(pp=2),
    )
    assert state.topology.pp == 2
    assert state.coverage["complete"]
    assert set(state.per_site) == {"first", "second"}


def test_state_for_refuses_two_host_sources(monkeypatch):
    with pytest.raises(Refusal, match="sglang source cannot describe host 'vllm'"):
        _admit(monkeypatch, "vllm", placement(), vllm_config=vllm(), server_args=object())


def test_state_for_still_validates_host_context_parallelism(monkeypatch):
    with pytest.raises(Refusal, match="inference context parallelism is not supported"):
        _admit(monkeypatch, "vllm", placement(), vllm_config=vllm(pcp=2))
