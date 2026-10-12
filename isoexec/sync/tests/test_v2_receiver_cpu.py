"""Canonical update coverage includes every held PP replica and alias."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from isoexec.checks import Refusal
from isoexec.checks.weights import digest_of
from isoexec.model.v2.prepare import materialize_stage
from isoexec.model.v2.tests.test_prepare_cpu import _fixture, _materialize, _run
from isoexec.ops.abstract import AbstractOpTable
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import Axis
from isoexec.sync.v2_receiver import V2WeightUpdate


@pytest.mark.parametrize("phase", ["payload", "copy"])
@pytest.mark.parametrize("corrupt", [False, True])
def test_two_sign_bit_corruption_refuses_at_each_receiver_boundary(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch,
                                                                 phase: str, corrupt: bool) -> None:
    _, preparation, stages, checkpoint, tensors = _fixture(tmp_path, ((0, 2),))
    (stage,) = _materialize(stages, preparation, checkpoint)
    payload = [(name, torch.arange(1, 17, dtype=torch.bfloat16) if name == "finish.weight" else value.clone())
               for name, value in tensors.items()]
    expected_digest = digest_of(payload)
    update = V2WeightUpdate(stage, version="v2:1", source_identity="authored", layout="full")
    incoming = [(name, value.clone()) for name, value in payload]

    def damage() -> None:
        with torch.no_grad():
            stage.module.get_parameter("finish.weight")[[3, 11]] *= -1

    if corrupt and phase == "payload":
        dict(incoming)["finish.weight"][[3, 11]] *= -1
    if corrupt and phase == "copy":
        original_copy = update._copy

        def damaged_copy(local):
            original_copy(local)
            damage()

        monkeypatch.setattr(update, "_copy", damaged_copy)

    def complete() -> dict:
        update.apply(incoming)
        update.finish(expected_digest)
        return update.verify_after_wake()

    if corrupt:
        message = {"payload": "completed V2 stream differs", "copy": "copied tensor"}[phase]
        with pytest.raises(Refusal, match=message):
            complete()
        assert update.failed and not update.verified
        with pytest.raises(Refusal, match="not complete and verified"):
            update.receipt()
    else:
        assert complete()["phase"] == "VERIFIED"
        assert torch.equal(stage.module.get_parameter("finish.weight"), dict(payload)["finish.weight"])
        output = _run((stage,))
        assert bool(torch.isfinite(output).all()) and bool(output.abs().sum() > 0)


def test_full_stream_installs_pp_aliases_and_synced_buffers_without_changing_pointers(tmp_path: Path):
    _, preparation, stages, checkpoint, tensors = _fixture(tmp_path)
    prepared = _materialize(stages, preparation, checkpoint)
    payload = [(name, value + 0.125) for name, value in tensors.items()]
    updates = tuple(V2WeightUpdate(stage, version="v2:1", source_identity="authored", layout="full")
                    for stage in prepared)
    receipts = []
    for stage, update in zip(prepared, updates, strict=True):
        pointers = {binding.local_name: stage.module.get_parameter(binding.local_name).data_ptr()
                    for binding in stage.bindings if binding.kind == "parameter"}
        update.apply(payload[::2])
        update.apply(payload[1::2])
        receipt = update.finish(digest_of(payload))
        assert receipt["phase"] == "APPLIED"
        assert receipt["required_held"] == receipt["applied_held"]
        assert receipt["required_source"] == receipt["received_source"]
        for binding in stage.bindings:
            if binding.kind == "parameter" or binding.synced:
                actual = (stage.module.get_parameter(binding.local_name) if binding.kind == "parameter"
                          else stage.module.get_buffer(binding.local_name))
                assert torch.equal(actual, dict(payload)[binding.canonical_name])
        assert pointers == {binding.local_name: stage.module.get_parameter(binding.local_name).data_ptr()
                            for binding in stage.bindings if binding.kind == "parameter"}
        assert update.verify_after_wake()["phase"] == "VERIFIED"
        receipts.append(receipt)
    assert "readout.weight" in receipts[-1]["required_held"]
    assert "readout.weight" not in receipts[-1]["required_source"]
    # The applied-storage audit covers every held byte, including a shared root buffer.
    prepared[-1].module.get_buffer("offset").add_(0.125)
    with pytest.raises(Refusal, match="changed after sync"):
        updates[-1].check_applied_storage()


@pytest.mark.parametrize("replacement", ["alias", "storage"])
def test_post_wake_checks_identity_without_rehashing_held_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              replacement: str) -> None:
    from isoexec.checks import weights

    _, preparation, stages, checkpoint, tensors = _fixture(tmp_path, ((0, 2),))
    (stage,) = _materialize(stages, preparation, checkpoint)
    payload = [(name, value + 0.125) for name, value in tensors.items()]
    update = V2WeightUpdate(stage, version="v2:1", source_identity="authored", layout="full")
    update.apply(payload)
    applied = update.finish(digest_of(payload))

    def unexpected_digest(*_args: object, **_kwargs: object) -> bytes:
        pytest.fail("Post-wake verification must not hash weight tensor bytes")

    # Patch the byte-reading primitive only after the apply/finish digests exist.
    monkeypatch.setattr(weights, "tensor_digest", unexpected_digest)
    assert update.verify_after_wake() == {**applied, "phase": "VERIFIED"}
    # Replaced tensors or storage are still refused from identity alone.
    parameter = stage.module.get_parameter("readout.weight")
    if replacement == "alias":
        stage.module.get_submodule("readout").weight = nn.Parameter(parameter.detach().clone())
    else:
        parameter.data = parameter.data.clone()
    with pytest.raises(Refusal, match="tensor or storage changed"):
        update.verify_after_wake()
    assert update.failed


def test_receiver_validates_whole_bucket_and_global_completion_and_alias_identity(tmp_path: Path):
    _, preparation, stages, checkpoint, tensors = _fixture(tmp_path, ((0, 2),))
    (stage,) = _materialize(stages, preparation, checkpoint)
    payload = [(name, value + 0.125) for name, value in tensors.items()]
    before = stage.module.get_parameter(payload[0][0]).detach().clone()
    update = V2WeightUpdate(stage, version="v2:1", source_identity="authored", layout="full")
    invalid = [payload[0], (payload[-1][0], payload[-1][1].float())]
    with pytest.raises(Refusal, match="received shape/dtype"):
        update.apply(invalid)
    assert torch.equal(stage.module.get_parameter(payload[0][0]), before)
    with pytest.raises(Refusal, match="failed or complete"):
        update.apply(payload)
    update = V2WeightUpdate(stage, version="v2:1", source_identity="authored", layout="full")
    update.apply(payload[:1])
    with pytest.raises(Refusal, match="missing canonical"):
        update.finish(digest_of(payload[:1]))
    update = V2WeightUpdate(stage, version="v2:1", source_identity="authored", layout="full")
    head = stage.module.get_submodule("readout")
    head.weight = nn.Parameter(stage.module.get_parameter("readout.weight").detach().clone())
    with pytest.raises(Refusal, match="readout.weight: tensor or storage changed"):
        update.apply(payload)


def test_full_and_local_tp_shards_have_identical_applied_bytes(tmp_path: Path):
    _, preparation, stages, checkpoint, tensors = _fixture(tmp_path, ((0, 2),))
    tp = Axis(2, 1, object())
    placement = replace(trivial_placement(side="engine"), tp=tp, etp=tp)
    stage = materialize_stage(stages[0], preparation, placement, device="cpu", checkpoint=checkpoint,
                              op_table=AbstractOpTable())
    payload = [(name, value + 0.125) for name, value in tensors.items()]
    full = V2WeightUpdate(stage, version="v2:1", source_identity="authored", layout="full")
    full.apply(payload)
    first = full.finish(digest_of(payload))
    full.verify_after_wake()
    specs = preparation.sharding.plan(placement)
    local_payload = [(name, specs[name].slice(value)) for name, value in payload]
    local = V2WeightUpdate(stage, version="v2:2", source_identity="authored", layout="local",
                           destination={"tp": [1, 2], "ep": [0, 1]})
    local.apply(local_payload)
    second = local.finish(digest_of(local_payload))
    assert first["applied_sha256"] == second["applied_sha256"]
    assert first["source_sha256"] != second["source_sha256"]
    assert local.verify_after_wake()["phase"] == "VERIFIED"
