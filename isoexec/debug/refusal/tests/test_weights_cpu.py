import json
from types import SimpleNamespace

import pytest
import torch

from isoexec.debug.refusal.trace import StepTrace
from isoexec.debug.refusal.weights import CHUNK_BYTES, compare_hashes, hash_tensors, resident_weights


def test_hash_localizes_one_bit_in_second_chunk():
    tensor = torch.zeros(CHUNK_BYTES + 13, dtype=torch.uint8)
    before = hash_tensors([("weight", tensor)])
    tensor[CHUNK_BYTES + 5] = 1
    after = hash_tensors([("weight", tensor)])
    assert compare_hashes(before, after) == {"weight": {"chunks": [1]}}
    assert before["weight"]["sha256"] != after["weight"]["sha256"]


def test_hash_shape_dtype_and_empty():
    first = hash_tensors([("w", torch.zeros(4)), ("e", torch.empty(0))])
    second = hash_tensors([("w", torch.zeros(2, 2)), ("e", torch.empty(0))])
    assert list(compare_hashes(first, second)) == ["w"]
    assert first["e"]["chunks"] == []


def test_physical_projection_is_verified_even_after_parameter_rebind():
    module = torch.nn.Module()
    module.p = torch.nn.Parameter(torch.ones(4, 2))
    module.register_buffer("packed", module.p.data.clone())
    module._isoexec_packed_proj = SimpleNamespace(
        params=[module.p], buf=module.packed, bufname="packed", offsets=[0, 4], attrs=["p"]
    )
    tensors, aliases = resident_weights(module)
    expected = hash_tensors([("p", module.p)])
    assert not compare_hashes(expected, hash_tensors(tensors.items()), aliases)
    module.packed[1, 1] = 2
    actual = hash_tensors(resident_weights(module)[0].items())
    assert list(compare_hashes(expected, actual, aliases)) == ["@packed//packed/0"]


def test_trace_writes_in_order_and_reports_writer_failure(tmp_path):
    trace = StepTrace(tmp_path / "trace.jsonl", {})
    for step in range(20):
        trace.append({"scheduler_step": step})
    assert trace.close()["steps"] == 20
    assert [json.loads(line)["scheduler_step"] for line in trace.path.read_text().splitlines()] == list(range(20))


def test_capture_detects_post_sync_corruption_before_sleep(tmp_path, monkeypatch):
    from isoexec.debug.refusal import capture

    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    monkeypatch.setattr(capture, "process_receipt", lambda: {"pid": 1})
    monkeypatch.setattr(capture, "engine_config", lambda runner: {})
    monkeypatch.setattr(capture, "install_trace_hook", lambda: None)
    model = torch.nn.Linear(4, 2, bias=False)
    model.placement = SimpleNamespace(tp=SimpleNamespace(size=1))
    runner = SimpleNamespace(model=SimpleNamespace(core_model=model))
    expected = hash_tensors(model.named_parameters())
    step = capture.EngineCapture(runner, "run", 1, {}, expected, expected)
    model.weight.detach().view(torch.uint8).flatten()[3] ^= 1
    receipt = step.end()
    assert receipt["verdict"] == "corrupted-during-generation"
    dump = torch.load(step.path / "pre-sleep-weights.pt", weights_only=True)
    assert torch.equal(dump["weights"]["weight"], model.weight)
    assert step.end() == receipt
    assert (step.path / "pre-sleep.json").exists()


def test_capture_clean_current_previous_rotation(tmp_path, monkeypatch):
    from isoexec.debug.refusal import capture

    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    monkeypatch.setattr(capture, "process_receipt", lambda: {"pid": 1})
    monkeypatch.setattr(capture, "engine_config", lambda runner: {})
    monkeypatch.setattr(capture, "install_trace_hook", lambda: None)
    model = torch.nn.Linear(4, 2, bias=False)
    model.placement = SimpleNamespace(tp=SimpleNamespace(size=1))
    runner = SimpleNamespace(model=SimpleNamespace(core_model=model))
    expected = hash_tensors(model.named_parameters())
    for number in (1, 2, 3):
        step = capture.EngineCapture(runner, "run", number, {}, expected, expected)
        assert step.end()["verdict"] == "clean"
    assert not list((tmp_path / "run" / ".engine" / "step1").iterdir())
    assert list((tmp_path / "run" / ".engine" / "step2").iterdir())
    assert list((tmp_path / "run" / ".engine" / "step3").iterdir())


def test_capture_reports_pointer_rebind_even_with_equal_bytes(tmp_path, monkeypatch):
    from isoexec.debug.refusal import capture

    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    monkeypatch.setattr(capture, "process_receipt", lambda: {"pid": 1})
    monkeypatch.setattr(capture, "engine_config", lambda runner: {})
    monkeypatch.setattr(capture, "install_trace_hook", lambda: None)
    model = torch.nn.Linear(4, 2, bias=False)
    model.placement = SimpleNamespace(tp=SimpleNamespace(size=1))
    runner = SimpleNamespace(model=SimpleNamespace(core_model=model))
    expected = hash_tensors(model.named_parameters())
    step = capture.EngineCapture(runner, "run", 1, {}, expected, expected)
    model.weight.data = model.weight.detach().clone()
    receipt = step.end()
    assert receipt["verdict"] == "corrupted-during-generation"
    assert not receipt["weight_hashes"]["generation_mismatches"]
    assert list(receipt["weight_hashes"]["storage_changed"]) == ["weight"]


def test_trainer_scoring_detects_restore_corruption_and_rehashes_next_version(tmp_path, monkeypatch):
    from isoexec.debug.refusal.weights import check_trainer_scoring, record_trainer_sync, record_trainer_transport

    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    stage = SimpleNamespace(unified=torch.nn.Linear(4, 2, bias=False))
    record_trainer_sync(stage, "run:1", run_name="run")
    record_trainer_transport(stage, {"weight_version": "run:1", "digest": "sent"})
    assert check_trainer_scoring(stage)["verdict"] == "clean"
    record_trainer_sync(stage, "run:2", run_name="run")
    record_trainer_transport(stage, {"weight_version": "run:2", "digest": "sent2"})
    stage.unified.weight.detach().view(torch.uint8).flatten()[3] ^= 1
    mismatch = check_trainer_scoring(stage)
    assert mismatch["verdict"] == "trainer-state-mismatch"
    assert list(mismatch["mismatches"]) == ["weight"]
    assert mismatch["transport"]["digest"] == "sent2"
    saved = json.loads((tmp_path / "run" / ".trainer").glob("*/step2/scoring.json").__next__().read_text())
    assert saved["verdict"] == "trainer-state-mismatch"


def test_trainer_scoring_does_not_rehash_each_microbatch(tmp_path, monkeypatch):
    from isoexec.debug.refusal import weights

    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    stage = SimpleNamespace(unified=torch.nn.Linear(4, 2, bias=False))
    weights.record_trainer_sync(stage, "run:1", run_name="run")
    weights.record_trainer_transport(stage, {"weight_version": "run:1", "digest": "sent"})
    first = weights.check_trainer_scoring(stage)
    monkeypatch.setattr(weights, "timed_hash", lambda items: (_ for _ in ()).throw(AssertionError("rehashed")))
    assert weights.check_trainer_scoring(stage) is first


def test_trainer_late_packing_is_clean_but_stale_packed_bytes_are_not(tmp_path, monkeypatch):
    from isoexec.debug.refusal.weights import check_trainer_scoring, record_trainer_sync, record_trainer_transport

    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    model = torch.nn.Linear(4, 2, bias=False)
    stage = SimpleNamespace(unified=model)
    record_trainer_sync(stage, "run:1", run_name="run")
    record_trainer_transport(stage, {"weight_version": "run:1", "digest": "sent"})
    model.register_buffer("packed", model.weight.detach().clone())
    model._isoexec_packed_proj = SimpleNamespace(
        params=[model.weight],
        buf=model.packed,
        bufname="packed",
        offsets=[0, 2],
        attrs=["weight"],
        buf_ptr=model.packed.data_ptr(),
        buf_bytes=model.packed.untyped_storage().nbytes(),
    )
    assert check_trainer_scoring(stage)["verdict"] == "clean"
    record_trainer_sync(stage, "run:2", run_name="run")
    record_trainer_transport(stage, {"weight_version": "run:2", "digest": "sent2"})
    model.packed.view(torch.uint8).flatten()[3] ^= 1
    report = check_trainer_scoring(stage)
    assert report["verdict"] == "trainer-state-mismatch"
    assert list(report["mismatches"]) == ["@packed//packed/0"]


def test_trainer_sync_rejects_cross_run_path(tmp_path, monkeypatch):
    import pytest

    from isoexec.debug.refusal.weights import record_trainer_sync

    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    stage = SimpleNamespace(unified=torch.nn.Linear(4, 2, bias=False))
    with pytest.raises(ValueError, match="one path component"):
        record_trainer_sync(stage, "run:1", run_name="other/../run")


def test_capture_reports_cross_step_rebind_with_equal_bytes(tmp_path, monkeypatch):
    from isoexec.debug.refusal import capture

    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    monkeypatch.setattr(capture, "process_receipt", lambda: {"pid": 1})
    monkeypatch.setattr(capture, "engine_config", lambda runner: {})
    monkeypatch.setattr(capture, "install_trace_hook", lambda: None)
    model = torch.nn.Linear(4, 2, bias=False)
    model.placement = SimpleNamespace(tp=SimpleNamespace(size=1))
    runner = SimpleNamespace(model=SimpleNamespace(core_model=model))
    expected = hash_tensors(model.named_parameters())
    previous = capture.EngineCapture(runner, "run", 1, {}, expected, expected)
    assert previous.end()["verdict"] == "clean"
    model.weight.data = model.weight.detach().clone()
    current = capture.EngineCapture(runner, "run", 2, {}, expected, expected)
    receipt = current.end()
    assert receipt["verdict"] == "sync-mismatch"
    assert not receipt["weight_hashes"]["sync_mismatches"]
    assert list(receipt["weight_hashes"]["cross_step_storage_changes"]) == ["weight"]
    saved = torch.load(current.path / "post-sync-weights.pt", weights_only=True)
    assert torch.equal(saved["weights"]["weight"], model.weight)


def test_capture_constants_lazy_init_and_corruption(tmp_path, monkeypatch):
    from isoexec.common.bindings import OpBinding, OpTable
    from isoexec.debug.refusal import capture
    from isoexec.debug.refusal.weights import resident_constants

    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    monkeypatch.setattr(capture, "process_receipt", lambda: {"pid": 1})
    monkeypatch.setattr(capture, "engine_config", lambda runner: {})
    monkeypatch.setattr(capture, "install_trace_hook", lambda: None)
    cached = {}

    def op(*args):
        pass

    op.resident_tensors = lambda: cached
    model = torch.nn.Linear(4, 2, bias=False)
    model.ops = OpTable({"rope.apply": OpBinding(op, "test")})
    model.placement = SimpleNamespace(tp=SimpleNamespace(size=1))
    runner = SimpleNamespace(model=SimpleNamespace(core_model=model))
    expected = hash_tensors(model.named_parameters())
    first = capture.EngineCapture(runner, "run", 1, {}, expected, expected)
    cached["table"] = torch.ones(8, 4)
    key = "@constant/rope.apply/table"
    assert resident_constants(model)[key] is cached["table"]
    receipt = first.end()
    assert receipt["verdict"] == "clean"
    assert receipt["weight_hashes"]["initialized_constants"] == [key]
    second = capture.EngineCapture(runner, "run", 2, {}, expected, expected)
    cached["table"].view(torch.uint8).flatten()[3] ^= 1
    receipt = second.end()
    assert receipt["verdict"] == "corrupted-during-generation"
    assert list(receipt["weight_hashes"]["constant_generation_mismatches"]) == [key]
    assert not receipt["weight_hashes"]["generation_mismatches"]
    saved = torch.load(second.path / "pre-sleep-weights.pt", weights_only=True)
    assert torch.equal(saved["weights"][key], cached["table"])
    cached["table"].view(torch.uint8).flatten()[7] ^= 1
    third = capture.EngineCapture(runner, "run", 3, {}, expected, expected)
    receipt = third.end()
    assert receipt["verdict"] == "sync-mismatch"
    assert list(receipt["weight_hashes"]["cross_step_constant_changes"]) == [key]
    assert not receipt["weight_hashes"]["sync_mismatches"]


def test_rope_table_diagnostic_exposure_does_not_initialize():
    from isoexec.ops.rope.rope_sm90.integration import _TableSet

    tables = _TableSet()
    assert tables.resident_tensors() == {}
    value = torch.ones(2, 4)
    key = (torch.device("cpu"), 10000.0, 4, None, False)
    tables._tables[key] = SimpleNamespace(table=value)
    assert tables.resident_tensors() == {repr(key): value}


def test_trainer_scoring_local_failure_reaches_phase_exchange(tmp_path, monkeypatch):
    from pathlib import Path

    import pytest

    from isoexec.debug.refusal import provenance, weights

    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    stage = SimpleNamespace(unified=torch.nn.Linear(4, 2, bias=False))
    weights.record_trainer_sync(stage, "run:1", run_name="run")
    weights.record_trainer_transport(stage, {"weight_version": "run:1", "digest": "sent"})
    exchanged = []
    monkeypatch.setattr(provenance, "exchange", lambda error, tag: exchanged.append((tag, error)) or [error, None])
    failure = OSError("scoring receipt disk failed")
    monkeypatch.setattr(Path, "write_text", lambda *args, **kwargs: (_ for _ in ()).throw(failure))
    with pytest.raises(OSError, match="scoring receipt disk failed") as caught:
        weights.check_trainer_scoring(stage)
    assert caught.value is failure
    assert exchanged == [("trainer-scoring", "OSError: scoring receipt disk failed")]
    assert stage._isoexec_trainer_scoring_receipt is None


def test_trainer_scoring_peer_failure_does_not_cache_success(tmp_path, monkeypatch):
    import pytest

    from isoexec.checks import Refusal
    from isoexec.debug.refusal import provenance, weights

    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    stage = SimpleNamespace(unified=torch.nn.Linear(4, 2, bias=False))
    weights.record_trainer_sync(stage, "run:1", run_name="run")
    weights.record_trainer_transport(stage, {"weight_version": "run:1", "digest": "sent"})
    monkeypatch.setattr(provenance, "exchange", lambda error, tag: [error, "RuntimeError: peer hash failed"])
    with pytest.raises(Refusal, match="peer hash failed"):
        weights.check_trainer_scoring(stage)
    assert stage._isoexec_trainer_scoring_receipt is None


@pytest.mark.parametrize("fault", ["sync", "weight", "constant", "storage", "no-space"])
def test_capture_retains_mismatch_evidence_after_clean_steps(tmp_path, monkeypatch, fault):
    from isoexec.common.bindings import OpBinding, OpTable
    from isoexec.debug.refusal import capture

    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    monkeypatch.setattr(capture, "process_receipt", lambda: {"pid": 1})
    monkeypatch.setattr(capture, "engine_config", lambda runner: {})
    monkeypatch.setattr(capture, "install_trace_hook", lambda: None)
    model = torch.nn.Linear(4, 2, bias=False)
    model.placement = SimpleNamespace(tp=SimpleNamespace(size=1))
    constant = torch.ones(4)

    def op(*args):
        pass

    op.resident_tensors = lambda: {"table": constant}
    model.ops = OpTable({"rope.apply": OpBinding(op, "test")})
    runner = SimpleNamespace(model=SimpleNamespace(core_model=model))
    expected = hash_tensors(model.named_parameters())
    if fault == "sync":
        model.weight.detach().view(torch.uint8).flatten()[3] ^= 1
    step = capture.EngineCapture(runner, "run", 1, {}, expected, expected)
    step.trace.append({"scheduler_step": 0})
    if fault == "constant":
        constant.view(torch.uint8)[0] ^= 1
    elif fault == "storage":
        model.weight.data = model.weight.detach().clone()
    elif fault != "sync":
        model.weight.detach().view(torch.uint8).flatten()[3] ^= 1
    if fault == "no-space":
        monkeypatch.setattr(capture.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    receipt = step.end()
    assert receipt["verdict"] != "clean"
    assert (step.path / "mismatch").exists()
    expected = hash_tensors(model.named_parameters())
    for number in (2, 3, 4):
        current = capture.EngineCapture(runner, "run", number, {}, expected, expected)
        assert current.end()["verdict"] == "clean"
    assert (step.path / "pre-sleep.json").exists()
    assert (step.path / "trace.jsonl").read_text().strip()
    if fault == "no-space":
        report = json.loads((step.path / "pre-sleep.json").read_text())
        assert "insufficient free space" in report["omitted_weights"]["pre-sleep"]
        assert not (step.path / "pre-sleep-weights.pt").exists()
    elif fault != "storage":
        assert list(step.path.glob("*-weights.pt"))
    base = tmp_path / "run" / ".engine"
    assert not list((base / "step2").iterdir())
    assert list((base / "step3").iterdir())
    assert list((base / "step4").iterdir())


def test_trainer_scoring_mismatch_survives_three_clean_syncs(tmp_path, monkeypatch):
    from pathlib import Path

    from isoexec.debug.refusal import weights

    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    stage = SimpleNamespace(unified=torch.nn.Linear(4, 2, bias=False))
    paths = []
    for step in (1, 2, 3, 4):
        version = f"run:{step}"
        weights.record_trainer_sync(stage, version, run_name="run")
        weights.record_trainer_transport(stage, {"weight_version": version, "digest": "sent"})
        if step == 1:
            stage.unified.weight.detach().view(torch.uint8).flatten()[3] ^= 1
        receipt = weights.check_trainer_scoring(stage)
        assert receipt["verdict"] == ("trainer-state-mismatch" if step == 1 else "clean")
        paths.append(Path(receipt["artifact_dir"]))
    assert (paths[0] / "mismatch").exists()
    retained = json.loads((paths[0] / "scoring.json").read_text())
    assert list(retained["mismatches"]) == ["weight"]
    assert (paths[0] / "sync.json").exists()
    assert not paths[1].exists()
    assert (paths[2] / "scoring.json").exists()
    assert (paths[3] / "scoring.json").exists()


def test_trace_pairs_internal_ids_with_diagnostic_client_alias(tmp_path, monkeypatch):
    from dataclasses import dataclass

    from isoexec.debug.refusal import trace as trace_module

    @dataclass
    class Params:
        extra_args: dict

    @dataclass
    class Request:
        req_id: str
        sampling_params: Params

    @dataclass
    class Schedule:
        scheduled_new_reqs: list

    internal, external = "opaque-vllm-id-random-suffix", "session_0--clientuuid"
    monkeypatch.setattr(
        trace_module,
        "request_state",
        lambda runner, schedule: {"request_ids": [internal], "num_computed_tokens": [0]},
    )
    path = tmp_path / "trace.jsonl"
    trace = StepTrace(path, {"session_0": {"uid": "session", "batch_idx": 3}})
    trace.record(None, Schedule([Request(internal, Params({"isoexec_request_id": external}))]))
    trace.record(None, Schedule([]))
    receipt = trace.close()
    assert receipt["request_aliases"] == {internal: external}
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert records[0]["request_aliases"] == {internal: external}
    assert records[0]["request_map"][internal] == {"uid": "session", "batch_idx": 3}
    assert records[1]["request_aliases"] == {}


def _integer_fingerprint(tensor):
    import hashlib

    raw = tensor.contiguous().reshape(-1).view(torch.uint8).tolist()
    mask = (1 << 64) - 1
    chunks = []
    for start in range(0, len(raw), CHUNK_BYTES):
        values = raw[start : start + CHUNK_BYTES]
        a = sum(v * (2 * i + 1) * 0x2545F4914F6CDD1D for i, v in enumerate(values)) & mask
        b = sum(
            (v ^ (((i + 1) * 0x1D8E4E27C47D124) & mask)) * 0x5851F42D4C957F2D
            for i, v in enumerate(values)
        ) & mask
        chunks.append(f"{a:016x}{b:016x}")
    result = {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "nbytes": len(raw),
              "chunk_bytes": CHUNK_BYTES, "chunks": chunks}
    result["sha256"] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result


@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16, torch.float32, torch.int64])
def test_cpu_hash_matches_integer_oracle_across_chunks_and_views(dtype):
    raw = (torch.arange(2 * CHUNK_BYTES + 16, dtype=torch.int64) * 179 + 255).to(torch.uint8)
    tensor = raw.view(dtype).reshape(2, -1).t()
    assert not tensor.is_contiguous()
    items = [("strided", tensor), ("empty", tensor[:0]),
             ("full", raw[:CHUNK_BYTES].view(dtype)), ("tail", raw[-8:].view(dtype))]
    expected = {name: _integer_fingerprint(value) for name, value in items}
    assert hash_tensors(items) == expected
    assert hash_tensors(reversed(items)) == expected


def test_cpu_hash_coefficients_are_reused_and_immutable():
    from isoexec.debug.refusal.weights import _cpu_hash_coefficients

    arrays = _cpu_hash_coefficients(CHUNK_BYTES)
    assert _cpu_hash_coefficients(CHUNK_BYTES) is arrays
    assert sum(a.nbytes for a in arrays) == 2 * CHUNK_BYTES * 8
    for array in arrays:
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array[0] = 0
