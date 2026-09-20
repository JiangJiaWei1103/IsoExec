import json

import pytest
import torch

from isoexec.checks import Refusal
from isoexec.debug.refusal.replay import classification, first_stage_difference, sequence_data, verify_receipts


def test_classifies_only_when_trainer_reproduces():
    trainer = torch.tensor([1.0, 2.0, 3.0])
    engine = torch.tensor([1.0, 2.1, 3.0])
    mask = torch.ones(3)
    assert classification(engine, trainer, engine, trainer, mask) == "deterministic"
    assert classification(trainer, trainer, engine, trainer, mask) == "transient"
    assert classification(engine, engine, engine, trainer, mask) == "trainer-not-reproduced"
    assert classification(engine + 1, trainer, engine, trainer, mask) == "different-divergence"


def test_sequence_alignment_with_left_padding():
    batch = {
        "sequences": torch.tensor([[0, 0, 10, 11, 12, 13, 14]]),
        "attention_mask": torch.tensor([[0, 0, 1, 1, 1, 1, 1]]),
        "response_mask": torch.tensor([[0, 1, 1]]),
        "logprob_sequence_offset": 4,
    }
    prompt, response, columns = sequence_data(batch, 0)
    assert prompt == [10, 11, 12] and response == [13, 14] and columns.tolist() == [1, 2]


def test_extension_verification_requires_explicit_override(tmp_path):
    library = tmp_path / "kernel.so"
    library.write_bytes(b"modified")
    manifest = {"process_receipts": [{"extensions": {str(library): "wrong"}}]}
    with pytest.raises(Refusal, match="sha256 differs"):
        verify_receipts(manifest)
    assert len(verify_receipts(manifest, force=True)) == 1


def test_bisect_first_actual_activation_difference():
    trainer = {"layer0.out": torch.zeros(2), "layer1.mlp.sublayer": torch.zeros(2), "layer1.out": torch.zeros(2)}
    engine = {key: value.clone() for key, value in trainer.items()}
    engine["layer1.mlp.sublayer"][0] = 0.25
    assert first_stage_difference(trainer, engine) == {"stage": "layer1.mlp.sublayer", "max_abs_diff": 0.25}
    with pytest.raises(Refusal, match="coverage"):
        first_stage_difference(trainer, {})


def test_scheduler_roundtrip():
    import msgspec
    from vllm import SamplingParams
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

    from isoexec.debug.refusal.replay import scheduler_output

    original = SchedulerOutput.make_empty()
    original.scheduled_new_reqs = [
        NewRequestData("r", [10, 11], [], SamplingParams(max_tokens=5), None, ([7],), 0, None)
    ]
    original.num_scheduled_tokens = {"r": 2}
    original.total_num_scheduled_tokens = 2
    restored = scheduler_output({"scheduler_output": json.loads(msgspec.json.encode(original))})
    assert restored.num_scheduled_tokens == {"r": 2}
    assert restored.scheduled_new_reqs[0].sampling_params.max_tokens == 5
    assert restored.scheduled_new_reqs[0].block_ids == ([7],)


def test_loaded_extension_cannot_hide_behind_recorded_file(monkeypatch):
    from isoexec.debug.refusal import replay

    manifest = {"process_receipts": [{"extensions": {"/old/cache/op.so": "original"}}]}
    monkeypatch.setattr(replay, "loaded_extension_receipt", lambda: {"extensions": {"/new/cache/op.so": "different"}})
    with pytest.raises(Refusal, match="loaded extension sha256 differs"):
        replay.verify_loaded_extensions(manifest)


def test_teacher_forcing_uses_request_state_when_sampling_metadata_omits_history():
    from types import SimpleNamespace

    from isoexec.debug.refusal.replay import ForcedTokens

    sampler = SimpleNamespace(sample=lambda logits, metadata: None)
    original = sampler.sample
    with ForcedTokens(sampler, {"r": [7, 9]}, lambda: ["r"], lambda _: 1):
        tokens, processed = sampler.sample(torch.zeros(1, 10), SimpleNamespace(output_token_ids=[]))
        assert tokens.tolist() == [9] and processed is None
    assert sampler.sample is original


def test_engine_dump_restores_constant_bytes_and_refuses_missing_constant(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from isoexec.debug.refusal import weights
    from isoexec.debug.refusal.replay import _restore_engine_weights

    name = "@constant/norms.qk/table"
    with torch.inference_mode():
        table = torch.ones(40, 8)
    recorded = table.clone()
    recorded.view(torch.int32)[31, 0].bitwise_xor_(1 << 23)
    dump = tmp_path / "pre-sleep-weights.pt"
    torch.save({"rank": 0, "tp": 1, "weights": {name: recorded}}, dump)
    worker = SimpleNamespace(
        rank=0,
        model_runner=SimpleNamespace(
            model=SimpleNamespace(core_model=object(), placement=SimpleNamespace(tp=SimpleNamespace(size=1)))
        ),
    )
    monkeypatch.setattr(weights, "resident_weights", lambda _: ({}, {}))
    monkeypatch.setattr(weights, "resident_constants", lambda _: {name: table})
    assert _restore_engine_weights(worker, [dump]) == [name]
    assert torch.equal(table.view(torch.int32), recorded.view(torch.int32))
    monkeypatch.setattr(weights, "resident_constants", lambda _: {})
    with pytest.raises(Refusal, match="no resident replay tensor"):
        _restore_engine_weights(worker, [dump])


@pytest.mark.parametrize("field", ["request_ids", "num_computed_tokens", "gdn_slots", "gdn_rows"])
def test_trace_replay_requires_exact_host_lifecycle_state(monkeypatch, field):
    from types import SimpleNamespace

    from isoexec.debug.refusal import trace
    from isoexec.debug.refusal.replay import ReplayTraceValidation

    recorded = {"request_ids": ["r"], "num_computed_tokens": [31], "gdn_slots": [7], "gdn_rows": [2]}
    actual = dict(recorded)
    runner = SimpleNamespace(_prepare_inputs=lambda _: "prepared", _update_states=lambda _: "updated")
    original_prepare, original_update = runner._prepare_inputs, runner._update_states
    monkeypatch.setattr(trace, "request_state", lambda *_: actual)
    with ReplayTraceValidation(runner, [recorded, recorded]) as validation:
        assert runner._prepare_inputs(SimpleNamespace(total_num_scheduled_tokens=1)) == "prepared"
        assert runner._update_states(SimpleNamespace(total_num_scheduled_tokens=0)) == "updated"
        validation.complete()
    assert runner._prepare_inputs is original_prepare and runner._update_states is original_update
    actual[field] = ["other"] if field == "request_ids" else [99]
    with ReplayTraceValidation(runner, [recorded]), pytest.raises(Refusal, match=field):
        runner._prepare_inputs(SimpleNamespace(total_num_scheduled_tokens=1))
    assert runner._prepare_inputs is original_prepare


def test_trace_replay_refuses_disagreeing_rank_local_rows(tmp_path):
    from isoexec.debug.refusal.replay import load_trace

    record = {"request_ids": ["r"], "num_computed_tokens": [0], "gdn_slots": [7], "gdn_rows": [2]}
    for rank in range(2):
        directory = tmp_path / str(rank)
        directory.mkdir()
        (directory / "trace.jsonl").write_text(json.dumps(record) + "\n")
    (tmp_path / "request-outputs.jsonl").write_text(json.dumps({"request_id": "r"}) + "\n")
    assert load_trace(tmp_path)[0] == [record]
    record["gdn_rows"] = [3]
    (tmp_path / "1" / "trace.jsonl").write_text(json.dumps(record) + "\n")
    with pytest.raises(Refusal, match="rank traces differ.*gdn_rows"):
        load_trace(tmp_path)


def test_trace_identity_distinguishes_duplicate_prompts_and_retains_discarded_requests():
    from isoexec.debug.refusal.replay import trace_request_rows

    outputs = {
        "engine-a-randomsuffix": {"session_id": "same-prompt_0", "prompt_token_ids": [10, 11]},
        "engine-b-randomsuffix": {"session_id": "same-prompt_1", "prompt_token_ids": [10, 11]},
        "engine-discarded": {"session_id": "discarded_0", "prompt_token_ids": [10, 11]},
        "engine-second-turn": {"session_id": "same-prompt_0", "prompt_token_ids": [10, 11, 12]},
    }
    batch = {"request_sessions": ["same-prompt_1", "same-prompt_0", None]}
    assert trace_request_rows(batch, outputs) == {
        "engine-a-randomsuffix": 1,
        "engine-b-randomsuffix": 0,
        "engine-second-turn": 1,
    }
    assert "engine-discarded" in outputs  # still teacher-forced when replaying the full schedule
    with pytest.raises(Refusal, match="duplicate final-batch"):
        trace_request_rows({"request_sessions": ["same-prompt_0", "same-prompt_0"]}, outputs)
    with pytest.raises(Refusal, match="lacks final-batch"):
        trace_request_rows({"request_sessions": ["missing"]}, outputs)


def test_trace_outputs_allow_identical_copies_but_refuse_conflicting_request_ids(tmp_path):
    from isoexec.debug.refusal.replay import load_trace

    (tmp_path / "trace.jsonl").write_text(json.dumps({"request_ids": ["native-a"]}) + "\n")
    output = {"request_id": "native-a", "external_request_id": "diagnostic-a", "output_token_ids": [10]}
    for rank in range(2):
        directory = tmp_path / str(rank)
        directory.mkdir()
        (directory / "request-outputs.jsonl").write_text(json.dumps(output) + "\n")
    assert load_trace(tmp_path)[1] == {"native-a": output}
    output["output_token_ids"] = [11]
    (tmp_path / "1" / "request-outputs.jsonl").write_text(json.dumps(output) + "\n")
    with pytest.raises(Refusal, match="conflicting captured outputs"):
        load_trace(tmp_path)
