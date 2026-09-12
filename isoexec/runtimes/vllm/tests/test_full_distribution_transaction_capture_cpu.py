"""Fake-CPU tests for the vLLM worker-side transaction owner."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from isoexec.checks.full_distribution import WeightIdentity
from isoexec.checks.full_distribution_transaction import (
    ChunkReceipt,
    Disposition,
    RowDisposition,
)
from isoexec.runtimes.vllm import full_distribution_capture as capture


@pytest.fixture(autouse=True)
def reset_capture(monkeypatch):
    capture._reset_for_tests()
    monkeypatch.setattr(capture, "_RUNTIME_READY_CHECK", lambda: None)
    yield
    capture._reset_for_tests()


def _parallel():
    return SimpleNamespace(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        enable_expert_parallel=False,
        enable_eplb=False,
        world_size=1,
    )


def _request():
    return SimpleNamespace(sampling_params=SimpleNamespace(stop=None, include_stop_str_in_output=False))


def _runner(request_ids=("r0",), *, vocab=4):
    requests = {request_id: _request() for request_id in request_ids}
    runner = SimpleNamespace(
        use_async_scheduling=False,
        speculative_config=None,
        num_prompt_logprobs={},
        supports_mm_inputs=False,
        enable_prompt_embeds=False,
        sampler=SimpleNamespace(logprobs_mode="raw_logprobs"),
        parallel_config=_parallel(),
        vllm_config=SimpleNamespace(parallel_config=_parallel(), lora_config=None),
        requests=requests,
    )
    _set_step(
        runner,
        {request_id: (1, 2) for request_id in request_ids},
        positions={request_id: 2 for request_id in request_ids},
        known={request_id: 2 for request_id in request_ids},
        discarded=set(),
        vocab=vocab,
    )
    return runner


def _set_step(runner, token_ids, *, positions, known, discarded, vocab):
    request_ids = tuple(token_ids)
    width = max(max((len(tokens) for tokens in token_ids.values()), default=0), 1) + 2
    tokens = torch.zeros((len(request_ids), width), dtype=torch.int32)
    flags = torch.zeros((len(request_ids), width), dtype=torch.bool)
    for index, request_id in enumerate(request_ids):
        values = tuple(token_ids[request_id])
        tokens[index, : len(values)] = torch.tensor(values, dtype=torch.int32)
        flags[index, : len(values)] = True
    runner.input_batch = SimpleNamespace(
        num_reqs=len(request_ids),
        req_ids=list(request_ids),
        num_tokens_no_spec=torch.tensor([known[request_id] for request_id in request_ids], dtype=torch.int32),
        token_ids_cpu=tokens,
        is_token_ids=flags,
        sampling_metadata=SimpleNamespace(max_num_logprobs=0, logprob_token_ids=None),
    )
    runner.optimistic_seq_lens_cpu = torch.tensor(
        [positions[request_id] for request_id in request_ids], dtype=torch.int32
    )
    runner.discard_request_mask = SimpleNamespace(
        np=torch.tensor([request_id in discarded for request_id in request_ids])
    )
    runner.execute_model_state = SimpleNamespace(
        logits=torch.zeros((len(request_ids), vocab), dtype=torch.bfloat16),
        spec_decode_metadata=None,
    )


def _output(runner, rows, actions, *, discarded=frozenset()):
    request_ids = tuple(runner.input_batch.req_ids)
    sampled = []
    reported_tokens = torch.zeros((len(request_ids), 1), dtype=torch.int32)
    reported_values = torch.zeros((len(request_ids), 1), dtype=torch.float32)
    for index, request_id in enumerate(request_ids):
        action = int(actions[request_id])
        reported_tokens[index, 0] = action
        reported_values[index, 0] = rows[index, action]
        sampled.append([] if request_id in discarded else [action])
    return SimpleNamespace(
        req_ids=list(request_ids),
        req_id_to_index={request_id: index for index, request_id in enumerate(request_ids)},
        sampled_token_ids=sampled,
        logprobs=SimpleNamespace(
            # Pinned vLLM's LogprobsTensors.tolists() returns NumPy arrays.
            logprob_token_ids=reported_tokens.numpy(),
            logprobs=reported_values.numpy(),
        ),
        prompt_logprobs_dict={},
    )


def _begin(*, transaction_id="tx", rows=4, vocab=4, token_ids=32, max_bytes=4096):
    return capture.begin_capture(
        transaction_id,
        WeightIdentity("harness", "weights"),
        score_temperature=1.0,
        expected_rows=rows,
        expected_vocab=vocab,
        expected_token_ids=token_ids,
        max_rows=rows,
        max_vocab=vocab,
        max_token_ids=token_ids,
        max_bytes=max_bytes,
    )


def _step(runner, rows, actions, *, discarded=frozenset(), grammar_output=None):
    lease = capture.enter_sample_tokens(runner, grammar_output)
    assert lease is not None
    assert capture.capture_sampler_output(rows, None)
    result = _output(runner, rows, actions, discarded=discarded)
    capture.finish_sample_tokens(lease, result)
    return rows, result


def _train_dispositions(manifest):
    return tuple(
        RowDisposition(item.occurrence, Disposition.TRAIN, item.sampled_logprob_bits) for item in manifest.occurrences
    )


def _receipt(chunk):
    return ChunkReceipt(
        chunk.key,
        chunk.chunk_index,
        chunk.occurrences,
        chunk.rows.numel() * chunk.rows.element_size(),
    )


def _capture_one(handle, *, action=1):
    runner = _runner()
    rows = torch.tensor([[-0.0, -1.25, -2.5, -3.75]], dtype=torch.float32)
    _step(runner, rows, {"r0": action})
    manifest = capture.freeze_capture(handle)
    capture.seal_capture(handle, _train_dispositions(manifest))
    return runner, rows, manifest


def test_multi_call_capture_derives_ledger_binds_actions_and_releases_only_after_ack():
    handle = _begin(rows=2, token_ids=4)
    runner = _runner()
    first = torch.tensor([[-0.0, -1.25, -2.5, -3.75]], dtype=torch.float32)
    first_bits = first.view(torch.int32).clone()
    returned, _ = _step(runner, first, {"r0": 1})
    assert returned is first
    assert torch.equal(returned.view(torch.int32), first_bits)
    first.fill_(99.0)

    _set_step(
        runner,
        {"r0": (1, 2, 1)},
        positions={"r0": 3},
        known={"r0": 3},
        discarded=set(),
        vocab=4,
    )
    second = torch.tensor([[-4.0, -3.0, -2.0, -1.0]], dtype=torch.float32)
    _step(runner, second, {"r0": 2})

    manifest = capture.freeze_capture(handle)
    assert manifest.key == handle.key
    assert manifest.ledgers[0].token_ids == (1, 2, 1, 2)
    assert [item.occurrence.absolute_position for item in manifest.occurrences] == [2, 3]
    assert [item.sampled_token_id for item in manifest.occurrences] == [1, 2]
    sealed = capture.seal_capture(handle, _train_dispositions(manifest))
    assert sealed.engine_manifest == manifest

    chunks = []
    while (chunk := capture.export_chunk(handle, max_rows=1)) is not None:
        chunks.append(chunk)
        acknowledgement = capture.acknowledge_chunk(handle, _receipt(chunk))
        assert acknowledgement.key == handle.key
        assert acknowledgement.occurrences == chunk.occurrences
    assert len(chunks) == 2
    assert torch.equal(chunks[0].rows.view(torch.int32), first_bits)
    result = capture.release_capture(handle)
    assert result is not None
    assert result.engine_manifest == manifest
    assert len(result.acknowledgements) == 2
    assert capture.release_capture(handle) is result
    assert capture.capture_mode() is None


def test_export_never_allocates_a_stack_past_the_hard_byte_cap(monkeypatch):
    handle = _begin(rows=2, token_ids=6, max_bytes=56)
    runner = _runner(("r0", "r1"))
    rows = torch.tensor(
        [[-1.0, -2.0, -3.0, -4.0], [-5.0, -6.0, -7.0, -8.0]],
        dtype=torch.float32,
    )
    _step(runner, rows, {"r0": 1, "r1": 2})
    manifest = capture.freeze_capture(handle)
    capture.seal_capture(handle, _train_dispositions(manifest))

    monkeypatch.setattr(torch, "stack", lambda *args, **kwargs: pytest.fail("hard-cap export must be zero-copy"))
    exported = []
    while (chunk := capture.export_chunk(handle, max_rows=2)) is not None:
        assert len(chunk.occurrences) == 1
        exported.append(chunk)
        capture.acknowledge_chunk(handle, _receipt(chunk))
    assert len(exported) == 2
    assert capture.release_capture(handle) is not None


def test_no_transaction_keeps_both_hot_path_functions_inert():
    runner = _runner()
    rows = torch.zeros((1, 4), dtype=torch.float32)
    result = _output(runner, rows, {"r0": 0})
    assert capture.enter_sample_tokens(runner, None) is None
    assert capture.capture_sampler_output(rows, None) is False
    capture.finish_sample_tokens(None, result)
    assert result.sampled_token_ids == [[0]]
    assert capture.capture_mode() is None


def test_transport_only_sample_tokens_call_inside_transaction_owns_no_row():
    handle = _begin()
    runner = _runner()
    runner.execute_model_state = None
    assert capture.enter_sample_tokens(runner, None) is None
    assert capture.capture_mode() is capture.VllmCaptureState.CAPTURING
    capture.abort_capture(handle)
    with pytest.raises(capture.VllmCaptureError, match="capture aborted"):
        capture.release_capture(handle)


def test_pinned_tuple_execute_model_state_uses_logits_and_spec_slots():
    handle = _begin()
    runner = _runner()
    runner.execute_model_state = (object(), torch.zeros((1, 4), dtype=torch.bfloat16), None)
    rows = torch.zeros((1, 4), dtype=torch.float32)
    _step(runner, rows, {"r0": 0})
    assert capture.freeze_capture(handle).occurrences[0].sampled_token_id == 0
    capture.abort_capture(handle)
    with pytest.raises(capture.VllmCaptureError, match="capture aborted"):
        capture.release_capture(handle)


def test_post_sampler_producer_exception_propagates_and_poisons_even_after_capture():
    handle = _begin()
    runner = _runner()
    rows = torch.zeros((1, 4), dtype=torch.float32)
    lease = capture.enter_sample_tokens(runner, None)
    assert lease is not None and capture.capture_sampler_output(rows, None)

    error = LookupError("after sampler")
    capture.fail_sample_tokens(lease, error)
    with pytest.raises(LookupError, match="after sampler"):
        raise error
    assert capture.capture_mode() is capture.VllmCaptureState.POISONED
    with pytest.raises(capture.VllmCaptureError, match="sample_tokens_producer=LookupError"):
        capture.release_capture(handle)


def test_second_compute_logprobs_call_poisons_without_changing_runtime_result():
    handle = _begin()
    runner = _runner()
    rows = torch.zeros((1, 4), dtype=torch.float32)
    lease = capture.enter_sample_tokens(runner, None)
    assert lease is not None
    assert capture.capture_sampler_output(rows, None)
    assert capture.capture_sampler_output(rows, None) is False
    result = _output(runner, rows, {"r0": 0})
    capture.finish_sample_tokens(lease, result)
    assert result.sampled_token_ids == [[0]]
    with pytest.raises(capture.VllmCaptureError, match="more than once"):
        capture.release_capture(handle)


def test_discarded_row_is_not_retained_and_same_occurrence_cannot_later_emit():
    handle = _begin(rows=1, token_ids=8)
    runner = _runner()
    _set_step(
        runner,
        {"r0": (1, 2, 3)},
        positions={"r0": 2},
        known={"r0": 3},
        discarded={"r0"},
        vocab=4,
    )
    discarded_rows = torch.tensor([[-1.0, -2.0, -3.0, -4.0]], dtype=torch.float32)
    _step(runner, discarded_rows, {"r0": 1}, discarded={"r0"})

    _set_step(
        runner,
        {"r0": (1, 2)},
        positions={"r0": 2},
        known={"r0": 2},
        discarded=set(),
        vocab=4,
    )
    assert capture.enter_sample_tokens(runner, None) is None
    assert capture.capture_mode() is capture.VllmCaptureState.POISONED
    with pytest.raises(capture.VllmCaptureError, match="discarded-then-emitted"):
        capture.release_capture(handle)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"rows": 2, "max_rows": 1}, "expected_rows"),
        ({"vocab": 5, "max_vocab": 4}, "expected_vocab"),
        ({"token_ids": 5, "max_token_ids": 4}, "expected_token_ids"),
        ({"rows": 2, "vocab": 4, "token_ids": 3, "max_bytes": 43}, "preflight bytes"),
    ],
)
def test_begin_refuses_preflight_overflow(kwargs, message):
    defaults = dict(
        transaction_id="tx",
        weight=WeightIdentity("harness", "weights"),
        score_temperature=1.0,
        expected_rows=kwargs.get("rows", 1),
        expected_vocab=kwargs.get("vocab", 4),
        expected_token_ids=kwargs.get("token_ids", 4),
        max_rows=kwargs.get("max_rows", 4),
        max_vocab=kwargs.get("max_vocab", 8),
        max_token_ids=kwargs.get("max_token_ids", 8),
        max_bytes=kwargs.get("max_bytes", 4096),
    )
    with pytest.raises(capture.VllmCaptureError, match=message):
        capture.begin_capture(**defaults)
    assert capture.capture_mode() is None


def test_actual_row_overflow_poisons_without_raising_through_second_step():
    handle = _begin(rows=1, token_ids=8)
    runner = _runner()
    first = torch.zeros((1, 4), dtype=torch.float32)
    _step(runner, first, {"r0": 0})
    _set_step(
        runner,
        {"r0": (1, 2, 0)},
        positions={"r0": 3},
        known={"r0": 3},
        discarded=set(),
        vocab=4,
    )
    assert capture.enter_sample_tokens(runner, None) is None
    untouched = object()
    capture.finish_sample_tokens(None, untouched)
    with pytest.raises(capture.VllmCaptureError, match="exceed expected_rows"):
        capture.release_capture(handle)


def test_capture_validation_failure_is_non_raising_and_result_remains_unchanged():
    handle = _begin()
    runner = _runner()
    lease = capture.enter_sample_tokens(runner, None)
    assert lease is not None
    bad = torch.zeros((1, 4), dtype=torch.float64)
    assert capture.capture_sampler_output(bad, None) is False
    result = SimpleNamespace(marker=object())
    marker = result.marker
    capture.finish_sample_tokens(lease, result)
    assert result.marker is marker
    with pytest.raises(capture.VllmCaptureError, match="expected torch.float32"):
        capture.release_capture(handle)


def test_sampled_logprob_binding_refuses_python_float_lists():
    handle = _begin()
    runner = _runner()
    rows = torch.zeros((1, 4), dtype=torch.float32)
    lease = capture.enter_sample_tokens(runner, None)
    assert lease is not None and capture.capture_sampler_output(rows, None)
    result = _output(runner, rows, {"r0": 0})
    result.logprobs.logprobs = [[0.0]]
    capture.finish_sample_tokens(lease, result)
    with pytest.raises(capture.VllmCaptureError, match="rank-2 fp32"):
        capture.release_capture(handle)


def test_discarded_observation_metadata_is_bounded_by_max_rows():
    handle = _begin(rows=1, token_ids=8)
    runner = _runner()
    for position in (1, 2):
        _set_step(
            runner,
            {"r0": (1, 2, 3)},
            positions={"r0": position},
            known={"r0": 3},
            discarded={"r0"},
            vocab=4,
        )
        lease = capture.enter_sample_tokens(runner, None)
        if position == 1:
            assert lease is not None
            rows = torch.zeros((1, 4), dtype=torch.float32)
            assert capture.capture_sampler_output(rows, None)
            capture.finish_sample_tokens(lease, _output(runner, rows, {"r0": 0}, discarded={"r0"}))
        else:
            assert lease is None
    with pytest.raises(capture.VllmCaptureError, match="observed rows=2 exceed max_rows=1"):
        capture.release_capture(handle)


def test_grammar_and_prompt_logprob_traffic_poison_before_capture():
    handle = _begin()
    runner = _runner()
    assert capture.enter_sample_tokens(runner, object()) is None
    with pytest.raises(capture.VllmCaptureError, match="grammar"):
        capture.release_capture(handle)

    handle = _begin(transaction_id="tx-prompt")
    runner = _runner()
    runner.num_prompt_logprobs = {"r0": 1}
    assert capture.enter_sample_tokens(runner, None) is None
    with pytest.raises(capture.VllmCaptureError, match="prompt-logprob"):
        capture.release_capture(handle)


def test_processed_logprob_mode_is_refused_before_it_can_capture_the_wrong_quantity():
    handle = _begin()
    runner = _runner()
    runner.sampler.logprobs_mode = "processed_logprobs"
    assert capture.enter_sample_tokens(runner, None) is None
    with pytest.raises(capture.VllmCaptureError, match="raw_logprobs"):
        capture.release_capture(handle)


def test_missing_ack_fails_and_stale_handle_cannot_release_new_generation():
    first = _begin(transaction_id="tx-one")
    _capture_one(first)
    chunk = capture.export_chunk(first, max_rows=1)
    assert chunk is not None
    stale_receipt = _receipt(chunk)
    with pytest.raises(capture.VllmCaptureError, match="missing chunk acknowledgement"):
        capture.release_capture(first)

    second = _begin(transaction_id="tx-two")
    _capture_one(second)
    second_chunk = capture.export_chunk(second, max_rows=1)
    assert second_chunk is not None
    with pytest.raises(capture.VllmCaptureError, match="missing chunk acknowledgement"):
        capture.release_capture(first)
    assert capture.active_transaction_id() == "tx-two"
    with pytest.raises(capture.VllmCaptureError, match="stale generation"):
        capture.acknowledge_chunk(second, stale_receipt)
    with pytest.raises(capture.VllmCaptureError, match="stale generation"):
        capture.release_capture(second)


def test_poison_is_sticky_across_abort_and_generation_changes_after_release():
    first = _begin(transaction_id="tx-one")
    generation = first.generation
    capture.poison_active("first failure")
    capture.abort_capture(first, "must not replace")
    with pytest.raises(capture.VllmCaptureError, match="first failure"):
        capture.release_capture(first)

    second = _begin(transaction_id="tx-two")
    assert second.process_incarnation == first.process_incarnation
    assert second.generation == generation + 1
    capture.abort_capture(second)
    with pytest.raises(capture.VllmCaptureError, match="capture aborted"):
        capture.release_capture(second)

    with pytest.raises(capture.VllmCaptureError, match="already retired"):
        _begin(transaction_id="tx-two")


def test_begin_refreshes_process_incarnation_and_inherited_slot_after_fork(monkeypatch):
    parent = _begin(transaction_id="parent")
    parent_incarnation = parent.process_incarnation
    monkeypatch.setattr(capture, "_PID_PROVIDER", lambda: 987654321)

    child = _begin(transaction_id="child")
    assert child.process_incarnation != parent_incarnation
    assert child.process_incarnation.startswith("987654321:")
    assert child.generation == 1
    with pytest.raises(capture.VllmCaptureError, match="stale or unknown"):
        capture.release_capture(parent)
    capture.abort_capture(child)
    with pytest.raises(capture.VllmCaptureError, match="capture aborted"):
        capture.release_capture(child)
