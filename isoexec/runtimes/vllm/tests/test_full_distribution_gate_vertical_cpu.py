"""Fake-CPU vertical slice for the production-shaped full-distribution primitives."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from isoexec.checks.full_distribution import FullDistributionRefusal, WeightIdentity
from isoexec.checks.full_distribution_transaction import (
    Disposition,
    FullDistributionTransaction,
    RequestLedger,
    RowDisposition,
    TrainerManifest,
    TrainerRowChunk,
)
from isoexec.runtimes.vllm import engagement
from isoexec.runtimes.vllm import full_distribution_capture as capture
from isoexec.runtimes.vllm import vllm_patches as patches

_WEIGHT = WeightIdentity("harness", "fake-worker-weights")
_VOCAB = 5


@pytest.fixture(autouse=True)
def _clean_worker(monkeypatch):
    capture._reset_for_tests()
    monkeypatch.setattr(capture, "_RUNTIME_READY_CHECK", lambda: None)
    monkeypatch.setattr(
        patches,
        "_CL_STATE",
        {"calls": 0, "rowinv_owned": 0, "incumbent": 0, "reported": 0},
    )
    yield
    capture._reset_for_tests()


def _runner() -> SimpleNamespace:
    parallel = SimpleNamespace(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=False,
        enable_eplb=False,
        world_size=1,
    )
    request = SimpleNamespace(
        mm_features=[],
        prompt_embeds=None,
        lora_request=None,
        sampling_params=SimpleNamespace(
            prompt_logprobs=None,
            stop=None,
            include_stop_str_in_output=False,
        ),
    )
    input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["request-0"],
        num_tokens_no_spec=torch.tensor([2], dtype=torch.int32),
        token_ids_cpu=torch.tensor([[5, 8, 0, 0]], dtype=torch.int32),
        is_token_ids=torch.tensor([[True, True, False, False]]),
        sampling_metadata=SimpleNamespace(max_num_logprobs=0, logprob_token_ids=None),
    )
    model = SimpleNamespace(_engagement_checked=True, table=object())
    return SimpleNamespace(
        execute_model_state=SimpleNamespace(
            logits=torch.zeros((1, _VOCAB), dtype=torch.bfloat16),
            spec_decode_metadata=None,
        ),
        input_batch=input_batch,
        optimistic_seq_lens_cpu=torch.tensor([2], dtype=torch.int32),
        discard_request_mask=SimpleNamespace(np=torch.tensor([False])),
        requests={"request-0": request},
        use_async_scheduling=False,
        speculative_config=None,
        num_prompt_logprobs={},
        sampler=SimpleNamespace(logprobs_mode="raw_logprobs"),
        parallel_config=parallel,
        vllm_config=SimpleNamespace(parallel_config=parallel, lora_config=None),
        get_model=lambda: model,
    )


def _capture_one_row(engine_row: torch.Tensor):
    handle = capture.begin_capture(
        "outer-rollout-0",
        _WEIGHT,
        score_temperature=1.0,
        expected_rows=1,
        expected_vocab=_VOCAB,
        expected_token_ids=3,
        max_rows=1,
        max_vocab=_VOCAB,
        max_token_ids=3,
        max_bytes=4 * (_VOCAB + 3),
    )
    counter = {"full_rows": 0}

    def rowinv(logits, **_kwargs):
        counter["full_rows"] += logits.shape[0]
        return engine_row

    compute_logprobs = patches._make_vllm_sampler_compute_logprobs(
        lambda _logits: pytest.fail("rowinv-owned output must not fall back"),
        rowinv,
        lambda: counter["full_rows"],
        lambda logits: logits,
        lambda: None,
    )
    runner = _runner()
    action = 1

    def sample_tokens(fake_runner, _grammar_output):
        got = compute_logprobs(torch.zeros((1, _VOCAB), dtype=torch.bfloat16))
        assert got is engine_row
        result = SimpleNamespace(
            req_ids=["request-0"],
            req_id_to_index={"request-0": 0},
            sampled_token_ids=[[action]],
            logprobs=SimpleNamespace(
                logprob_token_ids=torch.tensor([[action]], dtype=torch.int32),
                logprobs=got[:, action : action + 1].clone(),
            ),
            prompt_logprobs_dict={},
        )
        fake_runner.execute_model_state = None
        return result

    wrapped = engagement.after_sampling(sample_tokens)
    runtime_result = wrapped(runner, None)
    assert runtime_result.sampled_token_ids == [[action]]
    manifest = capture.freeze_capture(handle)
    dispositions = tuple(
        RowDisposition(item.occurrence, Disposition.TRAIN, item.sampled_logprob_bits) for item in manifest.occurrences
    )
    sealed = capture.seal_capture(handle, dispositions)
    return handle, sealed, dispositions, action


@pytest.mark.parametrize(
    "case",
    ["exact", "unsampled-bit-flip", "worker-abort-after-ack", "worker-restart-after-ack"],
)
def test_capture_transport_compare_cleanup_callback_vertical_slice(case: str):
    engine_source = torch.tensor([[-0.0, -1.25, -2.5, -3.75, -5.0]], dtype=torch.float32)
    expected = engine_source.clone()
    handle, sealed, dispositions, action = _capture_one_row(engine_source)

    comparison = FullDistributionTransaction(
        handle.key,
        expected_rows=1,
        expected_vocab=_VOCAB,
        expected_token_ids=3,
        max_rows=1,
        max_vocab=_VOCAB,
        max_token_ids=3,
        max_bytes=4 * (_VOCAB + 3),
    )
    trainer_manifest = TrainerManifest(
        handle.key,
        tuple(
            RequestLedger(ledger.request_id, tuple(list(ledger.token_ids))) for ledger in sealed.engine_manifest.ledgers
        ),
    )
    assert trainer_manifest.ledgers[0] is not sealed.engine_manifest.ledgers[0]
    comparison.seal(sealed, dispositions, trainer_manifest)
    engine_chunk = capture.export_chunk(handle, max_rows=1)
    assert engine_chunk is not None
    receipt = comparison.accept_engine_chunk(engine_chunk)
    acknowledgement = capture.acknowledge_chunk(handle, receipt)
    comparison.acknowledge_release(acknowledgement)

    if case == "worker-abort-after-ack":
        capture.abort_capture(handle, "worker failed after ack")
        with pytest.raises(capture.VllmCaptureError, match="worker failed after ack"):
            capture.release_capture(handle)
    elif case == "worker-restart-after-ack":
        capture._reset_for_tests()
        with pytest.raises(capture.VllmCaptureError, match="stale or unknown"):
            capture.release_capture(handle)
    else:
        worker_result = capture.release_capture(handle)
        assert worker_result is not None
        comparison.confirm_worker_release(worker_result.proof)

    # Neither producer nor transport storage can be the comparison verdict.
    engine_source.fill_(999.0)
    assert torch.equal(engine_chunk.rows.view(torch.int32), expected.view(torch.int32))
    trainer_rows = expected.clone()
    if case == "unsampled-bit-flip":
        trainer_rows.view(torch.int32)[0, 4] ^= 1
    sampled_bits = int(trainer_rows.view(torch.int32)[0, action].item()) & 0xFFFFFFFF
    trainer_chunk = TrainerRowChunk(
        handle.key,
        engine_chunk.chunk_index,
        _WEIGHT,
        0x3F800000,
        engine_chunk.occurrences,
        trainer_rows,
        (action,),
        (sampled_bits,),
    )
    callbacks: list[object] = []

    if case != "exact":
        expected_error = "transaction.bits" if case == "unsampled-bit-flip" else "worker_release proof is missing"
        with pytest.raises(FullDistributionRefusal, match=expected_error):
            comparison.compare_and_release((trainer_chunk,), callbacks.append)
        assert callbacks == []
        assert comparison.receipt is None
        assert capture.active_transaction_id() is None
        return

    final = comparison.compare_and_release((trainer_chunk,), lambda receipt: callbacks.append(receipt) or receipt)
    assert callbacks == [final]
    assert final.verified_rows == 1
    assert comparison.retained_bytes == 0
    assert capture.active_transaction_id() is None
    with pytest.raises(FullDistributionRefusal, match="state=consumed"):
        comparison.compare_and_release((), callbacks.append)
