"""Strict score gate and compatibility boundaries, without capture side effects."""

import pytest
import torch

from isoexec.checks import Refusal
from isoexec.integrations.skyrl import audit


def test_exact_zero_passes():
    audit.check_difference(torch.zeros(1024))


@pytest.mark.parametrize("value", [1e-9, -1e-9, float("nan"), float("inf"), -float("inf")])
def test_nonzero_or_nonfinite_refuses(value):
    with pytest.raises(Refusal, match="exact-zero"):
        audit.check_difference(torch.tensor([0.0, value]))


def test_training_gate_requires_no_capture_metadata_or_export(monkeypatch):
    batch = {"rollout_logprobs": torch.zeros(4), "loss_mask": torch.ones(4)}
    monkeypatch.setattr(torch, "save", lambda *args, **kwargs: pytest.fail("production gate exported tensors"))
    audit.check_training_batch(batch, torch.zeros(4), torch.zeros(4))
    with pytest.raises(Refusal, match="exact-zero"):
        audit.check_training_batch(batch, torch.ones(4), torch.ones(4))


def test_refusal_capture_rejects_a_run_directory_symlink(tmp_path, monkeypatch):
    from isoexec.debug.refusal.bundle import output_path

    outside = tmp_path.parent / "outside"
    outside.mkdir(exist_ok=True)
    (tmp_path / "linked").symlink_to(outside, target_is_directory=True)
    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    with pytest.raises(Refusal, match="escapes configured root"):
        output_path(tmp_path / "linked" / "step1")
    assert not list(outside.iterdir())


def test_comparison_requires_both_operands_and_trainable_tokens():
    with pytest.raises(Refusal, match="requires rollout_logprobs"):
        audit.require_comparison({"rollout_logprobs": None}, torch.zeros(1))
    with pytest.raises(Refusal, match="requires rollout_logprobs"):
        audit.require_comparison({"rollout_logprobs": torch.zeros(1)}, None)
    with pytest.raises(Refusal, match="no trainable response tokens"):
        audit.require_comparison({"rollout_logprobs": torch.zeros(4), "loss_mask": torch.zeros(4)}, torch.zeros(4))


def _engine_receipt(*, step=7, verdict="clean", **mismatches):
    hashes = {key: {} for key in audit._HARD_ENGINE_MISMATCHES}
    hashes.update(mismatches)
    return {"step": step, "verdict": verdict, "weight_hashes": hashes, "artifact_dir": "/capture/rank0"}


def test_engine_weight_error_refuses_even_when_all_scored_tokens_match():
    from types import SimpleNamespace

    class Batch(dict):
        metadata = {"uids": ["a"], "request_sessions": ["a_0"], "pad_size": 0}

    batch = Batch(
        sequences=torch.ones(1, 3, dtype=torch.long),
        attention_mask=torch.ones(1, 3),
        response_mask=torch.ones(1, 2),
        loss_mask=torch.ones(1, 2),
        rollout_logprobs=torch.zeros(1, 2),
    )
    trainer = SimpleNamespace(
        global_step=7,
        _isoexec_engine_artifacts=[_engine_receipt(generation_mismatches={"unused.weight": {"chunks": [0]}})],
    )
    with pytest.raises(Refusal, match="engine resident weight mismatch before optimizer"):
        audit.check_training_batch(
            trainer, batch, torch.zeros(1, 2), torch.zeros(2), save_trainer_weights=lambda path: None
        )


def test_engine_receipts_require_current_complete_checks_but_allow_pointer_churn():
    from types import SimpleNamespace

    trainer = SimpleNamespace(global_step=7, _isoexec_engine_artifacts=[])
    with pytest.raises(Refusal, match="no completed engine worker receipts"):
        audit.require_engine_receipts(trainer)
    trainer._isoexec_engine_artifacts = [_engine_receipt(step=6)]
    with pytest.raises(Refusal, match="stale engine worker receipt"):
        audit.require_engine_receipts(trainer)
    trainer._isoexec_engine_artifacts = [_engine_receipt(verdict="sync-mismatch")]
    trainer._isoexec_engine_artifacts[0]["weight_hashes"]["cross_step_storage_changes"] = {"w": {}}
    audit.require_engine_receipts(trainer)
    trainer._isoexec_engine_artifacts[0]["weight_hashes"]["post_sync_physical_mismatches"] = {"packed": {}}
    with pytest.raises(Refusal, match="post_sync_physical_mismatches"):
        audit.require_engine_receipts(trainer)


def test_trainer_resident_and_reshard_proofs_are_required_before_optimizer():
    from types import SimpleNamespace

    receipt = {
        "trainer_weights": {
            "verdict": "clean",
            "weight_version": "run:0001",
            "provenance": {"verdict": "clean"},
        }
    }
    trainer = SimpleNamespace(dispatch=SimpleNamespace(isoexec_refusal_receipts=lambda: [receipt]))
    audit.require_trainer_receipts(trainer)
    receipt["trainer_weights"]["verdict"] = "trainer-state-mismatch"
    with pytest.raises(Refusal, match="trainer resident or reshard"):
        audit.require_trainer_receipts(trainer)
    receipt["trainer_weights"]["verdict"] = "clean"
    receipt["trainer_weights"]["provenance"]["verdict"] = "reshard-provenance-mismatch"
    with pytest.raises(Refusal, match="trainer resident or reshard"):
        audit.require_trainer_receipts(trainer)


def test_engine_roster_refuses_a_missing_worker_on_one_server():
    begin = {
        "engine0": {"body": {"results": [{"step": 7, "started": True, "worker": {"pid": 10, "rank": 0}}]}},
        "engine1": {"body": {"results": [{"step": 7, "started": True, "worker": {"pid": 11, "rank": 1}}]}},
    }
    roster = audit.begin_engine_roster(begin, ["engine0", "engine1"], 7)
    end = {
        "engine0": {"body": {"results": [{"step": 7, "process_receipt": {"pid": 10, "rank": 0}}]}},
        "engine1": {"body": {"results": []}},
    }
    with pytest.raises(Refusal, match="returned no worker receipts"):
        audit.end_engine_roster(end, roster)


@pytest.mark.parametrize("difference", [1e-9, float("nan"), float("inf")])
def test_native_skyrl_scoring_refuses_before_training(difference):
    from types import SimpleNamespace

    trainer_module = pytest.importorskip("skyrl.train.trainer")
    events = []

    class Batch(dict):
        metadata = {"response_length": 2}

        def select(self, **kwargs):
            return self

    batch = Batch(
        sequences=torch.ones(1, 3, dtype=torch.long),
        attention_mask=torch.ones(1, 3),
        rollout_logprobs=torch.zeros(1, 2),
        loss_mask=torch.ones(1, 2),
    )

    def forward(*args, **kwargs):
        events.append("score")
        return torch.tensor([[0.0, difference]])

    trainer = SimpleNamespace(
        cfg=SimpleNamespace(trainer=SimpleNamespace(enable_isoexec=True, rollout_logprob_comparison="action")),
        has_critic=False,
        ref_model=None,
        _skip_policy_forward=lambda batch: False,
        _execute_forward_pass=forward,
        _isoexec_save_refusal_weights=lambda path: pytest.fail("unconfigured refusal capture exported weights"),
        dispatch=SimpleNamespace(empty_cache=lambda: events.append("empty-cache")),
        all_metrics={},
    )
    with pytest.raises(Refusal, match="exact-zero"):
        trainer_module.RayPPOTrainer.fwd_logprobs_values_reward(trainer, batch)
        events.append("training")
    assert events == ["score", "empty-cache"]
