"""Prescore-only runner coverage/zero-update checks, without Modal or CUDA."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def runner(monkeypatch):
    class App:
        def __init__(self, *args):
            pass

        def function(self, **kwargs):
            return lambda fn: fn

        local_entrypoint = function

    class Image:
        def run_commands(self, *args):
            return self

        def env(self, *args):
            return self

    modal = SimpleNamespace(Image=SimpleNamespace(from_registry=lambda *args: Image()), App=App,
                            Volume=SimpleNamespace(from_name=lambda *args, **kwargs: None),
                            is_local=lambda: False)
    monkeypatch.setitem(sys.modules, "modal", modal)
    # Import the unchanged bootstrap with Modal declarations disabled, then the
    # actual copied/narrowed runner. Neither test starts an app or GPU process.
    for name in ("modal_slime_gate", "_sglang_prescore_only_cpu"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    path = Path(__file__).with_name("modal_sglang_prescore_only.py")
    spec = importlib.util.spec_from_file_location("_sglang_prescore_only_cpu", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def receipts(tmp_path):
    def write(name, value):
        (tmp_path / name).write_text(json.dumps(value))

    weights = {"sha256": "a" * 64, "parameters": 1, "bytes": 16}
    for sync in (1, 2):
        write(f"weights_sync{sync}.json", {
            "source": {"parameters": 1, "bytes": 16}, "weight_version": str(sync), "successful_steps": 0,
            "verify_weights": True, "engine_versions": [str(sync)],
            "engines": [{"ranks": [{"rank": 0, "parameters": 1, "verified_parameters": 1,
                                      "parameter_bytes": 16, "compared_bytes": 16}]}],
        })
        write(f"prescore_only_sync{sync}.rank0.json", {"successful_steps": 0, "optimizer_step_attempts": 0,
                                                      "weights": weights, "weight_version": str(sync)})
    write("prescore_only.rank0.json", {
        "rollout_id": 0, "max_optimizer_steps": 0, "successful_steps_before": 0, "successful_steps_after": 0,
        "optimizer_step_attempts": 0, "sample_indices": [0, 1], "response_lengths": [8, 5],
        "expected_rows": 13, "vocab_size": 248320, "expected_elements": 13 * 248320,
        "expected_bytes": 13 * 248320 * 4, "weights_before": weights, "weights_after": weights,
    })
    write("full_logprob_rollout0.json", {
        "status": "PASS", "global_step": 0, "rollout_id": 0, "successful_steps_before": 0,
        "rows": 13, "vocab_size": 248320, "compared_elements": 13 * 248320,
        "shape_dp_pp_cp_tp": [1, 1, 1, 1], "participant_completions": 1, "forward_calls": 1,
        "trainer_temperature": 1.0, "weight_versions": ["1"],
    })
    return tmp_path


def test_full_vocabulary_zero_step_receipts_pass(runner, receipts):
    result = runner.verify(receipts)
    assert result["pass"], result
    assert result["compared_bytes"] == 13 * 248320 * 4
    assert result["successful_optimizer_steps"] == 0


@pytest.mark.parametrize("missing", ["weights_sync1.json", "weights_sync2.json", "prescore_only_sync1.rank0.json",
                                     "prescore_only_sync2.rank0.json", "prescore_only.rank0.json",
                                     "full_logprob_rollout0.json"])
def test_missing_receipt_fails(runner, receipts, missing):
    (receipts / missing).unlink()
    assert not runner.verify(receipts)["pass"]


@pytest.mark.parametrize("mutation", ["optimizer_receipt", "attempted_step", "successful_step", "selected_token_only",
                                      "missing_rows", "wrong_version", "wrong_bytes", "changed_W0", "wrong_shape",
                                      "wrong_model_vocab", "extra_rollout", "unverified_weights"])
def test_incomplete_or_nonzero_step_evidence_fails(runner, receipts, mutation):
    name = "full_logprob_rollout0.json"
    row = json.loads((receipts / name).read_text())
    if mutation == "optimizer_receipt":
        (receipts / "optimizer_step1.rank0.json").write_text('{"successful_steps":1}')
    elif mutation == "attempted_step":
        name = "prescore_only.rank0.json"
        row = json.loads((receipts / name).read_text())
        row["optimizer_step_attempts"] = 1
    elif mutation == "successful_step":
        name = "weights_sync1.json"
        row = json.loads((receipts / name).read_text())
        row["successful_steps"] = 1
    elif mutation == "selected_token_only":
        row["compared_elements"] = row["rows"]
    elif mutation == "missing_rows":
        row["rows"] -= 1
    elif mutation == "wrong_version":
        row["weight_versions"] = ["2"]
    elif mutation == "wrong_bytes":
        name = "prescore_only.rank0.json"
        row = json.loads((receipts / name).read_text())
        row["expected_bytes"] -= 4
    elif mutation == "changed_W0":
        name = "prescore_only_sync2.rank0.json"
        row = json.loads((receipts / name).read_text())
        row["weights"]["sha256"] = "b" * 64
    elif mutation == "wrong_shape":
        row["shape_dp_pp_cp_tp"] = [1, 1, 1, 2]
    elif mutation == "wrong_model_vocab":
        row["vocab_size"] = 1024
    elif mutation == "extra_rollout":
        (receipts / "full_logprob_rollout1.json").write_text(json.dumps(row))
    else:
        name = "weights_sync1.json"
        row = json.loads((receipts / name).read_text())
        row["engines"][0]["ranks"][0]["compared_bytes"] -= 1
    (receipts / name).write_text(json.dumps(row))
    assert not runner.verify(receipts)["pass"]


def test_arguments_allow_only_one_rollout_with_no_update(runner):
    root = Path(__file__).resolve().parents[2]
    raw = json.loads((root / "isoexec/models/qwen3_5/tests/fixtures/qwen3_5_0_8b.json").read_text())
    args = runner.slime_args("/model", "/data", Path("/gate"), raw)
    value = lambda flag: args[args.index(flag) + 1]
    assert value("--isoexec-max-optimizer-steps") == "0"
    assert value("--num-rollout") == "1"
    assert value("--isoexec-model-package") == "isoexec.models.qwen3_5"
    assert value("--tensor-model-parallel-size") == value("--pipeline-model-parallel-size") == "1"
    assert value("--rollout-num-gpus") == value("--rollout-num-gpus-per-engine") == "1"
    assert "--isoexec-full-logprobs" in args and "--isoexec-verify-weights" in args
    assert "--isoexec-fault" not in args
    compile(runner.ACTOR, "isoexec_prescore_only_actor.py", "exec")
    compile(runner.DRIVER, "isoexec_prescore_only_driver.py", "exec")
    assert "optimizer.step" in runner.ACTOR and "max_optimizer_steps\"] != 0" in runner.ACTOR
