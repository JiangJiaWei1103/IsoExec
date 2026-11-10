"""The Modal gate verifier must reject incomplete evidence without contacting Modal."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def gate(monkeypatch):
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

    modal = SimpleNamespace(
        Image=SimpleNamespace(from_registry=lambda *args: Image()), App=App,
        Volume=SimpleNamespace(from_name=lambda *args: None), Secret=SimpleNamespace(from_name=lambda *args: None),
        is_local=lambda: False,
    )
    monkeypatch.setitem(sys.modules, "modal", modal)
    path = Path(__file__).with_name("modal_slime_gate.py")
    spec = importlib.util.spec_from_file_location("_slime_gate_cpu", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def receipts(tmp_path):
    def write(name, value):
        (tmp_path / name).write_text(json.dumps(value))

    for sync in range(1, 4):
        write(f"weights_sync{sync}.json", {
            "source": {"parameters": 1}, "weight_version": str(sync), "successful_steps": min(sync - 1, 1),
            "engine_versions": [str(sync)],
            "engines": [{"ranks": [{"rank": rank, "parameters": 1, "verified_parameters": 1,
                                      "parameter_bytes": 16, "compared_bytes": 16} for rank in range(2)]}],
        })
    for rollout in range(2):
        write(f"full_logprob_rollout{rollout}.json", {"status": "PASS", "weight_versions": [str(rollout + 1)]})
    for rank in range(2):
        write(f"optimizer_step1.rank{rank}.json", {
            "successful_steps": 1, "gradients": {"nonfinite": 0}, "changed_parameters_all_ranks": 1,
        })
    return tmp_path


def verify(gate, path, num_rollout=2):
    return gate.verify(path, num_rollout=num_rollout, case={"gpus": 2, "engine_tp": 1, "engine_pp": 2})


def test_complete_two_rollout_receipts_pass(gate, receipts):
    assert verify(gate, receipts)["pass"]


@pytest.mark.parametrize("model", ["qwen3_5", "qwen2_moe"])
def test_launch_arch_args_match_checkpoint_validation_fields(gate, model):
    root = Path(__file__).parents[2] / "isoexec/models" / model / "tests/fixtures"
    path = next(root.glob("*.json"))
    raw = json.loads(path.read_text())
    text = raw.get("text_config", raw)
    args = gate.megatron_arch_args(raw)

    def value(flag):
        return float(args[args.index(flag) + 1])

    assert value("--norm-epsilon") == text["rms_norm_eps"]
    rope = text.get("rope_parameters", text)
    assert value("--rotary-base") == rope["rope_theta"]
    if "partial_rotary_factor" in rope:
        assert value("--rotary-percent") == rope["partial_rotary_factor"]
    if "shared_expert_intermediate_size" in text:
        assert value("--moe-shared-expert-intermediate-size") == text["shared_expert_intermediate_size"]


@pytest.mark.parametrize("missing", ["engine_rank", "engine_version", "trainer_rank", "w1_probe"])
def test_missing_rank_or_w1_probe_cannot_pass(gate, receipts, missing):
    if missing == "trainer_rank":
        (receipts / "optimizer_step1.rank1.json").unlink()
    elif missing == "w1_probe":
        assert not verify(gate, receipts, num_rollout=1)["pass"]
        return
    else:
        path = receipts / "weights_sync1.json"
        sync = json.loads(path.read_text())
        if missing == "engine_rank":
            sync["engines"][0]["ranks"].pop()
        else:
            sync["engine_versions"] = []
        path.write_text(json.dumps(sync))
    assert not verify(gate, receipts)["pass"]
