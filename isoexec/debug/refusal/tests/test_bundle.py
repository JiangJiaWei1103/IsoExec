import json
from types import SimpleNamespace

import pytest
import torch

from isoexec.checks import Refusal
from isoexec.integrations.skyrl.audit import check_difference
from isoexec.debug.refusal import bundle


def batch():
    return {
        "sequences": torch.arange(30).reshape(3, 10),
        "loss_mask": torch.ones(3, 6),
        "response_mask": torch.ones(3, 6),
        "rollout_logprobs": torch.zeros(3, 6),
        "uids": ["a", "b", "c"],
        "prompt_lengths": [4, 3, 4],
        "response_lengths": [6, 6, 6],
    }


def test_divergence_positions_and_nonfinite():
    b = batch()
    trainer = torch.zeros(3, 6)
    trainer[1, 2:5] = 0.125
    trainer[2, 4] = float("nan")
    index = bundle.divergence_index(b, trainer)
    assert index[0] == {
        "batch_idx": 1,
        "uid": "b",
        "onset_position": 6,
        "onset_score_position": 2,
        "onset_region": "response",
        "left_censored": False,
        "onset_scope": "observed response divergence",
        "run_length": 3,
        "differing_tokens": 3,
        "last_position": 8,
        "max_diff": 0.125,
    }
    assert index[1]["batch_idx"] == 2 and index[1]["onset_position"] == 8


def test_workspace_and_symlink_refused(tmp_path, monkeypatch):
    for path in ("/home/ray/default", "/home/ray/default/refusals"):
        monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", path)
        with pytest.raises(Refusal, match="forbidden"):
            bundle.root_dir()
    alias = tmp_path / "workspace"
    alias.symlink_to("/home/ray/default", target_is_directory=True)
    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(alias / "refusals"))
    with pytest.raises(Refusal, match="forbidden"):
        bundle.root_dir()


def test_partial_weights_preserve_batch_and_original_refusal(tmp_path, monkeypatch):
    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    monkeypatch.setattr(bundle, "process_receipt", lambda: {"arch_impls": {"norms": "cpu"}})
    b = batch()
    trainer = torch.ones(3, 6)

    def save(path):
        (path / "partial").write_text("partial")
        raise OSError("disk failed")

    with pytest.raises(Refusal, match="exact-zero") as error:
        check_difference(
            torch.ones(18),
            batch=b,
            trainer_logprobs=trainer,
            context=lambda: {"run_name": "test", "step": 25, "weight_bytes": 32},
            save_trainer_weights=save,
        )
    path = next((tmp_path / "test").iterdir())
    assert str(path) in str(error.value)
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["weights"]["status"] == "partial"
    recorded = torch.load(path / "batch.pt", weights_only=False)
    assert recorded["sequences"].shape == (3, 10)
    assert recorded["difference"].shape == (3, 6)
    assert len(json.loads((path / "divergence.json").read_text())) == 3


def test_insufficient_space_writes_other_evidence(tmp_path, monkeypatch):
    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    monkeypatch.setattr(bundle, "process_receipt", lambda: {"arch_impls": {}})
    monkeypatch.setattr(bundle.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))

    def forbidden(_):
        pytest.fail("weight writer called without sufficient space")

    path = bundle.write_bundle(
        batch=batch(), trainer_logprobs=torch.ones(3, 6), context={"weight_bytes": 100}, save_trainer_weights=forbidden
    )
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["weights"]["reason"] == "insufficient free space"
    assert (path / "batch.pt").is_file()


def test_clean_gate_never_builds_context():
    check_difference(torch.zeros(1), context=lambda: pytest.fail("clean gate captured receipt"))


def test_run_symlink_cannot_escape_root(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    (root / "run").symlink_to("/home/ray/default", target_is_directory=True)
    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(root))
    with pytest.raises(Refusal, match="escapes"):
        bundle.write_bundle(batch=batch(), trainer_logprobs=torch.ones(3, 6), context={"run_name": "run"})


def test_first_response_divergence_does_not_claim_prompt_was_clean():
    index = bundle.divergence_index(batch(), torch.ones(3, 6))
    assert index[0]["left_censored"]
    assert "prompt origin cannot be excluded" in index[0]["onset_scope"]


def test_failed_remote_receipt_still_exports_exact_model_with_static_context(tmp_path, monkeypatch):
    from dataclasses import dataclass
    from pathlib import Path

    from isoexec.integrations.skyrl.audit import _training_context
    import isoexec

    @dataclass
    class Placement:
        colocate_all: bool = True

    @dataclass
    class Policy:
        model: object

    @dataclass
    class Model:
        path: str

    @dataclass
    class TrainerConfig:
        run_name: str
        placement: Placement
        policy: Policy

    @dataclass
    class Config:
        trainer: TrainerConfig

    model_path = tmp_path / "model"
    model_path.mkdir()
    fixture = Path(isoexec.__file__).parent / "models/qwen3_5_35b_a3b/tests/fixtures/qwen3_5_9b_config.json"
    (model_path / "config.json").write_bytes(fixture.read_bytes())

    def broken_receipt():
        raise OSError("receipt collection failed")

    trainer = SimpleNamespace(
        cfg=Config(TrainerConfig("durable", Placement(), Policy(Model(str(model_path))))),
        global_step=25,
        dispatch=SimpleNamespace(isoexec_refusal_receipts=broken_receipt),
        _isoexec_engine_artifacts=[],
    )
    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path / "bundles"))
    monkeypatch.setattr(bundle, "process_receipt", lambda: {"arch_impls": {}})
    monkeypatch.setattr(bundle.shutil, "disk_usage", lambda _: SimpleNamespace(free=1 << 50))

    def save(path):
        (path / "exact-gate-time-model").write_text("saved")

    with pytest.raises(Refusal, match="exact-zero"):
        check_difference(
            torch.ones(18),
            batch=batch(),
            trainer_logprobs=torch.ones(3, 6),
            context=lambda: _training_context(trainer),
            save_trainer_weights=save,
        )
    path = next((tmp_path / "bundles/durable").iterdir())
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["step"] == 25 and manifest["model_path"] == str(model_path)
    assert manifest["weight_bytes"] > 0 and manifest["weights"]["status"] == "complete"
    assert manifest["errors"][0]["part"] == "trainer_receipts"
    assert (path / "weights/exact-gate-time-model").is_file() and (path / "batch.pt").is_file()


def test_skyrl_receipt_uses_loaded_checkout_without_rediscovery(tmp_path, monkeypatch):
    package = tmp_path / "loaded-checkout" / "skyrl"
    package.mkdir(parents=True)
    monkeypatch.setitem(bundle.sys.modules, "skyrl", SimpleNamespace(__file__=str(package / "__init__.py")))
    monkeypatch.setattr(bundle.importlib.util, "find_spec", lambda name: pytest.fail("loaded origin must win"))
    monkeypatch.setattr(bundle, "source_receipt", lambda path: {"selected": str(path)})
    assert bundle._skyrl_source_receipt() == {"selected": str(package.resolve())}


def test_skyrl_receipt_discovers_paired_checkout_without_import(tmp_path, monkeypatch):
    package = tmp_path / "paired-checkout" / "skyrl"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('raise RuntimeError("must not import the runtime")\n')
    monkeypatch.delitem(bundle.sys.modules, "skyrl", raising=False)
    monkeypatch.syspath_prepend(str(package.parent))
    monkeypatch.setattr(bundle, "source_receipt", lambda path: {"selected": str(path)})
    assert bundle._skyrl_source_receipt() == {"selected": str(package.resolve())}
    assert "skyrl" not in bundle.sys.modules


def test_skyrl_receipt_reports_missing_source(tmp_path, monkeypatch):
    monkeypatch.delitem(bundle.sys.modules, "skyrl", raising=False)
    monkeypatch.setattr(bundle.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(bundle, "source_receipt", lambda path: pytest.fail("no guessed source checkout"))
    assert bundle._skyrl_source_receipt()["status"] == "unavailable"


def test_skyrl_receipt_namespace_origin_must_be_unique(tmp_path, monkeypatch):
    monkeypatch.setattr(bundle, "source_receipt", lambda path: {"selected": str(path)})
    monkeypatch.setitem(bundle.sys.modules, "skyrl", SimpleNamespace(__path__=[str(tmp_path)]))
    assert bundle._skyrl_source_receipt() == {"selected": str(tmp_path.resolve())}
    monkeypatch.setitem(bundle.sys.modules, "skyrl", SimpleNamespace(__path__=[str(tmp_path), str(tmp_path / "other")]))
    assert bundle._skyrl_source_receipt()["status"] == "unavailable"
