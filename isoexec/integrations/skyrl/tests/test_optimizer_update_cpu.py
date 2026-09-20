"""CPU checks for optimizer diagnostics at the native SkyRL lifecycle boundaries."""

import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("skyrl.train.config")
pytest.importorskip("megatron.core")

from isoexec.core.flags import FLAGS, SIDE_LOCAL_SWITCHES, TRAIN
from isoexec.integrations.skyrl import audit, megatron, scoring


@pytest.fixture
def update_core(monkeypatch):
    module = ModuleType("isoexec.debug.refusal.trainer_update")
    calls = []

    def check(stage, optimizer, phase):
        calls.append((stage, optimizer, phase))
        return {"phase": phase}

    module.check_update = check
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return calls


def test_update_flag_is_default_off_side_local_and_forwarded(monkeypatch):
    flag = next(flag for flag in FLAGS if flag.name == "ISOEXEC_REFUSAL_UPDATES")
    assert flag.default == "0" and flag.read_sides == {"trainer"}
    assert flag.forwarded_by == (TRAIN,)
    assert flag.name in SIDE_LOCAL_SWITCHES
    from isoexec.runtimes.environment import resolved_environment

    monkeypatch.setenv(flag.name, "1")
    assert resolved_environment("unused")[flag.name] == "1"


def test_actual_skyrl_job_runtime_environment_forwards_update_flag(monkeypatch):
    from skyrl.train.config.config import SkyRLTrainConfig
    from skyrl.train.utils import utils

    cfg = SkyRLTrainConfig()
    cfg.trainer.enable_isoexec = True
    cfg.trainer.strategy = "megatron"
    cfg.trainer.policy.model.path = "unused"
    monkeypatch.setenv("ISOEXEC_REFUSAL_UPDATES", "1")
    # Only the unrelated hardware capability probe is replaced in this CPU test.
    monkeypatch.setattr(utils, "peer_access_supported", lambda **kwargs: True)
    env = utils.prepare_runtime_environment(cfg)
    assert env["ISOEXEC_REFUSAL_UPDATES"] == "1"
    assert env["ISOEXEC_MODEL_PATH"] == "unused"


@pytest.mark.parametrize("value", [None, "0"])
def test_disabled_check_does_not_inspect_worker_or_import_core(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("ISOEXEC_REFUSAL_UPDATES", raising=False)
    else:
        monkeypatch.setenv("ISOEXEC_REFUSAL_UPDATES", value)
    monkeypatch.setitem(sys.modules, "isoexec.debug.refusal.trainer_update", None)
    assert megatron.check_optimizer_update(object(), "before-finalize") is None


def test_enabled_check_resolves_policy_stage(monkeypatch, update_core):
    stage, optimizer, chunks = object(), object(), [object()]
    worker = SimpleNamespace(actor_module=chunks, optimizer=optimizer)
    monkeypatch.setenv("ISOEXEC_REFUSAL_UPDATES", "1")
    monkeypatch.setattr(scoring, "_find_isoexec_stage", lambda modules: stage if modules is chunks else None)
    assert megatron.check_optimizer_update(worker, "before-finalize") == {"phase": "before-finalize"}
    assert update_core == [(stage, optimizer, "before-finalize")]


def test_enabled_check_refuses_missing_stage(monkeypatch, update_core):
    monkeypatch.setenv("ISOEXEC_REFUSAL_UPDATES", "1")
    monkeypatch.setattr(scoring, "_find_isoexec_stage", lambda modules: None)
    with pytest.raises(RuntimeError, match="requires an IsoExec Megatron stage"):
        megatron.check_optimizer_update(SimpleNamespace(actor_module=[], optimizer=object()), "before-finalize")
    assert update_core == []


def test_completion_check_runs_after_the_native_copy_drain(monkeypatch):
    from isoexec.runtimes.megatron import optimizer_sync

    events = []
    worker = SimpleNamespace(optimizer=object(), actor_module=[object()])
    monkeypatch.setattr(optimizer_sync, "finish_optimizer_step", lambda *args: events.append("drain"))
    monkeypatch.setattr(megatron, "check_optimizer_update", lambda worker, phase: events.append(phase))
    megatron.finish_optimizer_step(worker)
    assert events == ["drain", "after-step"]


@pytest.mark.parametrize("enabled", [False, True])
def test_real_worker_brackets_finalize_and_checks_before_grad_buffers_are_cleared(monkeypatch, enabled):
    worker_module = pytest.importorskip("skyrl.backends.skyrl_train.workers.megatron.megatron_worker")
    events = []
    worker = SimpleNamespace(
        cfg=SimpleNamespace(enable_isoexec=enabled),
        optimizer=object(),
        model=SimpleNamespace(run_pending_grad_sync=lambda: events.append("finalize")),
        strategy=SimpleNamespace(optimizer_step=lambda *args, **kwargs: events.append("optimizer")),
        scheduler=object(),
        actor_module=[SimpleNamespace(zero_grad_buffer=lambda: events.append("clear"))],
        _micro_batches_accumulated=4,
    )
    monkeypatch.setattr(megatron, "check_optimizer_update", lambda worker, phase: events.append(phase))
    monkeypatch.setattr(megatron, "finish_optimizer_step", lambda worker: events.append("finish"))
    assert worker_module.MegatronPolicyWorkerBase.optim_step(worker) is None
    expected = ["before-finalize", "finalize", "after-finalize", "optimizer", "finish", "clear"]
    assert events == (expected if enabled else ["finalize", "optimizer", "clear"])
    assert worker._micro_batches_accumulated == 0


def test_inference_only_worker_refuses_before_diagnostic_or_finalize(monkeypatch):
    worker_module = pytest.importorskip("skyrl.backends.skyrl_train.workers.megatron.megatron_worker")
    with pytest.raises(RuntimeError, match="no optimizer"):
        worker_module.MegatronPolicyWorkerBase.optim_step(SimpleNamespace(optimizer=None))


def test_trainer_receipt_attaches_update_evidence(monkeypatch):
    from isoexec.common import vocabulary
    from isoexec.debug.refusal import bundle

    update = {"artifact_dir": "/external/update", "verdict": "clean", "update": 3}
    stage = SimpleNamespace(
        unified=SimpleNamespace(cfg=object()),
        _isoexec_trainer_scoring_receipt={"artifact_dir": "/external/scoring", "verdict": "clean"},
        _isoexec_trainer_sync={"provenance": {"verdict": "clean"}},
        _isoexec_trainer_update=update,
    )
    monkeypatch.setattr(scoring, "_find_isoexec_stage", lambda chunks: stage)
    monkeypatch.setattr(bundle, "process_receipt", lambda *, model: {"host": "trainer"})
    monkeypatch.setattr(vocabulary, "sub_tensor_table", lambda cfg: {"x": SimpleNamespace(shape=(2,), dtype="fp32")})
    receipt = audit.trainer_receipt(SimpleNamespace(actor_module=[]))
    assert receipt["trainer_update"] is update and receipt["weight_bytes"] == 8
    del stage._isoexec_trainer_update
    assert "trainer_update" not in audit.trainer_receipt(SimpleNamespace(actor_module=[]))


def test_training_context_includes_update_artifacts_and_verdict():
    @dataclass
    class Placement:
        policy_num_gpus_per_node: int = 8

    @dataclass
    class Config:
        trainer: object

    config = Config(
        SimpleNamespace(
            run_name="run", placement=Placement(), policy=SimpleNamespace(model=SimpleNamespace(path="model"))
        )
    )
    update = {"artifact_dir": "/external/update", "verdict": "clean", "update": 3}
    trainer = SimpleNamespace(
        cfg=config,
        global_step=2,
        _isoexec_engine_artifacts=[],
        dispatch=SimpleNamespace(
            isoexec_refusal_receipts=lambda: [
                {
                    "weight_bytes": 8,
                    "trainer_weights": {"artifact_dir": "/external/scoring"},
                    "trainer_update": update,
                }
            ]
        ),
    )
    context = audit._training_context(trainer)
    assert context["errors"] == []
    assert "/external/update" in context["engine_artifacts"]
    assert {"side": "trainer-update", **update} in context["weight_hashes"]
