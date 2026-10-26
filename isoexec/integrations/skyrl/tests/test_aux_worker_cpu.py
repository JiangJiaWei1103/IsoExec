"""Native driver registration precedes Ray's policy-method capture."""

import importlib
from typing import Any, cast

import pytest

from isoexec.integrations.skyrl.aux_worker import install_policy_worker
from isoexec.integrations.skyrl.tests.test_config_cpu import config
from isoexec.integrations.skyrl.tests.test_optimizer_update_cpu import framework  # noqa: F401


def test_native_driver_selects_scoped_policy_actor_before_setup(framework, monkeypatch):
    import ray

    native, _ = framework
    from skyrl.train.entrypoints.main_base import BasePPOExp

    integration = importlib.import_module("isoexec.integrations.skyrl.config")
    # Earlier config tests may already have selected the IsoExec actor.
    original_actor = ray.remote(num_gpus=1)(native.MegatronPolicyWorkerBase)
    original_ref = native.RefWorker
    original_method = native.MegatronPolicyWorkerBase.forward_backward
    monkeypatch.setattr(native, "PolicyWorker", original_actor)
    monkeypatch.setattr(integration.dependencies, "check", lambda **kwargs: [])
    monkeypatch.setattr(integration, "prepare_checkpoints", lambda trainer: None)
    monkeypatch.setattr(integration, "source_config", lambda *args: (object(), {}))
    monkeypatch.setattr("isoexec.integrations.skyrl.trainer_profile.v2_trainer_capture_bound", lambda cfg: 0)
    monkeypatch.setattr("isoexec.runtimes.vllm.preinstance.preinstance_facts",
                        lambda *args, **kwargs: type("Facts", (), {"has_gdn": False})())
    monkeypatch.setattr("skyrl.train.entrypoints.main_base.get_tokenizer", lambda *args, **kwargs: object())
    for name in ("get_train_dataset", "get_eval_dataset", "get_colocate_pg"):
        monkeypatch.setattr(BasePPOExp, name, lambda self: None)
    cfg = config()
    cfg.trainer.disable_fast_tokenizer = False
    # The real constructor calls resolve before _setup_trainer lazily imports
    # PolicyWorker. No actor, CUDA context, dataset or model is constructed here.
    BasePPOExp(cast(Any, cfg))
    registered = native.PolicyWorker
    assert registered is not original_actor
    captured = registered.__ray_metadata__.modified_class
    assert issubclass(captured, native.MegatronPolicyWorkerBase)
    assert captured.forward_backward.__module__ == "isoexec.integrations.skyrl.aux_worker"
    assert native.MegatronPolicyWorkerBase.forward_backward is original_method
    assert native.RefWorker is original_ref
    install_policy_worker()
    assert native.PolicyWorker is registered
