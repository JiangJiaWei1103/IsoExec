"""Check checkpoint-driven engine model routing and the absence of a deployment folder knob."""

import json

import pytest

from isoexec.integrations.skyrl import model_folder
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF

FOLDER = "isoexec.models.qwen3_5_35b_a3b"


def _checkpoint(tmp_path, raw=TINY_MOE_HF):
    (tmp_path / "config.json").write_text(json.dumps(raw))
    return str(tmp_path)


# the folder is a fact about the checkpoint


def test_there_is_no_deployment_field_for_the_folder():
    """The run has one model tier, so there is nothing for an operator to select. A field that
    could name a different folder could only ever name a wrong one."""
    assert not hasattr(model_folder, "CONFIG_FIELD")
    assert not hasattr(model_folder, "declared")
    import importlib

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("isoexec.integrations.skyrl.tier")


# the engine's half of the same answer


def test_the_engines_reach_the_same_folder_from_the_same_checkpoint(tmp_path):
    """vLLM and SGLang derive the same model folder from the checkpoint."""
    from types import SimpleNamespace

    from isoexec.runtimes.sglang.wrapper import component_model_folder as sglang_folder
    from isoexec.runtimes.vllm.registration import component_model_folder as vllm_folder

    path = _checkpoint(tmp_path)
    assert vllm_folder(SimpleNamespace(additional_config=None), path) == FOLDER
    assert sglang_folder(SimpleNamespace(), path) == FOLDER


def test_the_launcher_writes_no_model_folder_at_the_engines_door():
    """The knob is gone from this side entirely: there is no ``declare_to_engine``."""
    assert not hasattr(model_folder, "declare_to_engine")


def test_a_disagreeing_key_at_the_engines_door_refuses_by_name(tmp_path):
    """Both engines still READ an explicitly-set key -- a deployment may have one -- and refuse it
    when it names a different model than the checkpoint routes to."""
    from types import SimpleNamespace

    from isoexec.runtimes.engine_ops import BindingError
    from isoexec.runtimes.vllm.registration import COMPONENT_MODEL_KEY, component_model_folder

    path = _checkpoint(tmp_path)
    agreeing = SimpleNamespace(additional_config={"isoexec": {COMPONENT_MODEL_KEY: FOLDER}})
    assert component_model_folder(agreeing, path) == FOLDER
    other = SimpleNamespace(
        additional_config={"isoexec": {COMPONENT_MODEL_KEY: "isoexec.models.qwen3_5_9b"}}
    )
    with pytest.raises(BindingError, match="two models in one run"):
        component_model_folder(other, path)


# the public API host


def test_the_host_refuses_a_build_with_no_model():
    """``api.build(host='megatron')`` has no model of its own to fall back to."""
    from isoexec import api

    assert "component_model" in api.BUILD_OPTS["megatron"]
    assert "table" not in api.BUILD_OPTS["megatron"]
    with pytest.raises(api.ApiError, match="needs component_model="):
        api._build_megatron(None, placement=None, weights=None, device=None, carrier=None)


