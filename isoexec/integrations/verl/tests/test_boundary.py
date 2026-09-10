import pytest

pytest.importorskip("verl.utils")
import torch
from tensordict import TensorDict

from isoexec.checks.weights import SENTINEL_DIGEST, SENTINEL_HANDSHAKE, SENTINEL_VERSION, encode_json
from isoexec.integrations.verl.config import IntegrationError
from isoexec.integrations.verl.scoring import packed_batch
from isoexec.integrations.verl.weights import StreamHeader


def tensor(data, dtype=torch.uint8):
    return torch.tensor(data, dtype=dtype, device="cpu")


def test_envelope_survives_bucket_boundaries():
    header = StreamHeader()
    assert header.unpack([(SENTINEL_HANDSHAKE, encode_json({"test": True}, device="cpu"))]) == []
    payload = tensor([1., 2.], torch.float32)
    assert header.unpack([(SENTINEL_VERSION, tensor(list(b"1"))), ("lm.head", payload)])[0][1] is payload
    header.unpack([(SENTINEL_DIGEST, tensor([0] * 32))])
    header.finish()
    assert header.version == "1"


def test_payload_without_sender_is_refused():
    with pytest.raises(IntegrationError, match="follow handshake/version"):
        StreamHeader().unpack([("lm.head", tensor([1]))])


def test_missing_trailer_is_refused():
    header = StreamHeader()
    header.unpack([(SENTINEL_HANDSHAKE, encode_json({}, device="cpu")),
                   (SENTINEL_VERSION, tensor(list(b"1")))])
    with pytest.raises(IntegrationError, match="incomplete"):
        header.finish()


def test_duplicate_control_is_refused():
    header = StreamHeader()
    value = encode_json({}, device="cpu")
    with pytest.raises(IntegrationError, match="duplicate"):
        header.unpack([(SENTINEL_HANDSHAKE, value), (SENTINEL_HANDSHAKE, value)])


def batch(temperature):
    values = tensor([10, 11, 12, 20, 21], torch.int64)
    offsets = tensor([0, 3, 5], torch.int64)
    nested = torch.nested.nested_tensor_from_jagged(values, offsets)
    return TensorDict({"input_ids": nested, "temperature": tensor(temperature, torch.float32)}, batch_size=[2])


def test_packing_keeps_token_storage_and_temperature():
    original = batch([0.7, 0.7])
    ids, offsets, targets, temperature = packed_batch(original)
    assert ids.data_ptr() == original["input_ids"].values().data_ptr()
    assert offsets.data_ptr() == original["input_ids"].offsets().data_ptr()
    assert torch.equal(targets, tensor([11, 12, 20, 21, 10], torch.int64))
    assert temperature == float(tensor([0.7], torch.float32)[0])


def test_mixed_sampling_temperature_refuses():
    with pytest.raises(IntegrationError, match="one sampling temperature"):
        packed_batch(batch([0.7, 1.0]))


def test_preupdate_gate_masks_padding_and_refuses_valid_token_drift():
    from types import SimpleNamespace
    from isoexec.integrations.verl.training import check_scores
    rollout = tensor([[-1., -2., float('nan')]], torch.float32)
    trainer = tensor([[-1., -2., 99.]], torch.float32)
    batch = SimpleNamespace(batch={"rollout_log_probs": rollout, "old_log_probs": trainer,
                                   "response_mask": tensor([[1, 1, 0]], torch.bool)})
    assert check_scores(batch)["isoexec/verified_tokens"] == 2
    trainer[0, 1] += 1e-6
    with pytest.raises(IntegrationError, match="mismatch"):
        check_scores(batch)


def test_preupdate_gate_refuses_nan_on_valid_token():
    from types import SimpleNamespace
    from isoexec.integrations.verl.training import check_scores
    value = tensor([[float('nan')]], torch.float32)
    batch = SimpleNamespace(batch={"rollout_log_probs": value, "old_log_probs": value,
                                   "response_mask": tensor([[1]], torch.bool)})
    with pytest.raises(IntegrationError, match="non-finite"):
        check_scores(batch)


@pytest.mark.parametrize("result", [None, {}, {"success": False, "message": "bad digest"}])
def test_sglang_update_failure_cannot_resume(result):
    from isoexec.integrations.verl.sglang import require_update_success
    with pytest.raises(IntegrationError, match="SGLang rejected"):
        require_update_success(result, "end")


def test_native_model_yaml_defaults_resolve_with_one_flag():
    from pathlib import Path
    import verl
    from omegaconf import OmegaConf
    from verl.utils.config import omega_conf_to_dataclass
    from isoexec.integrations.verl.config import validate_model

    config = OmegaConf.load(Path(verl.__file__).parent / "trainer/config/model/hf_model.yaml")
    config.path = "/mnt/local_store/isoexec-fixtures/tiny_qwen35_moe"
    if not Path(config.path).is_dir():
        pytest.skip("local gate checkpoint unavailable")
    config.enable_isoexec = True
    config.load_tokenizer = False
    model = omega_conf_to_dataclass(config)
    assert model.enable_isoexec
    assert validate_model(model).hidden == 256


def test_driver_derives_score_temperature_without_changing_sampling():
    from omegaconf import OmegaConf
    from isoexec.integrations.verl.training import prepare
    cfg = OmegaConf.create({"actor_rollout_ref": {"model": {"enable_isoexec": True},
                            "rollout": {"name": "vllm", "temperature": 0.7,
                                        "calculate_log_probs": False}}, "algorithm": {}})
    OmegaConf.set_struct(cfg, True)
    prepare(cfg)
    assert cfg.actor_rollout_ref.model.isoexec_score_temperature == 0.7
    assert cfg.actor_rollout_ref.rollout.temperature == 0.7
    assert cfg.actor_rollout_ref.rollout.calculate_log_probs


def test_native_megatron_yaml_recompute_defaults():
    from pathlib import Path
    import verl
    from omegaconf import OmegaConf
    from isoexec.integrations.verl.config import recompute_options
    config = OmegaConf.load(Path(verl.__file__).parent / "trainer/config/engine/megatron.yaml")
    assert recompute_options(config) == (False, 1)
    config.override_transformer_config.recompute_granularity = "full"
    assert recompute_options(config) == (True, 1)


def test_sglang_nonleader_failure_cannot_be_overwritten_by_leader_success():
    from isoexec.integrations.verl.sglang import require_rank_outcomes
    success = {"success": True, "message": "applied"}
    assert require_rank_outcomes([(True, success), (False, None)], "chunk") is success
    with pytest.raises(IntegrationError, match="source rank failed"):
        require_rank_outcomes([(True, success), (False, {"success": False, "message": "source rank failed"})], "chunk")
    with pytest.raises(IntegrationError, match="expected one SGLang TP leader"):
        require_rank_outcomes([(False, None)], "chunk")


def test_native_vllm_json_compilation_settings_preserve_capture_sizes():
    from isoexec.schema import ModelConfig
    from isoexec.runtimes.vllm.registration import _engine_kwargs_for_model
    cfg = ModelConfig(model_id="fixture", hidden=8, vocab=16, padded_vocab=16)
    result = _engine_kwargs_for_model(
        {"compilation_config": '{"cudagraph_capture_sizes": [1, 2]}'}, cfg, cudagraph_mode="NONE")
    assert result["compilation_config"]["cudagraph_capture_sizes"] == [1, 2]
    assert result["enforce_eager"]
    for invalid in ("[]", "not-json", 3):
        with pytest.raises(ValueError, match="compilation_config"):
            _engine_kwargs_for_model({"compilation_config": invalid}, cfg)


def test_vllm_dataclass_compilation_settings_are_shallow_init_fields_only():
    from dataclasses import dataclass, field
    from types import MappingProxyType
    from isoexec.schema import ModelConfig
    from isoexec.runtimes.vllm.registration import _engine_kwargs_for_model
    @dataclass
    class Compilation:
        cudagraph_capture_sizes: list = field(default_factory=lambda: [1, 2])
        unset: object = None
        derived: int = field(default=7, init=False)
    source = Compilation()
    cfg = ModelConfig(model_id="fixture", hidden=8, vocab=16, padded_vocab=16)
    result = _engine_kwargs_for_model({"compilation_config": source}, cfg)["compilation_config"]
    assert result["cudagraph_capture_sizes"] is source.cudagraph_capture_sizes
    assert "unset" not in result and "derived" not in result
    result = _engine_kwargs_for_model({"compilation_config": MappingProxyType({"cudagraph_capture_sizes": [3]})}, cfg)
    assert result["compilation_config"]["cudagraph_capture_sizes"] == [3]


def test_preupdate_failure_preserves_bounded_token_diagnostics(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from isoexec.integrations.verl.training import check_scores
    monkeypatch.setenv("ISOEXEC_SCORE_FAILURE_DIR", str(tmp_path))
    rollout = torch.zeros((40, 2), dtype=torch.float32)
    trainer = torch.ones_like(rollout)
    mask = torch.ones_like(rollout, dtype=torch.bool)
    batch = SimpleNamespace(batch={"rollout_log_probs": rollout, "old_log_probs": trainer,
                                   "response_mask": mask, "input_ids": torch.arange(120).reshape(40, 3)})
    with pytest.raises(IntegrationError, match="mismatch"):
        check_scores(batch)
    saved = torch.load(tmp_path / "score-failure.pt", weights_only=True)
    assert saved["input_ids"].shape == (32, 3)
    assert torch.equal(saved["input_ids"], batch.batch["input_ids"][:32])
    assert saved["batch_row_indices"].tolist() == list(range(32))
