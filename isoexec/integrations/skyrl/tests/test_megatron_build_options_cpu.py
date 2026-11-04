"""Actual worker/public API/native constructors, stopped before native storage writes."""

from datetime import timedelta
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


def test_actual_worker_public_build_reaches_legacy_carrier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
) -> None:
    """Controlled CUDA installation/ordinal leaves; no fake framework or runtime stage."""
    framework = pytest.importorskip("skyrl.train.config.config")
    native = pytest.importorskip("megatron.core.transformer.transformer_config")
    from megatron.core import parallel_state as mpu
    from isoexec import api
    from isoexec.config import IsoExecConfig
    from isoexec.integrations.skyrl import megatron, model_folder
    from isoexec.models.qwen3_5_35b_a3b.config import TINY_DENSE_HF, import_hf
    from isoexec.models import component_model_for
    from isoexec.models.execution_profile import ExecutionProfile
    from isoexec.runtimes.megatron import host
    from isoexec.runtimes import trainer_installs
    from isoexec.ops.collectives import pik_tp_invariant
    from isoexec.sync import native_weight_sync
    from isoexec.runtimes.parallel import trivial_placement

    assert not torch.distributed.is_initialized()
    torch.distributed.init_process_group('gloo', init_method=(tmp_path / 'owner').as_uri(), rank=0, world_size=1,
                                        timeout=timedelta(seconds=10))
    request.addfinalizer(torch.distributed.destroy_process_group)
    group = torch.distributed.group.WORLD
    assert group is not None
    for name in ('get_tensor_model_parallel_world_size', 'get_data_parallel_world_size',
                 'get_pipeline_model_parallel_world_size', 'get_context_parallel_world_size',
                 'get_expert_tensor_parallel_world_size'):
        monkeypatch.setattr(mpu, name, lambda **kwargs: 1)
    for name in ('get_tensor_model_parallel_rank', 'get_data_parallel_rank', 'get_pipeline_model_parallel_rank'):
        monkeypatch.setattr(mpu, name, lambda **kwargs: 0)
    for name in ('get_tensor_model_parallel_group', 'get_data_parallel_group', 'get_pipeline_model_parallel_group'):
        monkeypatch.setattr(mpu, name, lambda **kwargs: group)
    monkeypatch.setattr(mpu, 'model_parallel_is_initialized', lambda: True)
    monkeypatch.setattr(host, 'mpu_process_groups', lambda: SimpleNamespace(**{name: group for name in host.PG_COLLECTION_FIELDS}))
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: torch.device('cpu'))
    # Optional MCore attention imports probe the architecture before we reach
    # its config constructor. Keep that probe on the CPU fixture's CUDA seam.
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device=None: (9, 0))
    monkeypatch.setattr(host, 'require_trainer_kernel_installs', lambda: None)
    events: list[tuple[Any, ...]] = []
    monkeypatch.setattr(native_weight_sync, 'declare_engine_placement', lambda **kwargs: None)
    def install(path: str | None = None, *, deterministic_attention_backward: bool = False) -> dict[str, Any]:
        events.append(('installer', deterministic_attention_backward))
        return {}
    monkeypatch.setattr(trainer_installs, 'install_trainer_kernels', install)
    def select_trainer_transport(side: str = 'TRAINER') -> str:
        events.append(('trainer_transport', side))
        return 'nccl'
    monkeypatch.setattr(pik_tp_invariant, 'select_trainer_transport', select_trainer_transport)
    profile = ExecutionProfile(text_only=True, mtp=False)
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    (checkpoint / 'config.json').write_text(json.dumps(TINY_DENSE_HF))
    model = component_model_for(str(checkpoint), execution_profile=profile)
    schema = import_hf(TINY_DENSE_HF)
    monkeypatch.setattr('isoexec.models.component_model_for', lambda *args, **kwargs: model)
    monkeypatch.setattr('isoexec.models.config_for', lambda *args, **kwargs: schema)
    monkeypatch.setattr(model_folder, 'execution_profile', lambda *args: profile)

    class ConstructorReached(Exception):
        pass
    def stop_after(constructor):
        def construct(*args: Any, **kwargs: Any):
            carrier = constructor(*args, **kwargs)
            assert isinstance(carrier, native.TransformerConfig)
            events.append(('carrier', carrier.deterministic_mode))
            raise ConstructorReached
        return construct
    monkeypatch.setattr(host, 'make_transformer_config', stop_after(host.make_transformer_config))
    cfg = framework.TrainerConfig()
    cfg.gradient_checkpointing = False
    cfg.policy.model.path = str(checkpoint)
    cfg.policy.megatron_config = framework.MegatronConfig(expert_tensor_parallel_size=1)
    setattr(cfg, '_isoexec_config', IsoExecConfig(engine_tp=1))
    worker = SimpleNamespace(cfg=cfg, _isoexec_section_name='policy', isoexec_model=None)
    monkeypatch.setattr(model_folder, 'source_config', lambda *args: None)
    for setting in (False, True):
        cfg.policy.megatron_config.transformer_config_kwargs = {'deterministic_mode': setting}
        events.clear()
        with pytest.raises(ConstructorReached):
            megatron.build_module(worker, wrap_with_ddp=False, ddp_config=None, lora_config=None, bf16=True)
        assert events == [('installer', setting), ('trainer_transport', 'TRAINER'), ('carrier', setting)]
        assert not hasattr(worker, 'actor_module')
    for invalid in (None, 0, 1, 'true'):
        cfg.policy.megatron_config.transformer_config_kwargs = {'deterministic_mode': invalid}
        events.clear()
        with pytest.raises(ValueError, match='deterministic_mode must be a bool'):
            megatron.build_module(worker, wrap_with_ddp=False, ddp_config=None, lora_config=None, bf16=True)
        assert not events
    assert 'deterministic_mode' in api.BUILD_OPTS['megatron']
    with pytest.raises(api.ApiError, match='unknown option'):
        api.build(schema, host='megatron', device='cpu', placement=trivial_placement(), component_model=model,
                  deterministic_mod=True)
    assert not torch.cuda.is_initialized()
