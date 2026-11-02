"""Native configuration/rank metadata proof; no process groups, CUDA or scheduling."""

from importlib import metadata as installed_metadata
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import isoexec.nn as inn
from isoexec.model.v2.capture import capture
from isoexec.model.v2.metadata import prepare_metadata
from isoexec.model.v2.tests.test_capture_cpu import Model, example_inputs
from isoexec.nn.inspect import inventory
from isoexec.runtimes.megatron.checkpoint import HostTopology, param_attributes
from isoexec.runtimes.megatron.mesh import has_expert_tensors, validate_expert_mesh
from isoexec.schema import Axis, ShardError


def test_actual_worker_admission_reaches_deterministic_installer_before_model_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real configuration/adapter caller; stop at installer, never run a CUDA kernel."""
    framework = pytest.importorskip("skyrl.train.config.config")
    integration = pytest.importorskip("isoexec.integrations.skyrl.megatron")
    pytest.importorskip("megatron.core.transformer.transformer_config")
    from isoexec.config import IsoExecConfig
    from isoexec.runtimes import trainer_installs
    from isoexec.sync import native_weight_sync

    events: list[Any] = []
    class InstallerReached(Exception):
        pass
    def install(path: str, *, deterministic_attention_backward: bool = False) -> dict[str, Any]:
        events.append(("install", path, deterministic_attention_backward))
        raise InstallerReached
    monkeypatch.setattr(trainer_installs, "install_trainer_kernels", install)
    monkeypatch.setattr(native_weight_sync, "declare_engine_placement", lambda **kwargs: events.append(("placement", kwargs)))
    for version in (1, 2):
        cfg = framework.TrainerConfig()
        cfg.policy.model.path = "checkpoint-unread-before-installer"
        cfg.policy.megatron_config = framework.MegatronConfig(tensor_model_parallel_size=2,
            pipeline_model_parallel_size=2, expert_tensor_parallel_size=1)
        setattr(cfg, "_isoexec_config", IsoExecConfig(engine_tp=2))
        # SkyRL's Worker carries the root isoexec_model. A native source reads only its
        # driver-resolved configuration, and native construction refuses gradient checkpointing.
        isoexec_model = {"source": {"api_version": 2, "package": "author_package"}} if version == 2 else None
        if version == 2:
            cfg.gradient_checkpointing = False
            monkeypatch.setattr(integration.model_folder, "source_config", lambda *args: (object(), {}))
        worker = SimpleNamespace(cfg=cfg, isoexec_model=isoexec_model, _isoexec_section_name="policy")
        for request in (None, False, True):
            kwargs = {} if request is None else {"deterministic_mode": request}
            cfg.policy.megatron_config.transformer_config_kwargs = kwargs
            events.clear()
            integration.validate_model_options(cfg.policy.megatron_config)
            with pytest.raises(InstallerReached):
                integration.build_module(worker, wrap_with_ddp=False, ddp_config=None, lora_config=None, bf16=True)
            # Only V1 declares the engine placement for its own weight synchronization.
            placement = [("placement", {"tp": 2, "ep": None})] if version == 1 else []
            assert events == [*placement, ("install", cfg.policy.model.path, request is True)]
            assert not hasattr(worker, "actor_module")
        for invalid in (None, 1, "true"):
            cfg.policy.megatron_config.transformer_config_kwargs = {"deterministic_mode": invalid}
            events.clear()
            with pytest.raises(ValueError, match="deterministic_mode must be a bool"):
                integration.build_module(worker, wrap_with_ddp=False, ddp_config=None, lora_config=None, bf16=True)
            assert not events and not hasattr(worker, "actor_module")
        cfg.policy.megatron_config.transformer_config_kwargs = {"hidden_dropout": 0.1}
        with pytest.raises(ValueError, match="does not support.*hidden_dropout"):
            integration.validate_model_options(cfg.policy.megatron_config)
    assert not torch.cuda.is_initialized()


def test_actual_native_config_mesh_admits_dense_etp1_and_preserves_expert_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real SDK computes different dense/expert grids at native ETP=1."""
    native = pytest.importorskip("megatron.core.parallel_state")
    framework = pytest.importorskip("skyrl.train.config.config")
    integration = pytest.importorskip("isoexec.integrations.skyrl.megatron")
    from isoexec.runtimes.megatron import v2
    from isoexec.runtimes.parallel import placement_from_spec
    from isoexec.runtimes.precision import pin_fp32_ieee

    assert installed_metadata.version("megatron-core") == "0.20.0+b3393bbb0"
    mc = framework.MegatronConfig(tensor_model_parallel_size=2, pipeline_model_parallel_size=2,
                                 expert_model_parallel_size=1, expert_tensor_parallel_size=1)
    dense_grid = native.RankGenerator(tp=2, ep=1, dp=1, pp=2, cp=1, order="tp-cp-ep-dp-pp")
    expert_grid = native.RankGenerator(tp=1, ep=1, dp=2, pp=2, cp=1, order="tp-cp-ep-dp-pp")
    assert dense_grid.world_size == expert_grid.world_size == 4
    assert dense_grid.get_ranks("tp") == [[0, 1], [2, 3]]
    assert dense_grid.get_ranks("dp-cp") == [[0], [1], [2], [3]]
    assert expert_grid.get_ranks("tp") == [[0], [1], [2], [3]]
    assert expert_grid.get_ranks("dp") == [[0, 1], [2, 3]]
    assert dense_grid.get_ranks("pp") == expert_grid.get_ranks("pp") == [[0, 2], [1, 3]]

    integration.validate_mesh(None, mc, None)
    dense = Model()
    declared = inventory(dense)
    assert not has_expert_tensors(declared)
    validate_expert_mesh(declared, tp=2, ep=1, etp=mc.expert_tensor_parallel_size)
    # Dense DDP's real native owner is the dense DP group: no expert buffers.
    assert all(param_attributes(tensor, HostTopology(tp_size=2))["allreduce"] is True
               for tensor in declared.tensors.values())
    buffers = pytest.importorskip("megatron.core.distributed.param_and_grad_buffer")
    parameters = list(dense.parameters())
    for parameter in parameters:
        setattr(parameter, "allreduce", True)
    assert all(not key.is_expert_parallel
               for key in buffers.group_params_for_buffers(parameters, grad_reduce_in_fp32=True))
    tp_axis = Axis(2, 0, object())
    placement = placement_from_spec(integration.isoexec_placement_spec(tp=2),
                                    tp=tp_axis, pp=Axis(2, 0, object()), etp=tp_axis,
                                    ep=Axis(1, 0), dp=Axis(1, 0), cp=Axis(1, 0))
    topo = HostTopology.from_placement(placement)
    assert topo.etp_size == 1 and topo.expt_tp_size == placement.etp.size == 2
    assert mc.expert_tensor_parallel_size == 1

    pin_fp32_ieee()
    metadata = prepare_metadata(dense, capture(dense, example_inputs()))
    monkeypatch.setattr(native, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(native, "get_expert_tensor_parallel_world_size", lambda: 1)
    carrier = v2.make_transformer_config(metadata, topo)
    assert carrier.expert_tensor_parallel_size == 1
    assert carrier.tensor_model_parallel_size == 2 and carrier.pipeline_model_parallel_size == 2
    # Offline callers keep the native degree they explicitly supplied.
    monkeypatch.setattr(native, "model_parallel_is_initialized", lambda: False)
    explicit = HostTopology(tp_size=2, pp_size=2, etp_size=2, expt_tp_size=2)
    assert v2.make_transformer_config(metadata, explicit).expert_tensor_parallel_size == 2

    experts = inventory(inn.MoE(hidden=16, num_experts=4, top_k=2, intermediate=8))
    assert has_expert_tensors(experts)
    with pytest.raises(ShardError, match="expert_tensor_parallel_size=1"):
        validate_expert_mesh(experts, tp=2, ep=1, etp=1)
    validate_expert_mesh(experts, tp=2, ep=1, etp=2)
    validate_expert_mesh(experts, tp=2, ep=2, etp=1)
    with pytest.raises(ShardError, match="expert_tensor_parallel_size=2"):
        validate_expert_mesh(experts, tp=2, ep=2, etp=2)
    with pytest.raises(ShardError, match="needs declared expert tensors"):
        validate_expert_mesh(declared, tp=2, ep=2, etp=1)
    # The V2 native caller reaches the same refusal before constructing a
    # carrier or reading checkpoint tensors; a helper-only test is insufficient.
    routed = Model()
    routed.units[0].ffn = inn.MoE(hidden=16, num_experts=4, top_k=2, intermediate=8)
    routed_metadata = prepare_metadata(routed, capture(routed, example_inputs()))
    monkeypatch.setattr(native, "model_parallel_is_initialized", lambda: True)
    with pytest.raises(ShardError, match="expert_tensor_parallel_size=1"):
        v2.make_transformer_config(routed_metadata, topo)
    monkeypatch.setattr(native, "get_expert_tensor_parallel_world_size", lambda: 2)
    assert v2.make_transformer_config(routed_metadata, topo).expert_tensor_parallel_size == 2
    assert not torch.cuda.is_initialized()
