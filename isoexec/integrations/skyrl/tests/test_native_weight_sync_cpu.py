"""Native weight sync preserves registered state across complete chunked updates."""

import importlib
import sys
from dataclasses import dataclass
from types import ModuleType

import pytest
import torch

from isoexec.integrations.skyrl.tests import test_native_models_cpu
from isoexec.model.realization.graph import clone_graph_module
from isoexec.model.realization.storage import allocate_tensors
from isoexec.model.realization.tests import test_weights_cpu
from isoexec.model.realization.tp import shard_parameter_shapes
from isoexec.ops.collectives.tp_tree import bind_row_parallel
from isoexec.runtimes.vllm import _binding as vllm_binding
from isoexec.runtimes.vllm.model import VllmModel
from isoexec.runtimes.vllm.tests import test_definition_cpu

framework = test_native_models_cpu.framework
worker = test_native_models_cpu.worker
qwen_stage = test_weights_cpu.qwen_stage
production_bindings = test_definition_cpu.production_bindings
tp_group = test_definition_cpu.tp_group
vllm_config = test_definition_cpu.vllm_config


@dataclass(frozen=True)
class ParamMeta:
    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]


@pytest.fixture
def pair(framework, worker, qwen_stage, vllm_config, monkeypatch):
    base = ModuleType("vllm.distributed.weight_transfer.base")
    base.ParamMeta, base.WeightSource = ParamMeta, object
    monkeypatch.setitem(sys.modules, base.__name__, base)
    source_module = importlib.import_module("isoexec.integrations.skyrl.weight_source")
    modules = framework.integration.build_module(
        worker, wrap_with_ddp=True, ddp_config=None, lora_config=None, bf16=True,
    )
    source = source_module.IsoExecWeightSource(modules, torch.bfloat16)
    rollout = VllmModel(qwen_stage, hf_config=worker.source.build_config(worker.raw), vllm_config=vllm_config)
    return modules[0].module, source, rollout


def test_metadata_and_chunks_use_current_parameters_without_hf_conversion(pair):
    policy, source, rollout = pair
    parameters = dict(rollout.named_parameters(remove_duplicate=False))
    pointers = {name: value.data_ptr() for name, value in parameters.items()}
    weights = list(source)
    metadata = source.metadata()

    assert [(item.name, item.dtype, item.shape) for item in metadata] == [
        (name, tensor.dtype, tuple(tensor.shape)) for name, tensor in weights
    ]
    assert {name for name, _ in weights} == {name for name, _ in rollout.named_parameters()}
    assert "head.weight" not in dict(weights)
    rollout.start_weight_update()
    for start in range(0, len(weights), 3):
        chunk = weights[start:start + 3]
        assert rollout.load_weights(chunk) == {name for name, _ in chunk}
    rollout.finish_weight_update()

    for name, tensor in weights:
        assert torch.equal(rollout.get_parameter(name), tensor)
    assert rollout.body.embed.weight is rollout.head.weight
    assert torch.equal(rollout.body.get_parameter("layers.0.mixer.out_norm"),
                       policy.graph_module.get_parameter("layers.0.mixer.out_norm"))
    for name, parameter in parameters.items():
        assert rollout.get_parameter(name) is parameter and parameter.data_ptr() == pointers[name]

    with torch.no_grad():
        policy.graph_module.embed.weight.fill_(0.75)
    current = dict(source)
    assert current["body.embed.weight"].data_ptr() == policy.graph_module.embed.weight.data_ptr()
    assert torch.equal(current["body.embed.weight"], torch.full_like(current["body.embed.weight"], 0.75))
    rollout.start_weight_update()
    rollout.load_weights(iter(source))
    rollout.finish_weight_update()
    assert rollout.head.weight is parameters["head.weight"]
    assert torch.equal(rollout.head.weight, current["body.embed.weight"])


def test_finish_rejects_partial_update_and_new_start_can_replace_it(pair):
    _, source, rollout = pair
    weights = list(source)
    rollout.start_weight_update()
    rollout.load_weights(weights[:-1])
    with pytest.raises(ValueError, match="missing parameters"):
        rollout.finish_weight_update()
    with pytest.raises(ValueError, match="failed"):
        rollout.load_weights(weights[-1:])
    rollout.start_weight_update()
    rollout.load_weights(iter(source))
    rollout.finish_weight_update()


@pytest.mark.parametrize("failure", ["name", "shape", "dtype", "iterator"])
def test_failed_chunk_cannot_be_finished_even_after_prior_full_coverage(pair, failure):
    _, source, rollout = pair
    weights = list(source)
    name, tensor = weights[0]
    rollout.start_weight_update()
    rollout.load_weights(weights)

    def invalid():
        if failure == "iterator":
            raise RuntimeError("source iteration failed")
        yield ("unknown.weight" if failure == "name" else name,
               tensor[:1] if failure == "shape" else tensor.float() if failure == "dtype" else tensor)

    with pytest.raises((ValueError, RuntimeError)):
        rollout.load_weights(invalid())
    with pytest.raises(ValueError, match="failed"):
        rollout.finish_weight_update()


def test_tied_values_must_agree_across_chunks(pair):
    _, source, rollout = pair
    incoming = dict(source)["body.embed.weight"]
    parameter = rollout.head.weight
    rollout.start_weight_update()
    assert rollout.load_weights([("body.embed.weight", incoming)]) == {"body.embed.weight"}
    assert rollout.load_weights([("head.weight", incoming.clone())]) == {"head.weight"}
    with pytest.raises(ValueError, match="conflicting"):
        rollout.load_weights([("head.weight", incoming + 1)])
    assert rollout.head.weight is rollout.body.embed.weight is parameter
    assert torch.equal(parameter, incoming)


def test_update_calls_require_one_active_operation(pair):
    _, _, rollout = pair
    with pytest.raises(ValueError, match="No weight update"):
        rollout.finish_weight_update()
    rollout.start_weight_update()
    with pytest.raises(ValueError, match="already active"):
        rollout.start_weight_update()


@pytest.mark.parametrize("rank", [0, 1])
def test_tp2_receiver_selects_full_tensor_coordinates_and_preserves_registered_state(
    pair, qwen_stage, vllm_config, monkeypatch, rank,
):
    policy, source, _ = pair
    for parameter in policy.graph_module.parameters():
        with torch.no_grad():
            parameter.copy_(torch.arange(parameter.numel()).reshape(parameter.shape))
    weights = list(source)
    group = torch.distributed.ProcessGroup(rank, 2)
    monkeypatch.setattr(sys.modules["vllm.distributed"], "get_tp_group",
                        lambda: type("Group", (), {"device_group": group})())
    # The fixture's row-parallel check expects its TP1 group; this receiver binds the TP2 group.
    monkeypatch.setattr(vllm_binding, "bind_row_parallel", bind_row_parallel)
    vllm_config.parallel_config.tensor_parallel_size = 2
    vllm_config.compilation_config.static_forward_context.clear()
    rollout = VllmModel(qwen_stage, hf_config=policy.hf_config, vllm_config=vllm_config)
    parameters = dict(rollout.named_parameters(remove_duplicate=False))
    pointers = {name: parameter.data_ptr() for name, parameter in parameters.items()}
    full = dict(weights)
    rollout.start_weight_update()
    for start in range(0, len(weights), 3):
        rollout.load_weights(weights[start:start + 3])
    rollout.finish_weight_update()
    expected = {
        "body.embed.weight": full["body.embed.weight"][64 * rank:64 * (rank + 1)],
        "body.layers.0.mlp.down": full["body.layers.0.mlp.down"][:, 16 * rank:16 * (rank + 1)],
        "body.norm.weight": full["body.norm.weight"],
        "body.layers.0.mixer.conv_w": full["body.layers.0.mixer.conv_w"]
            [list(range(8 * rank, 8 * (rank + 1))) + list(range(16 + 8 * rank, 24 + 8 * rank))
             + list(range(32 + 8 * rank, 40 + 8 * rank))],
    }
    for name, tensor in expected.items():
        assert torch.equal(rollout.get_parameter(name), tensor)
    assert rollout.head.weight is rollout.body.embed.weight
    assert all(rollout.get_parameter(name) is parameter and parameter.data_ptr() == pointers[name]
               for name, parameter in parameters.items())
    rollout.start_weight_update()
    with pytest.raises(ValueError, match="full tensor shape"):
        rollout.load_weights([("body.embed.weight", rollout.body.embed.weight.detach().clone())])
    with pytest.raises(ValueError, match="failed"):
        rollout.finish_weight_update()


def test_tp2_export_metadata_needs_no_collectives_and_iteration_reads_current_shards(pair, qwen_stage, monkeypatch):
    from isoexec.integrations.skyrl.weight_source import IsoExecWeightSource

    policy, _, _ = pair
    local = clone_graph_module(qwen_stage.module)
    shard_parameter_shapes(local, tp_size=2, side="trainer")
    allocate_tensors(local, device=torch.device("cpu"))
    policy.graph_module = local
    policy.pg_collection.tp = torch.distributed.ProcessGroup(0, 2)
    source = IsoExecWeightSource([policy], torch.bfloat16)
    metadata = source.metadata()
    shapes = dict(qwen_stage.module.named_parameters())
    assert [(item.name, item.dtype, item.shape) for item in metadata] == [
        ("body." + name, parameter.dtype, tuple(parameter.shape)) for name, parameter in shapes.items()
    ]
    called = []

    def gather(parts, tensor, *, group):
        assert group is policy.pg_collection.tp
        called.append(tensor)
        parts[0].copy_(tensor)
        parts[1].copy_(tensor + 1)

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    with torch.no_grad():
        for parameter in local.parameters():
            parameter.fill_(2)
    weights = dict(source)
    assert torch.equal(weights["body.embed.weight"], torch.cat((torch.full((64, 16), 2), torch.full((64, 16), 3))))
    assert torch.equal(weights["body.layers.0.mlp.down"],
                       torch.cat((torch.full((16, 16), 2), torch.full((16, 16), 3)), dim=1))
    assert torch.equal(weights["body.norm.weight"], torch.full((16,), 2))
    assert called and "head.weight" not in weights
    with torch.no_grad():
        local.embed.weight.fill_(4)
    assert dict(source)["body.embed.weight"][0, 0].item() == 4
