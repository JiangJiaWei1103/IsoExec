"""Native weight sync preserves registered state across complete chunked updates."""

import importlib
import sys
from dataclasses import dataclass
from types import ModuleType

import pytest
import torch

from isoexec.integrations.skyrl.tests import test_native_models_cpu
from isoexec.model.realization.tests import test_weights_cpu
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
