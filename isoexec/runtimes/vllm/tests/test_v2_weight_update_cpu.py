"""Full tensors update only the V2 storage owned by this rank."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from isoexec.checks import Refusal
from isoexec.model.v2.tests.test_prepare_cpu import _fixture, _materialize
from isoexec.runtimes.vllm.v2 import V2VLLMWrapper
from isoexec.schema import torch_dtype


def _wrapper(prepared) -> V2VLLMWrapper:
    wrapper = V2VLLMWrapper.__new__(V2VLLMWrapper)
    nn.Module.__init__(wrapper)
    wrapper.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16, quantization=None),
    )
    wrapper.runtime = SimpleNamespace(prepared=prepared)
    wrapper._prepared_stage_update = None
    wrapper._prepared_stage_update_failed = False
    return wrapper


def _full_tensors(prepared) -> dict[str, torch.Tensor]:
    specs = prepared.preparation.sharding.plan(prepared.placement)
    return {
        name: torch.full(spec.full_shape, index + 1, dtype=torch_dtype(spec.dtype))
        for index, (name, spec) in enumerate(specs.items())
    }


def test_weight_update_copies_parameters_and_synced_buffers_in_place(tmp_path) -> None:
    _source, preparation, stages, checkpoint, _initial = _fixture(tmp_path, ((0, 2),))
    (prepared,) = _materialize(stages, preparation, checkpoint)
    wrapper = _wrapper(prepared)
    model = prepared.module
    values = _full_tensors(prepared)
    embedding = model.get_parameter("lexicon.weight")
    constant = model.get_buffer("constant").clone()

    wrapper.start_weight_update()
    items = list(values.items())
    wrapper.load_weights(items[: len(items) // 2])
    wrapper.load_weights(items[len(items) // 2 :])
    result = wrapper.finish_weight_update()

    assert model.get_parameter("lexicon.weight") is embedding
    assert model.get_parameter("readout.weight") is embedding
    assert torch.equal(embedding, values["lexicon.weight"])
    assert torch.equal(model.get_buffer("offset"), values["offset"])
    assert torch.equal(model.get_buffer("constant"), constant)
    assert result == {"received": len(values), "updated": len(prepared.specs)}


def test_weight_update_accepts_nonlocal_tensors_in_whole_model_stream(tmp_path) -> None:
    _source, preparation, stages, checkpoint, _initial = _fixture(tmp_path)
    prepared = _materialize(stages, preparation, checkpoint)[0]
    wrapper = _wrapper(prepared)
    values = _full_tensors(prepared)

    assert set(values) - set(prepared.specs)
    wrapper.start_weight_update()
    wrapper.load_weights(values.items())

    assert wrapper.finish_weight_update() == {
        "received": len(values),
        "updated": len(prepared.specs),
    }


@pytest.mark.parametrize("failure", ["duplicate", "unknown", "shape", "dtype"])
def test_weight_update_refuses_invalid_chunks(tmp_path, failure: str) -> None:
    _source, preparation, stages, checkpoint, _initial = _fixture(tmp_path, ((0, 2),))
    (prepared,) = _materialize(stages, preparation, checkpoint)
    wrapper = _wrapper(prepared)
    values = _full_tensors(prepared)
    name, value = next(iter(values.items()))
    if failure == "duplicate":
        chunk = [(name, value), (name, value)]
    elif failure == "unknown":
        chunk = [("unknown", value)]
    elif failure == "shape":
        chunk = [(name, value.flatten())]
    else:
        chunk = [(name, value.float())]

    wrapper.start_weight_update()
    with pytest.raises(Refusal):
        wrapper.load_weights(chunk)


def test_weight_update_refuses_duplicate_name_across_chunks(tmp_path) -> None:
    _source, preparation, stages, checkpoint, _initial = _fixture(tmp_path, ((0, 2),))
    (prepared,) = _materialize(stages, preparation, checkpoint)
    wrapper = _wrapper(prepared)
    name, value = next(iter(_full_tensors(prepared).items()))

    wrapper.start_weight_update()
    wrapper.load_weights([(name, value)])
    with pytest.raises(Refusal, match="duplicate weight name"):
        wrapper.load_weights([(name, value)])


def test_weight_update_rejects_stream_missing_local_tensor(tmp_path) -> None:
    _source, preparation, stages, checkpoint, _initial = _fixture(tmp_path, ((0, 2),))
    (prepared,) = _materialize(stages, preparation, checkpoint)
    wrapper = _wrapper(prepared)
    values = _full_tensors(prepared)
    values.pop(next(iter(prepared.specs)))

    wrapper.start_weight_update()
    wrapper.load_weights(values.items())
    with pytest.raises(Refusal, match="missing required weight names"):
        wrapper.finish_weight_update()
