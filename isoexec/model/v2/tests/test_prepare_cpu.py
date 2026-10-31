"""Local storage preparation preserves authored identities and fails closed."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from transformers.core_model_loading import WeightConverter

import isoexec.nn as inn
from isoexec.model.v2.capture import capture
from isoexec.model.v2.metadata import prepare_metadata
from isoexec.model.v2.partition import StageModule, partition
from isoexec.model.v2.prepare import ModelPreparation, PreparedStage, materialize_stage
from isoexec.model.v2.sharding import tensor_plan_facts
from isoexec.model.v2.tests.test_capture_cpu import Block, Model, example_inputs
from isoexec.model.v2.weights import CheckpointMapping
from isoexec.ops.abstract import AbstractOpTable
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import Axis, ShardError, replicated
from isoexec.weights import AddScalar


class BufferedModel(Model):
    offset: torch.Tensor
    constant: torch.Tensor

    def __init__(self, device: str = "meta") -> None:
        super().__init__(device)
        self.register_buffer("offset", torch.zeros(16, dtype=torch.bfloat16))
        self.register_buffer("constant", torch.full((16,), 0.015625, dtype=torch.bfloat16))

    def synced_buffers(self):
        return {"offset": replicated()}

    def forward(self, input_ids, seq, *, factor=1.0):
        x = self.lexicon(input_ids) + self.offset + self.constant
        for unit in self.units:
            x = unit(x, seq)
        return self.readout(self.finish(x + self.offset) * factor, replicated_tokens=False)


def _fixture(tmp_path: Path, spans=((0, 1), (1, 2)), mixer: nn.Module | None = None):
    model = BufferedModel()
    if mixer is not None:
        first = model.units[0]
        assert isinstance(first, Block)
        first.mix = mixer
    captured = capture(model, example_inputs())
    metadata = prepare_metadata(model, captured)
    preparation = ModelPreparation(metadata, tensor_plan_facts(model, metadata.inventory),
                                   CheckpointMapping((), metadata.inventory))
    generator = torch.Generator().manual_seed(27)
    tensors = {name: (torch.randn(spec.shape, generator=generator) * 0.04).bfloat16()
               for name, spec in {**metadata.inventory.tensors, **metadata.inventory.buffers}.items()}
    checkpoint = tmp_path / "model.safetensors"
    save_file(tensors, str(checkpoint))
    stages = partition(captured, spans)
    return model, preparation, stages, checkpoint, tensors


def _materialize(stages: tuple[StageModule, ...], preparation: ModelPreparation, checkpoint: Path):
    return tuple(materialize_stage(stage, preparation,
                                  replace(trivial_placement(), pp=Axis(len(stages), index)),
                                  device="cpu", checkpoint=checkpoint, op_table=OpTable(mode="reference"))
                 for index, stage in enumerate(stages))


def _run(stages: tuple[PreparedStage, ...]) -> torch.Tensor:
    ids, seq = example_inputs()
    values: dict[str, Any] = {"input_ids": ids, "seq": seq, "factor": 1.0}
    result: Any = None
    for index, stage in enumerate(stages):
        plan = stage.module.plan
        result = stage.module(*(values[value.name] for value in plan.inputs))
        if index < len(stages) - 1:
            values.update((value.name, tensor) for value, tensor in zip(plan.outputs, result, strict=True))
    assert isinstance(result, torch.Tensor)
    return result


def test_pp2_materialization_preserves_global_source_outputs_and_gradients(tmp_path: Path):
    source, preparation, stages, checkpoint, tensors = _fixture(tmp_path)
    prepared = _materialize(stages, preparation, checkpoint)
    assert all(parameter.is_meta for parameter in source.parameters())
    assert all(not component.placed for component in source.modules() if isinstance(component, inn.Component))
    first, last = (stage.module for stage in prepared)
    assert first.get_parameter("lexicon.weight") is not last.get_parameter("readout.weight")
    assert torch.equal(first.get_parameter("lexicon.weight"), last.get_parameter("readout.weight"))
    assert torch.equal(first.get_buffer("constant"), source.constant)
    assert first.get_buffer("constant") is not source.constant
    for stage in prepared:
        assert stage.receipt is not None and stage.bound_ops and not stage.missing_ops
        assert set(dict(stage.module.named_parameters())) == {binding.local_name for binding in stage.bindings
                                                            if binding.kind == "parameter"}
        for binding in stage.bindings:
            if binding.synced:
                assert torch.equal(stage.module.get_buffer(binding.local_name), tensors[binding.canonical_name])

    reference = BufferedModel("cpu")
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            parameter.copy_(tensors[name])
        reference.offset.copy_(tensors["offset"])
    inn.place(reference, trivial_placement(), op_table=OpTable(mode="reference"))
    expected, actual = reference(*example_inputs()), _run(prepared)
    assert torch.equal(expected, actual)
    expected.square().mean().backward()
    actual.square().mean().backward()
    gradients: dict[str, torch.Tensor] = {}
    for stage in prepared:
        for binding in stage.bindings:
            if binding.kind != "parameter":
                continue
            gradient = stage.module.get_parameter(binding.local_name).grad
            assert gradient is not None and torch.isfinite(gradient).all()
            name = binding.canonical_name
            gradients[name] = gradient.clone() if name not in gradients else gradients[name] + gradient
    for name, parameter in reference.named_parameters():
        assert parameter.grad is not None and torch.equal(gradients[name], parameter.grad), name


def test_reload_rebinds_current_storage_and_blocks_partial_failure(tmp_path: Path):
    source, preparation, stages, checkpoint, tensors = _fixture(tmp_path, ((0, 2),))
    (prepared,) = _materialize(stages, preparation, checkpoint)
    model = prepared.module
    old = model.get_parameter("lexicon.weight")
    assert old is model.get_parameter("readout.weight")
    assert model.head_program.get_parameter("readout.weight") is old
    before = _run((prepared,)).detach()
    initial_storage = prepared.storage_snapshot()
    replacement = nn.Parameter(torch.zeros_like(old))
    model.get_submodule("lexicon").weight = replacement
    model.get_submodule("readout").weight = replacement
    with pytest.raises(ShardError, match="tensor storage or OP bindings changed"):
        prepared.require_storage_snapshot(initial_storage)
    tensors["lexicon.weight"] = tensors["lexicon.weight"] + 0.125
    updated = tmp_path / "updated.safetensors"
    save_file(tensors, str(updated))
    prepared.load(updated)
    with pytest.raises(ShardError, match="incomplete or changed"):
        prepared.require_storage_snapshot(initial_storage)
    current_storage = prepared.storage_snapshot()
    prepared.require_storage_snapshot(current_storage)
    assert model.head_program.get_parameter("readout.weight") is replacement
    assert torch.equal(replacement, tensors["lexicon.weight"])
    assert not torch.equal(old, replacement)
    after = _run((prepared,))
    assert not torch.equal(before, after)
    assert torch.equal(model.compute_logits(*model.forward_body(*example_inputs(), 1.0)), after)
    broken = tmp_path / "broken.safetensors"
    # Direct shape errors are now rejected from headers before any copy. Use a
    # later converter failure to exercise a genuinely partial load and its guard.
    prepared.preparation = replace(preparation, weights=CheckpointMapping(
        (WeightConverter("^offset$", "offset", [AddScalar(0)]),), preparation.metadata.inventory))
    save_file({**tensors, "lexicon.weight": tensors["lexicon.weight"] + 0.125,
               "offset": torch.zeros(15, dtype=torch.bfloat16)}, str(broken))
    with pytest.raises(ValueError, match="full logical shape"):
        prepared.load(broken)
    assert not torch.equal(replacement, tensors["lexicon.weight"])
    assert prepared.receipt is None
    with pytest.raises(ShardError, match="not ready"):
        prepared.storage_snapshot()
    with pytest.raises(ShardError, match="incomplete or changed"):
        prepared.require_storage_snapshot(current_storage)
    for call in (model, model.forward_body, model.compute_logits):
        with pytest.raises(ShardError, match="not executable"):
            call(*example_inputs())
    prepared.load(updated)
    assert prepared.storage_snapshot().generation > current_storage.generation
    assert torch.equal(_run((prepared,)), after)
    assert source.lexicon.weight.is_meta and not source.lexicon.placed


def test_tp2_sp_storage_is_local_but_execution_waits_for_native_adapter(tmp_path: Path):
    source, preparation, stages, checkpoint, tensors = _fixture(tmp_path, ((0, 2),))
    tp = Axis(2, 1, object())
    placement = replace(trivial_placement(), tp=tp, etp=tp, sp=True)
    prepared = materialize_stage(stages[0], preparation, placement, device="cpu", checkpoint=checkpoint,
                                 op_table=AbstractOpTable())
    model = prepared.module
    assert model.get_parameter("lexicon.weight").shape == (16, 16)
    assert model.get_parameter("units.0.ffn.gate").shape == (16, 16)
    assert model.get_parameter("units.0.ffn.down").shape == (16, 16)
    assert torch.equal(model.get_parameter("lexicon.weight"), tensors["lexicon.weight"][16:])
    assert model.get_parameter("readout.weight") is model.get_parameter("lexicon.weight")
    entered: list[nn.Module] = []
    handles = [component.register_forward_pre_hook(lambda component, _args: entered.append(component))
               for component in model.modules() if isinstance(component, inn.Component)]
    try:
        for call in (model, model.forward_body, model.compute_logits, model.body_program, model.head_program):
            with pytest.raises(ShardError, match="native adapter"):
                call(*example_inputs())
    finally:
        for handle in handles:
            handle.remove()
    assert not entered and all(parameter.is_meta for parameter in source.parameters())
