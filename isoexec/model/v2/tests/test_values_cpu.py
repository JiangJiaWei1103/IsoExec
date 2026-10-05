"""Dynamic pipeline scalar cuts use root metadata without reading tensor data."""

import operator

import pytest
import torch
from torch import fx, nn
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from isoexec.model.v2._clone import clone_stage
from isoexec.model.v2.capture import capture
from isoexec.model.v2.partition import partition
from isoexec.model.v2.tests.test_capture_cpu import Block, Model, example_inputs
from isoexec.model.v2.text import text_inputs, text_roots
from isoexec.model.v2.values import resolve_metadata, scalar_recipe


class ShapeModel(Model):
    def __init__(self):
        super().__init__()
        self.units.extend([Block(), Block()])

    def forward(self, input_ids, seq, *, factor=1.0):
        hidden = self.lexicon(input_ids)
        count = hidden.shape[0] // 2 + 1
        for block in self.units:
            hidden = block(hidden, seq) + count
        return self.readout(self.finish(hidden) * factor)


def test_dynamic_pp_metadata_recipes_recompute_from_roots_and_survive_cloning(monkeypatch):
    model = ShapeModel()
    examples = text_inputs(model, device="cpu")
    captured = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes)

    def forbid_item(_tensor, *args, **kwargs):
        raise AssertionError("Metadata resolution must not read tensor data")

    monkeypatch.setattr(torch.Tensor, "item", forbid_item)
    for assignments in (((0, 2), (2, 4)), ((0, 1), (1, 2), (2, 3), (3, 4))):
        pipeline = partition(captured, assignments)
        for stage in pipeline.stages:
            assert stage.meta["isoexec_root_defaults"] == {"factor": 1.0}
            assert clone_stage(stage).meta["isoexec_root_defaults"] == {"factor": 1.0}
            metadata = [value for value in stage.plan.outputs
                        if value.source == "activation" and value.kind == "scalar"]
            if stage.plan.index == len(assignments) - 1:
                assert not metadata
                continue
            assert metadata and all(value.recipe is not None for value in metadata)
            for tokens in (1, 8):
                ids, seq = example_inputs(tokens)
                seq.max_kv = seq.max_q
                roots = text_roots(ids.to(torch.int32), seq)
                actual = {resolve_metadata(value, roots, {}) for value in metadata}
                assert actual == {tokens, tokens // 2 + 1}


def test_unbacked_scalar_recipe_is_refused_without_root_metadata():
    graph = fx.Graph()
    value = graph.call_function(operator.add, (1, 2))
    value.meta["val"] = ShapeEnv().create_unbacked_symint()
    graph.output(value)
    with pytest.raises(ValueError, match="without root metadata bindings.*data-dependent"):
        scalar_recipe(value, {})
