"""Separate authored train/eval branches share one native storage owner."""

import importlib
from copy import copy
from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch
from torch import nn
from safetensors.torch import save_file

from isoexec import api
from isoexec.model.v2.source import ModelSource
from isoexec.model.v2.build import EagerV2Model
from isoexec.model.v2.profiles import capture_profiles
from isoexec.model.v2.capture import capture
from isoexec.model.v2.metadata import prepare_metadata
from isoexec.model.v2.partition import partition
from isoexec.model.v2.prepare import ModelPreparation, materialize_stage
from isoexec.model.v2.runtime import RuntimeStage
from isoexec.model.v2.sharding import tensor_plan_facts
from isoexec.model.v2.weights import WeightMap
from isoexec.model.v2.text import text_inputs
from isoexec.nn import Embedding, LMHead, RMSNorm
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import Axis, ShardError


class NormOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = Embedding(vocab=128, hidden=16)
        self.layers = nn.ModuleList([RMSNorm(hidden=16), RMSNorm(hidden=16)])
        self.head = LMHead(vocab=128, hidden=16, tied_to=self.embed.weight)

    def forward(self, input_ids, seq):
        hidden = self.embed(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return self.head(hidden)


def test_nonterminal_sp_profiles_keep_distinct_helpers_and_refuse_replaced_siblings(tmp_path: Path):
    """Guard/fingerprint evidence only: no TP/SP/PP collective is executed."""
    model = NormOnly()
    inputs = text_inputs(model, device="cpu", max_tokens=32)
    training = capture(model, inputs.args, inputs.kwargs, dynamic_shapes=inputs.dynamic_shapes)
    metadata = prepare_metadata(model, training)
    preparation = ModelPreparation(metadata, tensor_plan_facts(model, metadata.inventory),
                                   WeightMap({name: name for name in metadata.inventory}))
    model.eval()
    evaluation = capture(model, inputs.args, inputs.kwargs, dynamic_shapes=inputs.dynamic_shapes)
    model.train()
    checkpoint = tmp_path / "sp_profiles.safetensors"
    save_file({name: torch.zeros(spec.shape, dtype=torch.bfloat16)
               for name, spec in metadata.inventory.items()}, str(checkpoint))
    axis = Axis(2, 0, object())
    placement = replace(trivial_placement(), tp=axis, etp=axis, pp=Axis(2, 0), sp=True)
    spans = ((0, 1), (1, 2))
    prepared = materialize_stage(partition(training, spans).stages[0], preparation, placement,
                                 device="cpu", checkpoint=checkpoint, op_table=OpTable(mode="reference"))
    runtime = RuntimeStage(prepared)
    runtime.add_profile(partition(evaluation, spans).stages[0], training=False)
    runtime.admit()
    original = runtime.module
    parameters, generation = tuple(prepared.module.parameters()), prepared.generation
    sibling = runtime._profiles[False]["module"]
    from isoexec.model.v2.lowering import _Movement

    path, helper = next((path, module) for path, module in sibling.named_modules() if isinstance(module, _Movement))
    sibling.set_submodule(path, copy(helper))
    with pytest.raises(ShardError, match="captured profile"):
        runtime.prepare_mode(False)
    assert runtime.module is original and runtime.module.training
    sibling.set_submodule(path, helper)
    for mode in (False, True):
        runtime.prepare_mode(mode)
        runtime.activate_mode(mode)
        runtime.require_admission()
        assert prepared.generation == generation
        assert all(actual is expected for actual, expected in zip(prepared.module.parameters(), parameters, strict=True))


def test_mode_profiles_select_authored_semantics_and_revoke_stale_aliases(tmp_path: Path, monkeypatch):
    package = tmp_path / "mode_profile_model"
    package.mkdir()
    (package / "config.py").write_text("def build_config(raw): return raw\n")
    (package / "model.py").write_text(
        "from isoexec.model.v2.tests.test_capture_cpu import Model as Base\n"
        "class Model(Base):\n"
        "    def __init__(self, cfg): super().__init__()\n"
        "    def forward(self, input_ids, seq, *, factor=1.0):\n"
        "        hidden = self.lexicon(input_ids)\n"
        "        for unit in self.units: hidden = unit(hidden, seq)\n"
        "        scale = 0.5 if self.training else 1.0\n"
        "        return self.readout(self.finish(hidden) * factor * scale)\n"
    )
    (package / "weight.py").write_text(
        "from isoexec.model.v2.weights import WeightMap\n"
        "def weight_map(model): return WeightMap({name:name for name,_ in model.named_parameters()})\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    source = ModelSource(package.name)
    meta = source.build_meta({})
    generator = torch.Generator().manual_seed(182)
    checkpoint = tmp_path / "model.safetensors"
    save_file({name: torch.randn(parameter.shape, generator=generator).to(parameter.dtype) * 0.1
               for name, parameter in meta.named_parameters()}, str(checkpoint))
    try:
        built = api.build(source, host="eager", raw_config={}, checkpoint=str(checkpoint),
                          device="cpu", placement=trivial_placement(), op_table=OpTable(mode="reference"))
        assert isinstance(built, EagerV2Model)
        engine_model = source.build_meta({}).eval()
        engine_inputs = text_inputs(engine_model, device="cpu", max_tokens=48, profile="engine")
        engine_preparation, _ = capture_profiles(source, {}, engine_model, engine_inputs, training=False)
        assert engine_preparation.identity == built.runtime.prepared.preparation.identity
        inputs = text_inputs(meta, device="cpu", max_tokens=4096)
        parameters = tuple(built.parameters())
        generation = built.runtime.prepared.generation
        training = built(*inputs.args)
        built.eval()
        evaluation = built(*inputs.args)
        assert not torch.equal(training, evaluation)
        assert built.runtime.prepared.generation == generation
        assert all(actual is expected for actual, expected in zip(built.parameters(), parameters, strict=True))
        assert len(parameters) == len(tuple(meta.parameters()))
        built.train()
        torch.testing.assert_close(built(*inputs.args), training, rtol=0, atol=0)
        # A caller cannot switch modes to bless a replacement Parameter/image.
        parameter = parameters[0]
        parameter.data = parameter.data.clone()
        with pytest.raises(ShardError, match="stale"):
            built.eval()
        assert built.training and built.runtime.module.training
    finally:
        for name in tuple(sys.modules):
            if name == package.name or name.startswith(package.name + "."):
                sys.modules.pop(name)
