"""Official dense geometry and local weight/dataflow checks, without native GPU claims."""

from copy import deepcopy
from dataclasses import replace
import json
import inspect
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from isoexec.model.v2.capture import capture
from isoexec.model.v2.partition import partition
from isoexec.model.v2.prepare import materialize_stage, prepare_model
from isoexec.model.v2.source import ModelSource
from isoexec.model.v2.text import text_inputs
from isoexec.model.v2.weight_recipes import WeightRecipe, materialize_recipe
from isoexec.model.v2.weights import WeightRef
from isoexec.models.v2.qwen3_5_0_8b import config as small_config, model as small_model, weight as small_weight
from isoexec.models.v2.qwen3_5_9b.config import build_config
from isoexec.models.v2.qwen3_5_9b.model import Model
from isoexec.models.v2.qwen3_5_9b.weight import weight_map
from isoexec.nn import Attention, GDN, inventory
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import Axis
from isoexec.storage import CheckpointStore


def _released() -> dict[str, Any]:
    # Qwen/Qwen3.5-9B, c202236235762e1c871ad0ccb60c8ee5ba337b9a.
    return json.loads((Path(__file__).parent / "fixtures/config.json").read_text())


def test_official_9b_geometry_captures_all_decoder_layers_and_untied_pp2_weights():
    raw = _released()
    original = deepcopy(raw)
    source = ModelSource("isoexec.models.v2.qwen3_5_9b")
    model = source.build_meta(raw)
    assert isinstance(model, Model)
    assert tuple(inspect.signature(model.forward).parameters) == ("input_ids",)
    assert all(tuple(inspect.signature(layer.forward).parameters) == ("hidden",) for layer in model.layers)
    assert small_model.Model is not Model
    assert Model.__module__ == "isoexec.models.v2.qwen3_5_9b.model"
    assert small_model.Model.__module__ == "isoexec.models.v2.qwen3_5_0_8b.model"
    assert small_config.build_config is build_config
    assert small_weight.weight_map is weight_map  # Checkpoint mapping is independent of authored class identity.
    config = model.config
    assert raw == original and raw["text_config"]["mtp_num_hidden_layers"] == 1
    assert (config.hidden, config.intermediate, config.vocab, config.num_layers) == (4096, 12288, 248320, 32)
    assert (config.heads, config.kv_heads, config.head_dim) == (16, 4, 256)
    assert (config.key_heads, config.value_heads, config.key_head_dim, config.value_head_dim) == (16, 32, 128, 128)
    assert not config.tied_head and config.mtp_depth == 0
    assert model.head.weight is not model.embed.weight and not inventory(model).ties
    assert all(parameter.is_meta for parameter in model.parameters())
    assert sum(isinstance(block.mixer, GDN) for block in model.layers) == 24
    assert sum(isinstance(block.mixer, Attention) for block in model.layers) == 8
    assert not hasattr(model, "mtp") and not hasattr(model, "visual")
    assert isinstance(model.layers[0].mixer, GDN)
    assert [spec.shape for spec in model.layers[0].mixer.state_specs()] == [
        (16, 128, 4), (16, 128, 4), (32, 128, 4), (32, 128, 128)]
    mapping = weight_map(model)
    assert set(mapping.tensors) == set(inventory(model))
    assert mapping.tensors["head.weight"] == WeightRef("lm_head.weight")
    examples = text_inputs(model, device="cpu", max_tokens=16)
    captured = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes,
                       root_layouts=examples.root_layouts, seq=examples.seq)
    assert [layer.path for layer in captured.layers] == [f"layers.{index}" for index in range(32)]
    preparation = prepare_model(source, model, captured, raw_config=raw)
    stages = partition(captured, ((0, 16), (16, 32)))
    emission = stages[0].plan.emission_plans
    assert next(record for record in emission if record.canonical_name == "embed.weight").consumer_stages == (0,)
    assert next(record for record in emission if record.canonical_name == "head.weight").consumer_stages == (1,)
    state_stages = {decl.state_id: stage.plan.index for stage in stages for decl in stage.plan.contract.state_decls}
    assert len(state_stages) == 32
    assert preparation.identity is not None
    for rank in (0, 1):
        specs = preparation.sharding.plan(replace(trivial_placement(), tp=Axis(2, rank), etp=Axis(2, rank)))
        assert specs["embed.weight"].local_shape == specs["head.weight"].local_shape == (124160, 4096)
        assert specs["layers.0.mixer.q"].local_shape == (1024, 4096)
        assert specs["layers.0.mixer.v"].local_shape == (2048, 4096)
        assert specs["layers.0.mixer.conv_w"].local_shape == (4096, 1, 4)


def test_untied_hf_weights_and_asymmetric_gdn_packing_load_into_real_pp2_stages(tmp_path: Path):
    raw = _released()
    raw["text_config"].update(hidden_size=16, vocab_size=128, num_hidden_layers=4,
                              layer_types=raw["text_config"]["layer_types"][:4],
                              intermediate_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                              linear_num_key_heads=4, linear_num_value_heads=8,
                              linear_key_head_dim=4, linear_value_head_dim=4,
                              rope_parameters={"rope_type": "default", "rope_theta": 10000000,
                                               "partial_rotary_factor": 0.25,
                                               "mrope_section": [1, 0, 0], "mrope_interleaved": True})
    source = ModelSource("isoexec.models.v2.qwen3_5_9b")
    model = source.build_meta(raw)
    assert isinstance(model, Model)
    mapping = weight_map(model)
    tensors: dict[str, torch.Tensor] = {}
    generator = torch.Generator().manual_seed(91)
    for name, ref in mapping.tensors.items():
        if isinstance(ref, WeightRef):
            shape = inventory(model)[name].shape
            tensors[ref.key] = (torch.full(shape, 1.25, dtype=torch.float32) if ref.transform is not None
                                else (torch.randn(shape, generator=generator) * 0.04).bfloat16())
    oracles: dict[str, torch.Tensor] = {}
    for index, block in enumerate(model.layers):
        mixer = block.mixer
        prefix = f"model.language_model.layers.{index}."
        if isinstance(mixer, GDN):
            packed = torch.arange((2 * mixer.key_dim + mixer.value_dim) * 16, dtype=torch.float32).reshape(-1, 16) / 4096
            tensors[prefix + "linear_attn.in_proj_qkv.weight"] = packed.bfloat16()
            tensors[prefix + "linear_attn.conv1d.weight"] = torch.arange(
                (2 * mixer.key_dim + mixer.value_dim) * 4, dtype=torch.float32).reshape(-1, 1, 4).div(1024).bfloat16()
            start = 0
            for role, size in (("q", mixer.key_dim), ("k", mixer.key_dim), ("v", mixer.value_dim)):
                oracles[f"layers.{index}.mixer.{role}"] = tensors[prefix + "linear_attn.in_proj_qkv.weight"][start:start + size]
                start += size
        else:
            assert isinstance(mixer, Attention)
            packed = torch.arange(2 * mixer.heads * mixer.head_dim * 16, dtype=torch.float32).reshape(-1, 16) / 4096
            tensors[prefix + "self_attn.q_proj.weight"] = packed.bfloat16()
            for role, part in (("q", 0), ("gate", 1)):
                oracles[f"layers.{index}.mixer.{role}"] = torch.cat([
                    tensors[prefix + "self_attn.q_proj.weight"][head * 16 + part * 8:head * 16 + part * 8 + 8]
                    for head in range(mixer.heads)])
    tensors["model.language_model.embed_tokens.weight"].fill_(0.125)
    tensors["lm_head.weight"].fill_(-0.375)
    examples = text_inputs(model, device="cpu", max_tokens=16)
    captured = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes,
                       root_layouts=examples.root_layouts, seq=examples.seq)
    preparation = prepare_model(source, model, captured, raw_config=raw)
    for rank in (0, 1):
        specs = preparation.sharding.plan(replace(trivial_placement(), tp=Axis(2, rank), etp=Axis(2, rank)))
        for name, full in oracles.items():
            recipe = mapping.tensors[name]
            assert isinstance(recipe, WeightRecipe)
            assert torch.equal(materialize_recipe(recipe, CheckpointStore(tensors), specs[name]).bfloat16(), specs[name].slice(full))
        for index, block in enumerate(model.layers):
            mixer = block.mixer
            if isinstance(mixer, GDN):
                full = tensors[f"model.language_model.layers.{index}.linear_attn.conv1d.weight"]
                expected = torch.cat([full[start + rank * (size // 2):start + (rank + 1) * (size // 2)]
                                      for start, size in ((0, mixer.key_dim), (mixer.key_dim, mixer.key_dim),
                                                          (2 * mixer.key_dim, mixer.value_dim))])
                assert torch.equal(specs[f"layers.{index}.mixer.conv_w"].slice(full), expected)
    checkpoint = tmp_path / "model.safetensors"
    save_file(tensors, str(checkpoint))
    stages = partition(captured, ((0, 2), (2, 4)))
    prepared = tuple(materialize_stage(stage, preparation, replace(trivial_placement(), pp=Axis(2, index)),
                                      device="cpu", checkpoint=checkpoint, op_table=OpTable(mode="reference"))
                     for index, stage in enumerate(stages))
    embed = prepared[0].module.get_parameter("embed.weight")
    head = prepared[1].module.get_parameter("head.weight")
    assert torch.equal(embed, tensors["model.language_model.embed_tokens.weight"])
    assert torch.equal(head, tensors["lm_head.weight"]) and not torch.equal(embed, head)
    for owner in prepared:
        for name, full in oracles.items():
            if name in dict(owner.module.named_parameters()):
                assert torch.equal(owner.module.get_parameter(name), full)
    values = {"input_ids": examples.args[0], "seq": examples.seq}
    result = None
    for index, owner in enumerate(prepared):
        result = owner.module(*(values[item.name] for item in owner.module.plan.inputs))
        if index == 0:
            values.update((item.name, tensor) for item, tensor in zip(owner.module.plan.outputs, result, strict=True))
    assert isinstance(result, torch.Tensor) and result.shape == (4, 128) and torch.isfinite(result).all()
    result.square().mean().backward()
    assert head.grad is not None and embed.grad is not None and head.grad is not embed.grad
