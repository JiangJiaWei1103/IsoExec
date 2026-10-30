"""Meta construction and HF packing checks; no native kernels or GPU proof."""

from copy import deepcopy
from dataclasses import replace
import inspect

import torch

from isoexec.model.v2.capture import capture
from isoexec.model.v2.partition import partition
from isoexec.model.v2.prepare import prepare_model
from isoexec.model.v2.source import ModelSource
from isoexec.model.v2.text import text_inputs
from isoexec.model.v2.weights import WeightRef
from isoexec.model.v2.weight_recipes import WeightRecipe, materialize_recipe
from isoexec.runtimes.parallel import LocalSpec, trivial_placement
from isoexec.schema import Axis, col
from isoexec.storage import CheckpointStore
from isoexec.models.common import qwen3_5_config
from isoexec.models.qwen3_5_35b_a3b import component_config as legacy_config
from transformers import Qwen3_5Config
from isoexec.models.v2.qwen3_5.model import Qwen3_5ForConditionalGeneration as Model
from isoexec.models.v2.qwen3_5.weight import weight_map
from isoexec.nn import Attention, GDN, inventory


def released_config():
    # Architecture fields from Qwen/Qwen3.5-0.8B/config.json. MTP and vision
    # checkpoint namespaces are explicitly excluded by this author profile.
    raw = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "tie_word_embeddings": True,
           "text_config": {"model_type": "qwen3_5_text", "hidden_size": 1024,
                           "vocab_size": 248320, "num_hidden_layers": 24,
                           "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 256,
                           "intermediate_size": 3584, "rms_norm_eps": 1e-6,
                           "full_attention_interval": 4, "mtp_num_hidden_layers": 1,
                           "linear_num_key_heads": 16, "linear_num_value_heads": 16,
                           "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                           "linear_conv_kernel_dim": 4, "rope_parameters": {
                               "rope_type": "default", "rope_theta": 10000000,
                               "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10],
                               "mrope_interleaved": True}}}
    return raw


def test_released_text_geometry_and_packed_checkpoint_mapping():
    assert legacy_config.__all__ == qwen3_5_config.__all__
    assert all(getattr(legacy_config, name) is getattr(qwen3_5_config, name)
               for name in qwen3_5_config.__all__)
    raw = released_config()
    config = Qwen3_5Config.from_dict(raw)
    released = Model(config)
    assert Model.__module__ == "isoexec.models.v2.qwen3_5.model"
    assert tuple(inspect.signature(released.forward).parameters) == ("input_ids",)
    assert all(tuple(inspect.signature(layer.forward).parameters) == ("hidden",) for layer in released.layers)
    source = ModelSource("isoexec.models.v2.qwen3_5")
    assert isinstance(source.build_meta(raw), Model)
    assert raw["text_config"]["mtp_num_hidden_layers"] == 1
    assert config.tie_word_embeddings
    assert len(released.layers) == 24 and sum(isinstance(layer.mixer, GDN) for layer in released.layers) == 18
    assert not hasattr(released, "pipeline_layers")
    assert all(parameter.is_meta for parameter in released.parameters())
    assert released.head.weight is released.embed.weight
    assert not hasattr(released, "mtp") and not hasattr(released, "visual")
    mapping = weight_map(released)
    assert set(mapping.tensors) == set(inventory(released))
    assert mapping.ignores("model.visual.patch_embed.proj.weight") and mapping.ignores("mtp.fc.weight")

    # Full released geometry must retain singleton decode in both mode graphs;
    # tiny MLP-only fixtures cannot expose packed GDN view specializations.
    full_inputs = text_inputs(released, device="cpu", max_tokens=512, profile="engine")
    for training in (True, False):
        released.train(training)
        full_graph = capture(released, full_inputs.args, full_inputs.kwargs,
                             dynamic_shapes=full_inputs.dynamic_shapes,
                             root_layouts=full_inputs.root_layouts, seq=full_inputs.seq)
        assert len(full_graph.layers) == 24
        for pp in (1, 2):
            full_stages = partition(full_graph, tuple((rank * 24 // pp, (rank + 1) * 24 // pp)
                                                     for rank in range(pp)))
            assert len(full_stages) == pp

    tiny_raw = deepcopy(raw)
    tiny_raw["text_config"].update(hidden_size=16, vocab_size=128, num_hidden_layers=4,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                   linear_num_key_heads=4, linear_num_value_heads=4,
                                   linear_key_head_dim=4, linear_value_head_dim=4, intermediate_size=32,
                                   rope_parameters={"rope_type": "default", "rope_theta": 10000000,
                                                    "partial_rotary_factor": 0.25,
                                                    "mrope_section": [1, 0, 0], "mrope_interleaved": True})
    tiny = source.build_meta(tiny_raw)
    assert isinstance(tiny, Model)
    refs = weight_map(tiny).tensors
    packed = torch.arange(64 * 16, dtype=torch.float32).reshape(64, 16)
    oracles = {}
    source_values = {}
    for name, part in (("q", 0), ("gate", 1)):
        ref = refs[f"layers.3.mixer.{name}"]
        assert isinstance(ref, WeightRecipe)
        expected = torch.cat([packed[head * 16 + part * 8:head * 16 + part * 8 + 8] for head in range(4)])
        spec = LocalSpec(name, (32, 16), col(), 0, ((0, 32),), "bf16", 1)
        actual = materialize_recipe(ref, CheckpointStore({ref.sources[0]: packed}), spec)
        assert torch.equal(actual, expected)
        oracles[f"layers.3.mixer.{name}"] = expected
        source_values[ref.sources[0]] = packed
    projection = torch.arange(48 * 16, dtype=torch.float32).reshape(48, 16)
    for role, start in (("q", 0), ("k", 16), ("v", 32)):
        ref = refs[f"layers.0.mixer.{role}"]
        assert isinstance(ref, WeightRecipe)
        spec = LocalSpec(role, (16, 16), col(), 0, ((0, 16),), "bf16", 1)
        actual = materialize_recipe(ref, CheckpointStore({ref.sources[0]: projection}), spec)
        assert torch.equal(actual, projection[start:start + 16])
        oracles[f"layers.0.mixer.{role}"] = projection[start:start + 16]
        source_values[ref.sources[0]] = projection
    gamma = refs["layers.0.mixer.out_norm"]
    assert isinstance(gamma, WeightRef) and gamma.transform is not None
    assert torch.equal(gamma.transform(torch.ones(4)), torch.zeros(4))
    assert isinstance(tiny.layers[3].mixer, Attention)
    examples = text_inputs(tiny, device="cpu")
    captured = capture(tiny, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes,
                       root_layouts=examples.root_layouts, seq=examples.seq)
    assert len(captured.layers) == 4 and captured.layer_source == "inferred"
    preparation = prepare_model(source, tiny, captured, raw_config=tiny_raw)
    assert preparation.identity is not None  # Existing GDN OP facts must be portable identity data.
    # Exercise the real package mappings against independently selected full
    # values under native tensor metadata, without executing native collectives.
    for tp in (1, 2, 4):
        for rank in range(tp):
            placement = replace(trivial_placement(), tp=Axis(tp, rank), etp=Axis(tp, rank))
            specs = preparation.sharding.plan(placement)
            for name, full in oracles.items():
                recipe = refs[name]
                assert isinstance(recipe, WeightRecipe)
                actual = materialize_recipe(recipe, CheckpointStore(source_values), specs[name]).bfloat16()
                expected = specs[name].slice(full).bfloat16()
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    for assignments in (((0, 2), (2, 4)), ((0, 1), (1, 2), (2, 3), (3, 4))):
        stages = partition(captured, assignments)
        emission = stages[0].plan.emission_plans
        embed = next(record for record in emission if record.canonical_name == "embed.weight")
        assert embed.consumer_stages == (0, len(assignments) - 1)
        state_stages = {decl.state_id: stage.plan.index for stage in stages for decl in stage.plan.contract.state_decls}
        assert len(state_stages) == 4
