"""Real Qwen1.5 authored dataflow, checkpoint mapping, runtime and auxiliary gradients."""

import inspect
import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen2MoeConfig
from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeForCausalLM as HFModel

from isoexec.model.v2.capture import capture
from isoexec.model.v2.partition import partition
from isoexec.model.v2.prepare import materialize_stage, prepare_model
from isoexec.model.v2.runtime import RuntimeStage
from isoexec.model.v2.source import ModelSource
from isoexec.model.v2.text import text_inputs, text_roots
from isoexec.model.v2.weights import _plan_conversions, resolve_checkpoint_conversion_mapping
from isoexec.models.v2.qwen2_moe.model import (
    Qwen2MoeDecoderLayer as Block,
)
from isoexec.models.v2.qwen2_moe.model import (
    Qwen2MoeForCausalLM as Model,
)
from isoexec.nn.inspect import inventory
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import Axis, make_sequence_context

SOURCE = ModelSource("isoexec.models.v2.qwen2_moe")


def configuration(*, tiny=True):
    raw = json.loads((Path(__file__).parent / "fixtures/qwen1_5_moe_a2_7b.json").read_text())
    if tiny:
        raw.update(hidden_size=16, vocab_size=32, num_hidden_layers=2, num_attention_heads=2,
                   num_key_value_heads=1, moe_intermediate_size=8, shared_expert_intermediate_size=16,
                   num_experts=4, num_experts_per_tok=2)
    return raw


def checkpoint_state(raw):
    """Restore released per-expert keys from Transformers' fused model storage."""
    with torch.device("meta"):
        reference = HFModel(Qwen2MoeConfig.from_dict(raw))
    state = {}
    for name, tensor in reference.state_dict().items():
        if name.endswith(".experts.gate_up_proj"):
            prefix = name.removesuffix("gate_up_proj")
            gate, up = tensor.chunk(2, dim=1)
            for index in range(tensor.shape[0]):
                state[f"{prefix}{index}.gate_proj.weight"] = gate[index]
                state[f"{prefix}{index}.up_proj.weight"] = up[index]
        elif name.endswith(".experts.down_proj"):
            prefix = name.removesuffix("down_proj")
            for index in range(tensor.shape[0]):
                state[f"{prefix}{index}.down_proj.weight"] = tensor[index]
        else:
            state[name] = tensor
    return state


def checkpoint_fixture(tmp_path):
    raw = configuration()
    model = SOURCE.build_meta(raw)
    assert isinstance(model, Model)
    examples = text_inputs(model, device="cpu", max_tokens=16)
    captured = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes,
                       root_layouts=examples.root_layouts, seq=examples.seq)
    preparation = prepare_model(SOURCE, model, captured, raw_config=raw)
    generator = torch.Generator().manual_seed(71)
    weights = {name: (torch.randn(parameter.shape, generator=generator) * 0.1).bfloat16()
               for name, parameter in checkpoint_state(raw).items()}
    for name, tensor in weights.items():
        if "norm.weight" in name:
            tensor.fill_(1)
    checkpoint = tmp_path / "model.safetensors"
    save_file(weights, str(checkpoint))
    return captured, preparation, checkpoint


def test_released_model_and_checkpoint_names():
    model = SOURCE.build_meta(configuration(tiny=False))
    assert isinstance(model, Model)
    assert tuple(inspect.signature(model.forward).parameters) == ("input_ids",)
    assert all(tuple(inspect.signature(layer.forward).parameters) == ("hidden",) for layer in model.layers)
    block = model.layers[0]
    assert isinstance(block, Block)
    assert len(model.layers) == 24
    assert len(block.mlp.experts) == 60
    assert block.mlp.weight_after_fc2
    assert block.mlp.routing == "softmax"
    assert block.attn.qkv_bias and block.attn.qk_norm is None
    assert block.attn.out_gate is None
    names = inventory(model)
    mapping = resolve_checkpoint_conversion_mapping(SOURCE, SOURCE.build_config(configuration(tiny=False)), model, names)
    _plan_conversions(mapping, tuple(checkpoint_state(configuration(tiny=False))))
    assert names["layers.0.mlp.experts.59.down"].shape == (2048, 1408)
    assert all(parameter.is_meta for parameter in model.parameters())


@pytest.mark.parametrize("key,value", [("norm_topk_prob", True), ("use_sliding_window", True)])
def test_incompatible_config_is_not_silently_changed(key, value):
    raw = configuration()
    raw[key] = value
    with pytest.raises(ValueError, match=key):
        SOURCE.build_meta(raw)


def test_native_preinstance_queries_capture_the_implicit_sequence_input():
    from isoexec.runtimes.vllm.preinstance import preinstance_facts

    facts = preinstance_facts(SOURCE, configuration(), max_tokens=16)
    assert facts.layer_count == 2
    assert facts.capture_profile.input_profile == "engine"
    assert len(facts.contract.state_refs) == 2


def test_public_eager_checks_and_independent_engine_forward(tmp_path):
    from isoexec import api
    from isoexec.model.v2.build import EagerV2Model
    from isoexec.models.v2.qwen2_moe.tests.test_qwen1_5_moe_two_steps_gpu import inference_model

    _, _, checkpoint = checkpoint_fixture(tmp_path)
    raw = configuration()
    trainer = api.build(SOURCE, host="eager", raw_config=raw, checkpoint=str(checkpoint),
                        placement=trivial_placement(), device="cpu", op_table=OpTable(mode="reference"))
    assert isinstance(trainer, EagerV2Model)
    assert api.handshake(trainer)["coverage"]["complete"] is True
    engine = inference_model(trainer, raw, OpTable(mode="reference"))
    inputs = text_inputs(SOURCE.build_meta(raw), device="cpu")
    ids, seq = inputs.args[0], inputs.seq
    assert seq is not None
    with torch.no_grad():
        expected = trainer(ids, seq)
        actual, aux = engine(ids, replace(seq, rope_freqs=None, rope_cos_sin=None))
    assert torch.equal(actual, expected)
    assert all(torch.equal(value, trainer.last_aux[name]) for name, value in aux.items())
    for name, parameter in engine.named_parameters():
        assert parameter.data_ptr() != trainer.runtime.module.get_parameter(name).data_ptr()



@pytest.mark.parametrize("tokens", [1, 4])
def test_loaded_runtime_pp_aux_and_two_updates(tmp_path, tokens):
    captured, preparation, checkpoint = checkpoint_fixture(tmp_path)

    def build(spans):
        return tuple(RuntimeStage(materialize_stage(stage, preparation,
            replace(trivial_placement(side="trainer"), pp=Axis(len(spans), index)),
            device="cpu", checkpoint=checkpoint, op_table=OpTable(mode="reference"))).admit()
            for index, stage in enumerate(partition(captured, spans)))

    whole = build(((0, 2),))
    split = build(((0, 1), (1, 2)))
    ids = torch.arange(tokens)
    cu = torch.tensor([0, tokens], dtype=torch.int32)
    seq = make_sequence_context(torch.arange(tokens), cu, max_q=tokens, max_kv=tokens,
                                input_ids=ids, cu_seqlens_cpu=cu.clone())

    def run(stages):
        activations, aux = {}, {}
        result = None
        for stage in stages:
            result, local_aux = stage.run(text_roots(ids, seq), activations, return_aux=True)
            aux.update(local_aux)
            if not stage.module.has_head_programs:
                activations = {spec.name: value for spec, value in zip(stage.activation_outputs, result, strict=True)}
        assert isinstance(result, torch.Tensor)
        assert list(aux) == ["layers.0.mlp.router.scores_full", "layers.1.mlp.router.scores_full"]
        return result, aux

    optimizers = [torch.optim.SGD([p for stage in stages for p in stage.module.parameters()], lr=0.1, foreach=False)
                  for stages in (whole, split)]
    for step in range(3):
        observed = []
        for stages, optimizer in zip((whole, split), optimizers, strict=True):
            optimizer.zero_grad(set_to_none=True)
            logits, aux = run(stages)
            # A simple aux objective isolates transport from Megatron's loss SDK.
            auxiliary = torch.stack([scores[:, 0].mean() for scores in aux.values()]).sum()
            task = torch.nn.functional.cross_entropy(logits, (ids + 1) % 32)
            loss = task + 0.01 * auxiliary
            loss.backward()
            gradients = {binding.canonical_name: cast(torch.Tensor, stage.module.get_parameter(binding.local_name).grad).clone()
                         for stage in stages for binding in stage.prepared.bindings if binding.kind == "parameter"}
            assert all(torch.isfinite(value).all() for value in gradients.values())
            assert gradients["layers.0.mlp.router.weight"].abs().sum() > 0
            observed.append((logits.detach(), {name: value.detach() for name, value in aux.items()}, gradients))
            if step < 2:
                optimizer.step()
        assert torch.equal(observed[0][0], observed[1][0])
        for left, right in zip(observed[0][1:], observed[1][1:], strict=True):
            assert left.keys() == right.keys()
            for name in left:
                assert torch.equal(left[name], right[name]), name
    direct = whole[0].run(text_roots(ids, seq))
    assert len(whole[0].last_aux) == 2
    hidden = whole[0].forward_body(text_roots(ids, seq))
    assert len(hidden) == 1 and len(whole[0].last_aux) == 2
    assert torch.equal(whole[0].compute_logits(*hidden), direct)
