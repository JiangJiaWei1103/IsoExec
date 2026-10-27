"""Internal sequence inputs preserve component calls, guards and stage gradients."""

import gc
import importlib
import inspect
import weakref
from dataclasses import replace
from typing import Any, cast

import pytest
import torch
from torch import nn
from torch.utils import _pytree as pytree

import isoexec.nn as inn
from isoexec.model.v2.capture import capture
from isoexec.model.v2.component_capture import register_capture_component
from isoexec.model.v2.export_boundary import Argument, CaptureSession, ExportRoot
from isoexec.model.v2.graph import PipelineError
from isoexec.model.v2.partition import partition
from isoexec.model.v2.tests.partition_helpers import compose_stages
from isoexec.model.v2.tests.test_capture_cpu import Block, Model
from isoexec.model.v2.tests.test_moe_aux_cpu import Model as AuxModel
from isoexec.model.v2.tests.test_output_contract_cpu import _equal, _fill, _gradients
from isoexec.model.v2.text import text_inputs, text_roots
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import make_sequence_context


class ExplicitBlock(Block):
    def __init__(self, device="cpu"):
        super().__init__(device)
        self.mix = inn.Attention(hidden=16, heads=4, kv_heads=2, head_dim=4,
                                 rope_theta=10000, device=device)


class ImplicitBlock(ExplicitBlock):
    def forward(self, x):
        assert self.mix is not None
        x = x + self.mix(self.norm(x))
        return x + self.ffn(self.norm(x))


class ExplicitModel(Model):
    def __init__(self, device="cpu"):
        super().__init__(device)
        self.units = nn.ModuleList(ExplicitBlock(device) for _ in range(2))


class ImplicitModel(ExplicitModel):
    def __init__(self, device="cpu"):
        super().__init__(device)
        self.units = nn.ModuleList(ImplicitBlock(device) for _ in range(2))

    def forward(self, input_ids):
        x = self.lexicon(input_ids)
        for unit in self.units:
            x = unit(x)
        return self.readout(self.finish(x) * self.scale, replicated_tokens=False)


@pytest.mark.parametrize("profile", ["trainer", "engine"])
def test_internal_sequence_matches_explicit_attention_through_partition_and_new_batches(profile):
    model, reference = ImplicitModel(), ExplicitModel()
    _fill(model)
    reference.load_state_dict(model.state_dict())
    examples = text_inputs(model, device="cpu", max_tokens=16, profile=profile)
    assert examples.seq is not None and len(examples.args) == 1
    captured = capture(model, examples.args, examples.kwargs, seq=examples.seq,
                       dynamic_shapes=examples.dynamic_shapes, root_layouts=examples.root_layouts)
    signature = captured.program.meta["isoexec_input_signature"]
    assert str(signature) == "(input_ids, seq)"
    stages = partition(captured, ((0, 1), (1, 2)))
    assert all(any(value.name == "seq" and value.source == "root" for value in stage.plan.inputs)
               for stage in stages)
    composed = compose_stages(captured, stages)
    for target in (model, reference):
        inn.place(target, trivial_placement(), op_table=OpTable(mode="reference"))

    for lengths in ([2, 2], [1, 3], [1], [1, 2, 3]):
        tokens = sum(lengths)
        ids = torch.arange(tokens)
        cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
        seq = make_sequence_context(torch.cat([torch.arange(length) for length in lengths]), cu,
                                    max_q=max(lengths), max_kv=max(lengths), input_ids=ids,
                                    cu_seqlens_cpu=cu.clone() if profile == "trainer" else None)
        roots = text_roots(ids, seq)
        expected, expected_grads = _gradients(reference, lambda: reference(**text_roots(ids, seq)))
        for forward in (captured.program, composed):
            actual, actual_grads = _gradients(model, lambda: forward(**text_roots(ids, seq)))
            _equal(actual, expected)
            assert actual_grads.keys() == expected_grads.keys()
            for name, gradient in expected_grads.items():
                _equal(actual_grads[name], gradient)
        with pytest.raises(ValueError, match="identity/alias"):
            captured.program(ids, replace(roots["seq"], input_ids=ids.clone()))
    layouts = dict(captured.program.meta["isoexec_root_layouts"])
    assert any(source.root == "seq" and source.path == (("attr", "cu_seqlens"),) and axis is None
               for source, axis in layouts.items())


class ImplicitAuxModel(AuxModel):
    def forward(self, input_ids):
        hidden = self.embed(input_ids)
        aux = {}
        for index, layer in enumerate(self.layers):
            value, scores = layer(hidden, return_aux=True)
            hidden = hidden + value
            aux[f"layers.{index}.router.scores_full"] = scores
        return self.head(hidden), aux


def test_internal_seq_preserves_decoder_block_state_ownership_and_gradients():
    # Use the mixed Attention/GDN stage-ownership fixture from test_partition_cpu.
    model, reference = ImplicitModel(), Model("cpu")
    for owner in (model, reference):
        first, second = owner.units
        assert isinstance(first, Block) and isinstance(second, Block)
        first.mix = inn.Attention(hidden=16, heads=4, kv_heads=2, head_dim=4,
                                  rope_theta=10000, device="cpu")
        second.mix = inn.GDN(hidden=16, key_heads=2, value_heads=4, key_head_dim=4,
                             value_head_dim=4, conv_kernel=4, device="cpu")
        owner.units[0] = inn.DecoderBlock(hidden=16, mixer=first.mix, mlp=first.ffn, device="cpu")
    _fill(model)
    reference.load_state_dict(model.state_dict())
    examples = text_inputs(model, device="cpu", max_tokens=16)
    captured = capture(model, examples.args, seq=examples.seq,
                       dynamic_shapes=examples.dynamic_shapes, root_layouts=examples.root_layouts)
    explicit = text_inputs(reference, device="cpu", max_tokens=16)
    previous = capture(reference, explicit.args, explicit.kwargs,
                       dynamic_shapes=explicit.dynamic_shapes, root_layouts=explicit.root_layouts)
    assignments = ((0, 1), (1, 2))
    stages = partition(captured, assignments)
    previous_stages = partition(previous, assignments)
    assert tuple(stage.plan.contract for stage in stages) == tuple(stage.plan.contract for stage in previous_stages)
    state_stages = {decl.state_id: stage.plan.index for stage in stages for decl in stage.plan.contract.state_decls}
    assert state_stages == {"units.0.mixer": 0, "units.1.mix": 1}
    block_call = next(node for node in captured.program.graph.nodes
                      if node.op == "call_module" and node.target == "units.0")
    assert isinstance(block_call.args[1], torch.fx.Node) and block_call.args[1].target == "seq"
    composed = compose_stages(captured, stages)
    for owner in (model, reference):
        inn.place(owner, trivial_placement(), op_table=OpTable(mode="reference"))
    seq = examples.seq
    assert seq is not None
    expected, expected_grads = _gradients(reference, lambda: reference(**text_roots(examples.args[0], seq)))
    for forward in (captured.program, composed):
        actual, actual_grads = _gradients(model, lambda: forward(**text_roots(examples.args[0], seq)))
        _equal(actual, expected)
        assert actual_grads.keys() == expected_grads.keys()
        for name, gradient in expected_grads.items():
            _equal(actual_grads[name], gradient)


def test_internal_seq_keeps_moe_aux_tree_one_call_and_aux_gradients():
    model, reference = ImplicitAuxModel(), AuxModel()
    _fill(model)
    reference.load_state_dict(model.state_dict())
    examples = text_inputs(model, device="cpu", max_tokens=8)
    captured = capture(model, examples.args, seq=examples.seq, dynamic_shapes=examples.dynamic_shapes)
    calls = [node for node in captured.program.graph.nodes
             if node.op == "call_module" and node.target in ("layers.0", "layers.1")]
    assert len(calls) == 2 and all(node.kwargs == {"return_aux": True} for node in calls)
    assert all(len(node.args) == 2 and isinstance(node.args[1], torch.fx.Node)
               and node.args[1].target == "seq" for node in calls)
    stages = partition(captured, ((0, 1), (1, 2)))
    composed = compose_stages(captured, stages)
    for target in (model, reference):
        for component in target.modules():
            if isinstance(component, inn.Component):
                component.prepare_output_contract()
        inn.place(target, trivial_placement(), op_table=OpTable(mode="reference"))
    assert examples.seq is not None
    roots = text_roots(examples.args[0], examples.seq)

    def run(owner, forward):
        owner.zero_grad(set_to_none=True)
        logits, aux = forward(**roots)
        torch.stack([scores[:, 0].mean() for scores in aux.values()]).sum().backward()
        gradients = {name: value.grad.clone() for name, value in owner.named_parameters()
                     if value.grad is not None}
        assert gradients["layers.0.router.weight"].abs().sum() > 0
        return logits.detach(), {name: value.detach() for name, value in aux.items()}, gradients

    expected = run(reference, reference)
    for forward in (captured.program, composed):
        actual = run(model, forward)
        _equal(actual[0], expected[0])
        for got, want in zip(actual[1:], expected[1:], strict=True):
            assert got.keys() == want.keys()
            for name in want:
                _equal(got[name], want[name])


def test_internal_seq_preserves_authored_calling_convention_and_defaults():
    class CallingConvention(ImplicitModel):
        def forward(self, input_ids, /, *scales, factor=1.0, **offsets):
            assert "seq" not in offsets
            x = self.lexicon(input_ids)
            for unit in self.units:
                x = unit(x)
            return self.readout(self.finish(x) * (factor + sum(scales) + sum(offsets.values())))

    model = CallingConvention()
    _fill(model)
    examples = text_inputs(ImplicitModel(), device="cpu")
    captured = capture(model, (*examples.args, 0.25, 0.5), {"offset": 0.125}, seq=examples.seq)
    signature = captured.program.meta["isoexec_input_signature"]
    assert signature.parameters["seq"].kind == inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["factor"].default == 1.0
    inn.place(model, trivial_placement(), op_table=OpTable(mode="reference"))
    output = captured.program(examples.args[0], 0.25, 0.5, seq=examples.seq, offset=0.125)
    assert output.shape == (4, 32)
    with pytest.raises(ValueError, match="specialized scalar"):
        captured.program(examples.args[0], 0.25, 0.5, seq=examples.seq, offset=0.125, factor=2.0)


def test_internal_seq_refuses_authored_root_collision():
    model = ExplicitModel()
    examples = text_inputs(model, device="cpu")
    with pytest.raises(PipelineError, match="conflicts with an authored seq"):
        capture(model, examples.args, examples.kwargs, seq=examples.args[1])


def test_internal_seq_fills_defaults_before_positional_only_component_argument(monkeypatch):
    registration = importlib.import_module("isoexec.model.v2.component_capture")
    monkeypatch.setattr(registration, "_REGISTERED", dict(registration._REGISTERED))

    class PositionalMLP(inn.MLP):
        def forward(self, x, scale=0.5, seq=None, /):
            assert seq is not None
            return super().forward(x * scale, seq)

    register_capture_component(PositionalMLP, sequence_context=True)
    model = ImplicitModel()
    for unit in model.units:
        unit.ffn = PositionalMLP(hidden=16, intermediate=32, device="cpu")
    _fill(model)
    examples = text_inputs(model, device="cpu", max_tokens=8)
    captured = capture(model, examples.args, seq=examples.seq, dynamic_shapes=examples.dynamic_shapes)
    calls = [node for node in captured.program.graph.nodes
             if node.op == "call_module" and str(node.target).endswith(".ffn")]
    assert len(calls) == 2
    assert all(len(node.args) == 3 and node.args[1] == 0.5 and not node.kwargs
               and isinstance(node.args[2], torch.fx.Node) and node.args[2].target == "seq" for node in calls)
    inn.place(model, trivial_placement(), op_table=OpTable(mode="reference"))
    sequence = examples.seq
    assert sequence is not None

    def explicit():
        seq = text_roots(examples.args[0], sequence)["seq"]
        hidden = model.lexicon(examples.args[0])
        for unit in model.units:
            assert isinstance(unit, ExplicitBlock) and unit.mix is not None
            hidden = hidden + unit.mix(unit.norm(hidden), seq)
            hidden = hidden + unit.ffn(unit.norm(hidden), 0.5, seq)
        return model.readout(model.finish(hidden) * model.scale, replicated_tokens=False)

    expected, expected_grads = _gradients(model, explicit)
    actual, actual_grads = _gradients(model, lambda: captured.program(**text_roots(examples.args[0], sequence)))
    _equal(actual, expected)
    assert actual_grads.keys() == expected_grads.keys()
    for name in expected_grads:
        _equal(actual_grads[name], expected_grads[name])


def test_trace_sequence_is_current_and_cleared_after_failure():
    class Failing(nn.Module):
        def forward(self, input_ids):
            raise RuntimeError("authored failure")

    examples = text_inputs(ImplicitModel(), device="cpu")
    assert examples.seq is not None
    session = CaptureSession(Failing(), examples.args, seq=examples.seq)
    first = session.begin(session.example_values)
    other = replace(examples.seq, positions=examples.seq.positions + 7)
    second = session.begin((examples.args[0], other))
    assert session.sequence is second[1] and second[1] is not first[1]
    assert session.sequence is not None
    assert session.sequence.positions is other.positions
    assert session.encode(second[1], []) == Argument("root", 1)
    root = ExportRoot(Failing(), session)
    with pytest.raises(RuntimeError, match="authored failure"):
        root(*session.export_values)
    assert session.sequence is None


def test_normalized_internal_seq_releases_session_and_examples(monkeypatch):
    sessions = []

    def session(*args: Any, **kwargs: Any):
        result = CaptureSession(*args, **kwargs)
        sessions.append(weakref.ref(result))
        return result

    monkeypatch.setattr(importlib.import_module("isoexec.model.v2.capture"), "CaptureSession", session)

    def build():
        model = ImplicitModel("meta")
        examples = text_inputs(model, device="cpu")
        result = capture(model, examples.args, seq=examples.seq, dynamic_shapes=examples.dynamic_shapes)
        tensors = [weakref.ref(value) for value in pytree.tree_leaves((examples.args, examples.seq))
                   if isinstance(value, torch.Tensor)]
        return result, tensors

    captured, tensors = build()
    gc.collect()
    assert captured.program.graph.nodes
    assert sessions and sessions[0]() is None
    assert tensors and all(reference() is None for reference in tensors)


@pytest.mark.parametrize("supply", [False, True])
@pytest.mark.parametrize("explicit_none", [False, True])
def test_custom_component_requires_registration_and_preserves_explicit_none(supply, explicit_none, monkeypatch):
    registration = importlib.import_module("isoexec.model.v2.component_capture")
    monkeypatch.setattr(registration, "_REGISTERED", dict(registration._REGISTERED))

    class CustomMLP(inn.MLP):
        def forward(self, x, seq=None, aux=None):
            return super().forward(x, seq, aux)

    register_capture_component(CustomMLP, sequence_context=supply)

    class CustomBlock(ImplicitBlock):
        def __init__(self):
            super().__init__()
            self.ffn = CustomMLP(hidden=16, intermediate=32, device="cpu")

        def forward(self, x):
            assert self.mix is not None
            x = x + self.mix(self.norm(x))
            return x + (self.ffn(self.norm(x), None) if explicit_none else self.ffn(self.norm(x)))

    class CustomModel(ImplicitModel):
        def __init__(self):
            super().__init__()
            self.units[0] = CustomBlock()

    model = CustomModel()
    examples = text_inputs(model, device="cpu")
    captured = capture(model, examples.args, seq=examples.seq, dynamic_shapes=examples.dynamic_shapes)
    call = next(node for node in captured.program.graph.nodes
                if node.op == "call_module" and node.target == "units.0.ffn")
    if explicit_none:
        assert call.args[1] is None
    elif supply:
        assert isinstance(call.args[1], torch.fx.Node) and call.args[1].target == "seq"
    else:
        assert len(call.args) == 1 and not call.kwargs


def test_sequence_registration_refuses_invalid_or_changed_contracts(monkeypatch):
    registration = importlib.import_module("isoexec.model.v2.component_capture")
    monkeypatch.setattr(registration, "_REGISTERED", dict(registration._REGISTERED))

    class WithSequence(inn.MLP):
        pass

    class WithoutSequence(inn.MLP):
        def forward(self, x):
            return super().forward(x)

    with pytest.raises(TypeError, match="sequence_context must be a bool"):
        register_capture_component(WithSequence, sequence_context=cast(Any, 1))
    with pytest.raises(ValueError, match="requires an explicit seq parameter"):
        register_capture_component(WithoutSequence, sequence_context=True)
    assert WithSequence not in registration._REGISTERED and WithoutSequence not in registration._REGISTERED
    register_capture_component(WithSequence, sequence_context=True)
    with pytest.raises(ValueError, match="sequence contract changed"):
        register_capture_component(WithSequence, sequence_context=False)
    assert registration.supplies_sequence_context(WithSequence(hidden=16, intermediate=32))
