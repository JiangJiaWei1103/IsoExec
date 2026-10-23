"""Stage composition preserves authored work, identities and state ownership."""

from collections.abc import Callable

import pytest
import torch
from torch import nn

import isoexec.nn as inn
from isoexec.model.v2.capture import capture
from isoexec.model.v2.graph import PipelineError
from isoexec.model.v2.ownership import canonical_tensor_ownership
from isoexec.model.v2.partition import partition
from isoexec.model.v2.tests.partition_helpers import compose_stages
from isoexec.model.v2.tests.test_capture_cpu import Block, Model as StateModel, example_inputs
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import replicated


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.lexicon = inn.Embedding(vocab=32, hidden=16, device="cpu")
        self.blocks = nn.ModuleList([Block("cpu") for _ in range(4)])
        self.register_buffer("offset", torch.full((16,), 0.02, dtype=torch.bfloat16))
        self.finish = inn.RMSNorm(hidden=16, role="final", device="cpu")
        self.head = inn.LMHead(vocab=31, padded_vocab=32, hidden=16,
                                 tied_to=self.lexicon.weight, device="cpu")

    def synced_buffers(self):
        return {"offset": replicated()}

    def forward(self, input_ids, seq, residual, *, factor=0.5):
        x = self.lexicon(input_ids) + self.offset
        carried = x + residual
        view = carried.view_as(carried)
        for index, block in enumerate(self.blocks):
            x = block(x, seq)
            if index == 0:
                carried += x
            if index == 2:
                x = x + view + residual
        return self.head(self.finish(x + self.offset) * factor, replicated_tokens=False)


ASSIGNMENTS = (
    ((0, 2), (2, 4)),
    ((0, 1), (1, 2), (2, 3), (3, 4)),
    ((0, 2), (2, 2), (2, 4)),
)


def test_inferred_layers_follow_live_hidden_dependency_when_final_auxiliary_is_independent():
    class Pair(nn.Module):
        def __init__(self):
            super().__init__()
            self.ffn = inn.MLP(hidden=16, intermediate=32, device='cpu')

        def forward(self, hidden, seq):
            value = self.ffn(hidden, seq)
            auxiliary = torch.ones_like(seq.positions, dtype=torch.bfloat16).unsqueeze(1)
            return hidden + value, auxiliary

    class Paired(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = inn.Embedding(vocab=32, hidden=16, device='cpu')
            self.blocks = nn.ModuleList([Pair(), Pair()])
            self.head = inn.LMHead(vocab=32, hidden=16, tied_to=self.embed.weight, device='cpu')

        def forward(self, input_ids, seq):
            hidden = self.embed(input_ids)
            auxiliaries = []
            for block in self.blocks:
                hidden, auxiliary = block(hidden, seq)
                auxiliaries.append(auxiliary)
            return self.head(hidden + auxiliaries[0] + auxiliaries[1])

    model = Paired()
    captured = capture(model, example_inputs())
    assert captured.layer_source == 'inferred'
    assert [layer.path for layer in captured.layers] == ['blocks.0', 'blocks.1']
    stages = partition(captured, ((0, 1), (1, 2)))
    composition = compose_stages(captured, stages)
    generator = torch.Generator().manual_seed(211)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * .04)
    inn.place(model, trivial_placement(), op_table=OpTable(mode='reference'))

    def run(forward):
        model.zero_grad(set_to_none=True)
        output = forward(*example_inputs())
        output.square().mean().backward()
        gradients = {}
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
            gradients[name] = parameter.grad.clone()
        return output, gradients
    eager, eager_gradients = run(model)
    staged, staged_gradients = run(composition)
    assert torch.equal(eager.view(torch.uint8), staged.view(torch.uint8))
    for name in eager_gradients:
        assert torch.equal(eager_gradients[name].view(torch.uint8), staged_gradients[name].view(torch.uint8)), name


@pytest.mark.parametrize("assignment", ASSIGNMENTS, ids=["pp2", "pp4", "empty_middle"])
def test_stages_preserve_alias_versions_gradients_ties_and_head(assignment):
    model = Model().eval()
    ids, seq = example_inputs()
    residual = torch.full((ids.numel(), 16), 0.02, dtype=torch.bfloat16, requires_grad=True)
    captured = capture(model, (ids, seq, residual))
    stages = partition(captured, assignment)
    plans = tuple(stage.plan for stage in stages)
    composition = compose_stages(captured, stages)
    assert composition.training is False and all(stage.training is False for stage in stages)
    assert tuple(plan.layers for plan in plans) == tuple(tuple(range(*span)) for span in assignment)
    emission = plans[0].emission_plans
    assert all(plan.emission_plans is emission for plan in plans)
    tied = next(record for record in emission if record.canonical_name == "lexicon.weight")
    assert tied.consumer_stages == (0, len(assignment) - 1)
    assert tied.policy == "declared_tie" and tied.emitter_stage == 0 and tied.emitter_local_name == "lexicon.weight"
    assert tied.tensor.logical_owner == "lexicon.weight"
    assert tied.local_names(len(assignment) - 1) == ("head.weight",)
    for plan in plans:
        if plan.index in (0, len(assignment) - 1):
            assert plan.cross_stage_parameters == (("lexicon.weight", (0, len(assignment) - 1)),)
        else:
            assert not plan.cross_stage_parameters
    assert stages[0].get_parameter("lexicon.weight") is model.lexicon.weight
    assert stages[-1].get_parameter("head.weight") is model.lexicon.weight
    last_bindings = {binding.local_name: binding.canonical_name for binding in plans[-1].tensors}
    assert last_bindings["head.weight"] == "lexicon.weight"
    assert any(sum(value.source == "activation" and value.kind == "tensor" for value in stage.outputs) > 1
               for stage in plans[:-1])
    stage_names = [{name for name, _ in stage.named_parameters()} for stage in stages]
    assert all(not any(name.startswith("blocks.2.") for name in names) for names in stage_names[:1])

    generator = torch.Generator().manual_seed(17)
    with torch.no_grad():
        for value in model.parameters():
            value.copy_(torch.randn(value.shape, generator=generator) * 0.04)
    inn.place(model, trivial_placement(side="trainer"), op_table=OpTable(mode="reference"))

    def run(forward: Callable[..., torch.Tensor]):
        model.zero_grad(set_to_none=True)
        residual.grad = None
        logits = forward(seq=seq, residual=residual, input_ids=ids)
        assert logits.shape == (ids.numel(), 31) and logits.dtype == torch.float32
        logits.square().mean().backward()
        assert residual.grad is not None and torch.isfinite(residual.grad).all()
        grads: dict[str, torch.Tensor] = {"input": residual.grad.clone()}
        for name, value in model.named_parameters():
            assert value.grad is not None and torch.isfinite(value.grad).all(), name
            grads[name] = value.grad.clone()
        return logits.detach(), grads

    expected, expected_grads = run(model)
    actual, actual_grads = run(composition)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert actual_grads.keys() == expected_grads.keys()
    for name in actual_grads:
        assert torch.equal(actual_grads[name].view(torch.uint8), expected_grads[name].view(torch.uint8)), name

    def separate_logits(*, input_ids, seq, residual):
        values = {"input_ids": input_ids, "seq": seq, "residual": residual, "factor": 0.5}
        for index, (stage, plan) in enumerate(zip(stages, plans, strict=True)):
            arguments = tuple(values[value.name] for value in plan.inputs)
            if index == len(stages) - 1:
                return stage.compute_logits(*stage.forward_body(*arguments))
            outputs = stage(*arguments)
            values.update((value.name, output) for value, output in zip(plan.outputs, outputs, strict=True))
        raise AssertionError("No final stage")

    calls: list[nn.Module] = []
    handles = [module.register_forward_hook(lambda module, _args, _value: calls.append(module))
               for module in (model.head, *(model.get_submodule(f"blocks.{index}.ffn") for index in range(4)))]
    try:
        split_actual, split_grads = run(separate_logits)
    finally:
        for handle in handles:
            handle.remove()
    assert len(calls) == 5 and len({id(module) for module in calls}) == 5
    assert torch.equal(split_actual.view(torch.uint8), expected.view(torch.uint8))
    for name in split_grads:
        assert torch.equal(split_grads[name].view(torch.uint8), expected_grads[name].view(torch.uint8)), name
    offset = next(record for record in emission if record.canonical_name == "offset")
    assert offset.consumer_stages == (0, len(assignment) - 1)
    assert all("offset" not in dict(plan.cross_stage_parameters) for plan in plans)
    model.offset = torch.full((16,), 0.07, dtype=torch.bfloat16)
    for stage in stages:
        if "offset" in dict(stage.named_buffers()):
            stage.offset = model.offset.clone()
    changed, changed_grads = run(model)
    reloaded, reloaded_grads = run(separate_logits)
    assert not torch.equal(changed, expected)
    assert torch.equal(reloaded.view(torch.uint8), changed.view(torch.uint8))
    for name in reloaded_grads:
        assert torch.equal(reloaded_grads[name].view(torch.uint8), changed_grads[name].view(torch.uint8)), name
    with pytest.raises((ValueError, RuntimeError), match="dtype|metadata"):
        composition(ids.float(), seq, residual)


def test_assignment_refusals_name_the_invalid_mapping():
    model = Model()
    ids, seq = example_inputs()
    captured = capture(model, (ids, seq, torch.zeros((4, 16), dtype=torch.bfloat16)))
    for assignment in ((), ((0, 1), (2, 4)), ((0, 3), (2, 4)), ((0, 4), (4, 3)), ((0, 5),)):
        with pytest.raises(PipelineError) as caught:
            partition(captured, assignment)
        assert caught.value.code and caught.value.location and caught.value.action
        assert "assignment" in caught.value.phase or "partition" in caught.value.phase


def test_stage_state_contract_uses_original_paths_and_invocation_owners():
    model = StateModel()
    first, second = model.units
    assert isinstance(first, Block) and isinstance(second, Block)
    first.mix = inn.Attention(hidden=16, heads=4, kv_heads=2, head_dim=4, rope_theta=10000)
    second.mix = inn.GDN(hidden=16, key_heads=2, value_heads=4, key_head_dim=4, value_head_dim=4, conv_kernel=4)
    model.units[0] = inn.DecoderBlock(hidden=16, mixer=first.mix, mlp=first.ffn)
    captured = capture(model, example_inputs())
    stages = partition(captured, ((0, 1), (1, 2)))
    state_paths = ("units.0.mixer", "units.1.mix")
    state_stages = {decl.state_id: stage.plan.index for stage in stages for decl in stage.plan.contract.state_decls}
    assert state_stages == dict(zip(state_paths, (0, 1), strict=True))
    for index, stage in enumerate(stages):
        plan = stage.plan
        assert len(plan.contract.state_refs) == len(plan.contract.state_decls) == 1
        ref, decl = plan.contract.state_refs[0], plan.contract.state_decls[0]
        assert ref.module_path == ref.state_id == decl.state_id == state_paths[index]
        assert stage.get_submodule(ref.module_path) is model.get_submodule(ref.module_path)
        assert captured.state_nodes[ref.module_path] in {node.name for node in stage.graph.nodes}
        assert ref.module_path in plan.contract.op_facts
        assert all(value.name != ref.state_id for value in plan.outputs)


def test_cross_stage_parameter_gradients_sum_to_reference(tmp_path):
    """A mathematical oracle for canonical gradient contributions.

    CPU RuntimeStage composition and the manual sum below do not prove native
    Megatron cross-stage synchronization. No production host admission is used.
    """
    from isoexec.model.v2.runtime import RuntimeStage
    from isoexec.model.v2.tests.test_prepare_cpu import _fixture, _materialize

    _, reference_preparation, reference_stages, path, _ = _fixture(tmp_path, ((0, 2),))
    reference = tuple(RuntimeStage(stage).admit() for stage in _materialize(reference_stages, reference_preparation, path))
    _, preparation, stages, path, _ = _fixture(tmp_path, ((0, 1), (1, 2)))
    pipeline = tuple(RuntimeStage(stage).admit() for stage in _materialize(stages, preparation, path))
    assert all(runtime.plan.cross_stage_parameters for runtime in pipeline)

    def run(runtimes):
        ids, seq = example_inputs()
        roots, activations = {"input_ids": ids, "seq": seq}, {}
        output = None
        for runtime in runtimes:
            output = runtime.run(roots, activations)
            if runtime.head_path is None:
                activations = {value.name: tensor for value, tensor in zip(runtime.activation_outputs, output, strict=True)}
        assert isinstance(output, torch.Tensor)
        output.square().mean().backward()
        return output

    expected, actual = run(reference), run(pipeline)
    assert torch.equal(expected, actual)
    expected_grads = {binding.canonical_name: reference[0].module.get_parameter(binding.local_name).grad
                      for binding in reference[0].prepared.bindings if binding.kind == "parameter"}
    contributions = {}
    for runtime in pipeline:
        seen = set()
        for binding in runtime.prepared.bindings:
            if binding.kind != "parameter":
                continue
            parameter = runtime.module.get_parameter(binding.local_name)
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            gradient = parameter.grad
            assert gradient is not None and torch.isfinite(gradient).all()
            canonical = binding.canonical_name
            contributions[canonical] = (gradient.clone() if canonical not in contributions
                                         else contributions[canonical] + gradient)
    assert contributions.keys() == expected_grads.keys()
    for name, gradient in expected_grads.items():
        assert gradient is not None and torch.equal(gradient, contributions[name]), name


def test_logical_owner_survives_a_partition_change_that_moves_the_physical_emitter():
    class LateShared(Model):
        def __init__(self):
            super().__init__()
            self.shared = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))

        def tensor_axes(self):
            return {'shared': replicated()}

        def forward(self, input_ids, seq, residual, *, factor=0.5):
            value = self.lexicon(input_ids) + residual
            for index, block in enumerate(self.blocks):
                value = block(value, seq)
                if index in (1, 3):
                    value = value + self.shared
            return self.head(self.finish(value) * factor)

    model = LateShared()
    ids, seq = example_inputs()
    captured = capture(model, (ids, seq, torch.zeros((ids.numel(), 16), dtype=torch.bfloat16)))
    pp2 = partition(captured, ASSIGNMENTS[0])
    pp4 = partition(captured, ASSIGNMENTS[1])
    logical = {entry.canonical_name: entry for entry in canonical_tensor_ownership(captured.inventory)}
    first = next(entry for entry in pp2[0].plan.emission_plans if entry.canonical_name == 'shared')
    second = next(entry for entry in pp4[0].plan.emission_plans if entry.canonical_name == 'shared')
    assert first.emitter_stage == 0 and second.emitter_stage == 1
    assert first.tensor == second.tensor == logical['shared'] and first.tensor.logical_owner == 'shared'
