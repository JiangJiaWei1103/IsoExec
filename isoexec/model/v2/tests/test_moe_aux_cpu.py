"""Router outputs and loss gradients survive capture and stage extraction."""

import pytest
import torch
from torch import nn

import isoexec.nn as inn
from isoexec.model.v2.capture import capture
from isoexec.model.v2.partition import define_stage, partition
from isoexec.model.v2.tests.partition_helpers import compose_stages
from isoexec.model.v2.tests.test_definition_cpu import _forward
from isoexec.model.v2.tests.test_output_contract_cpu import _fill
from isoexec.model.v2.text import text_inputs
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import make_sequence_context


class Model(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.embed = inn.Embedding(vocab=32, hidden=16, device=device)
        self.layers = nn.ModuleList(inn.MoE(hidden=16, num_experts=4, top_k=2,
            intermediate=8, shared_intermediate=8, device=device) for _ in range(2))
        self.head = inn.LMHead(vocab=32, hidden=16, device=device)

    def forward(self, input_ids, seq):
        hidden = self.embed(input_ids)
        aux = {}
        for index, layer in enumerate(self.layers):
            value, scores = layer(hidden, seq, return_aux=True)
            hidden = hidden + value
            aux[f"layers.{index}.router.scores_full"] = scores
        return self.head(hidden), aux


@pytest.mark.parametrize("tokens", [1, 4])
@pytest.mark.parametrize("aux_only", [True, False])
@pytest.mark.parametrize("entrypoint", ["partition", "define_stage"])
def test_moe_aux_outputs_and_gradients(tokens, aux_only, entrypoint):
    model = Model()
    _fill(model)
    examples = text_inputs(model, device="cpu", max_tokens=8)
    captured = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes)
    if entrypoint == "define_stage":
        definitions = tuple(define_stage(captured, ((0, 1), (1, 2)), pp_rank=rank) for rank in range(2))
        stages = tuple(definition.module for definition in definitions)

        def composed(input_ids, seq):
            return _forward(definitions, input_ids=input_ids, seq=seq)
    else:
        stages = partition(captured, ((0, 1), (1, 2)))
        composed = compose_stages(captured, stages)
    assert [tuple(next(node for node in stage.graph.nodes if node.op == "output").args[0][1]) for stage in stages] == [
        ("layers.0.router.scores_full",), ("layers.1.router.scores_full",)]
    inn.place(model, trivial_placement(side="trainer"), op_table=OpTable(mode="reference"))
    ids = torch.arange(tokens)
    cu = torch.tensor([0, tokens], dtype=torch.int32)
    seq = make_sequence_context(torch.arange(tokens), cu, max_q=tokens, max_kv=tokens,
                                input_ids=ids, cu_seqlens_cpu=cu.clone())

    def run(forward):
        model.zero_grad(set_to_none=True)
        logits, aux = forward(ids, seq)
        assert len(aux) == 2
        for scores in aux.values():
            assert scores.shape == (tokens, 4) and scores.dtype == torch.float32
        # Transport/gradient coverage needs no native training dependency.
        loss = torch.stack([scores[:, 0].mean() for scores in aux.values()]).sum()
        if not aux_only:
            loss = logits.square().mean() + 0.01 * loss
        loss.backward()
        gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        assert all(torch.isfinite(value).all() for value in gradients.values())
        assert gradients["layers.0.router.weight"].abs().sum() > 0
        return logits.detach(), {key: value.detach() for key, value in aux.items()}, gradients

    expected = run(model)
    for forward in (captured.program, composed):
        actual = run(forward)
        assert torch.equal(actual[0], expected[0])
        for got, want in zip(actual[1:], expected[1:], strict=True):
            assert got.keys() == want.keys()
            for key in want:
                assert torch.equal(got[key], want[key]), key


@pytest.mark.parametrize("entrypoint", ["partition", "define_stage"])
def test_aux_output_without_a_stage_owner_is_rejected(entrypoint):
    class RootAux(Model):
        def forward(self, input_ids, seq):
            logits, _ = super().forward(input_ids, seq)
            return logits, {"embedding_weight": self.embed.weight}

    model = RootAux()
    examples = text_inputs(model, device="cpu")
    captured = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes)
    with pytest.raises(ValueError, match="Auxiliary outputs must be produced"):
        if entrypoint == "define_stage":
            define_stage(captured, ((0, 1), (1, 2)), pp_rank=0)
        else:
            partition(captured, ((0, 1), (1, 2)))


def test_component_output_leaves_cannot_alias_each_other():
    class Pair(inn.Component):
        def facts(self):
            return {}

        def _place(self, placement):
            pass

        def forward(self, hidden):
            value = hidden.clone()
            return value, value

    module = Pair()
    with pytest.raises(ValueError, match="another output"):
        module.abstract_output(torch.ones(4, 16, dtype=torch.bfloat16))


@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("aux_only", [False, True])
def test_megatron_stage_aux_survives_reentrant_checkpoint(tmp_path, monkeypatch, recompute, aux_only):
    from isoexec.runtimes.megatron import v2
    from isoexec.runtimes.megatron.checkpoint import HostTopology
    from isoexec.runtimes.megatron.tests.test_v2_cpu import _abi, _carrier, _run, _runtimes

    _abi(monkeypatch)

    def build(pp, checkpoint):
        runtimes, inputs, _ = _runtimes(tmp_path, pp=pp, model=Model("meta"))
        hosts = tuple(v2.build_host(runtime, _carrier(pp),
            topo=HostTopology.from_placement(runtime.prepared.placement), recompute=checkpoint)
            for runtime in runtimes)
        return hosts, inputs

    def run(pp, checkpoint):
        hosts, inputs = build(pp, checkpoint)
        logits = _run(hosts, inputs)
        aux = {key: value for host in hosts for key, value in host.last_aux.items()}
        assert all(value.requires_grad for value in aux.values())
        loss = torch.stack([scores[:, 0].mean() for scores in aux.values()]).sum()
        if not aux_only:
            loss = logits.square().mean() + 0.01 * loss
        loss.backward()
        gradients = {}
        for host in hosts:
            for binding in host.runtime.prepared.bindings:
                if binding.kind == "parameter":
                    value = host.stage.get_parameter(binding.local_name).grad
                    if value is not None:
                        gradients[binding.canonical_name] = value.clone()
        assert gradients["layers.0.router.weight"].abs().sum() > 0
        return logits.detach(), gradients

    expected, expected_grads = run(1, False)
    actual, actual_grads = run(2, recompute)
    assert torch.equal(actual, expected)
    # Reentrant checkpoint materializes zero adjoints for unused outputs.
    for name in actual_grads.keys() - expected_grads.keys():
        assert torch.count_nonzero(actual_grads[name]) == 0, name
    assert expected_grads.keys() <= actual_grads.keys()
    for name in expected_grads:
        assert torch.equal(actual_grads[name], expected_grads[name]), name
