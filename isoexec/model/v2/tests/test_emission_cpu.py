"""Public parameter names follow actual held bindings and declared tie owners."""

from dataclasses import replace
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors.torch import save_file

from isoexec import api
from isoexec.model.v2.build import EagerV2Model
from isoexec.model.v2.capture import capture
from isoexec.model.v2.metadata import prepare_metadata
from isoexec.model.v2.partition import partition
from isoexec.model.v2.prepare import ModelPreparation, materialize_stage
from isoexec.model.v2.runtime import RuntimeStage
from isoexec.model.v2.sharding import tensor_plan_facts
from isoexec.model.v2.tests.test_prepare_cpu import BufferedModel
from isoexec.model.v2.text import text_inputs
from isoexec.model.v2.weights import WeightMap
from isoexec.ops.table import OpTable
from isoexec.runtimes.host_protocol import weight_emission_host
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import Axis, ShardError, TieDecl, replicated, torch_dtype
from isoexec.nn import LMHead


def _hosts(model: BufferedModel, tmp_path: Path, spans: tuple[tuple[int, int], ...], *, alias_owner=False):
    model.eval()
    examples = text_inputs(model, device="cpu")
    captured = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes)
    metadata = prepare_metadata(model, captured)
    if alias_owner:
        inventory = replace(metadata.inventory,
                            ties=(TieDecl("lexicon.weight", ("readout.weight",), owner="readout.weight"),))
        metadata = replace(metadata, inventory=inventory)
        captured = replace(captured, inventory=inventory)
    preparation = ModelPreparation(metadata, tensor_plan_facts(model, metadata.inventory),
                                   WeightMap({name: name for name in (*metadata.inventory, *metadata.inventory.buffers)}))
    checkpoint = tmp_path / "names.safetensors"
    save_file({name: torch.zeros(spec.shape, dtype=torch_dtype(spec.dtype))
               for name, spec in {**metadata.inventory.tensors, **metadata.inventory.buffers}.items()}, str(checkpoint))
    stages = partition(captured, spans)
    hosts = []
    for rank, stage in enumerate(stages):
        placement = replace(trivial_placement(), pp=Axis(len(spans), rank))
        prepared = materialize_stage(stage, preparation, placement, device="cpu", checkpoint=checkpoint,
                                     op_table=OpTable(mode="reference"))
        hosts.append(EagerV2Model(RuntimeStage(prepared).admit(), inspect.signature(model.forward)))
    return tuple(hosts), stages


def test_public_names_preserve_pp_tie_owner_buffers_and_framework_wrappers(tmp_path: Path):
    model = BufferedModel()
    hosts, stages = _hosts(model, tmp_path, ((0, 1), (1, 2)))
    first, last = (api.names(host) for host in hosts)
    assert "lexicon.weight" in first and "lexicon.weight" not in last
    assert all("readout.weight" not in names for names in (first, last))
    assert "units.0.ffn.up" in first and "units.1.ffn.up" in last
    assert set(first).isdisjoint(last)
    assert tuple(sorted((*first, *last))) == tuple(sorted(name for name, _ in model.named_parameters()))
    offset = next(record for record in stages[0].plan.emission_plans if record.canonical_name == "offset")
    assert offset.consumer_stages == (0, 1)
    assert all("offset" not in names and "constant" not in names for names in (first, last))
    assert all(not hasattr(host.stage, "cfg") for host in hosts)
    wrapped = SimpleNamespace(module=SimpleNamespace(module=hosts[-1]))
    assert weight_emission_host(wrapped) is hosts[-1] and api.names(wrapped) == last
    cycle = SimpleNamespace()
    cycle.module = cycle
    assert weight_emission_host(cycle) is None


def test_same_stage_tie_honors_explicit_alias_owner_even_when_parameter_iteration_deduplicates(tmp_path: Path):
    (host,), stages = _hosts(BufferedModel(), tmp_path, ((0, 2),), alias_owner=True)
    owner = next(record for record in stages[0].plan.emission_plans if record.canonical_name == "lexicon.weight")
    assert owner.tensor.explicit_owner and owner.emitter_local_name == "readout.weight"
    prepared = host.runtime.prepared
    assert prepared.module.get_parameter("lexicon.weight") is prepared.module.get_parameter("readout.weight")
    assert "readout.weight" not in dict(prepared.module.named_parameters())
    assert {binding.local_name for binding in prepared.bindings if binding.canonical_name == "lexicon.weight"} == {
        "lexicon.weight", "readout.weight",
    }
    assert "lexicon.weight" in api.names(host) and "readout.weight" not in api.names(host)


class _GenericShared(BufferedModel):
    def __init__(self):
        super().__init__()
        self.shared = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16, device="meta"))

    def tensor_axes(self):
        return {"shared": replicated()}

    def forward(self, input_ids, seq, *, factor=1.0):
        hidden = self.lexicon(input_ids)
        for block in self.units:
            hidden = block(hidden, seq) + self.shared
        return self.readout(self.finish(hidden) * factor)


def test_public_names_refuse_undeclared_cross_stage_emission_owner(tmp_path: Path):
    hosts, stages = _hosts(_GenericShared(), tmp_path, ((0, 1), (1, 2)))
    shared = next(record for record in stages[0].plan.emission_plans if record.canonical_name == "shared")
    assert shared.consumer_stages == (0, 1) and not shared.tensor.explicit_owner
    for host in hosts:
        with pytest.raises(ShardError, match="'shared'.*PP stages.*no Phase 5 emission owner.*Phase 6"):
            api.names(host)


def test_explicit_owner_refuses_missing_or_nonunique_consumers_without_changing_inferred_alias_policy():
    model = BufferedModel().eval()
    model.unused_head = LMHead(vocab=32, hidden=16, tied_to=model.lexicon.weight)
    examples = text_inputs(model, device="cpu")
    captured = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes)
    spans = ((0, 1), (1, 2))
    tie = captured.inventory.ties[0]
    assert "unused_head.weight" in tie.aliases
    inventory = replace(captured.inventory, ties=(replace(tie, owner="unused_head.weight"),))
    with pytest.raises(ShardError, match="explicit TieDecl.owner 'unused_head.weight'.*matched stages=\\(\\)"):
        partition(replace(captured, inventory=inventory), spans)
    # A valid named head owner stays authoritative across PP.
    inventory = replace(captured.inventory, ties=(replace(tie, owner="readout.weight"),))
    stages = partition(replace(captured, inventory=inventory), spans)
    owner = next(record for record in stages[0].plan.emission_plans if record.canonical_name == "lexicon.weight")
    assert owner.tensor.explicit_owner and owner.emitter_stage == 1 and owner.policy == "declared_tie"

    class SharedAlias(_GenericShared):
        def __init__(self):
            super().__init__()
            self.register_parameter("alias", self.shared)

        def tensor_axes(self):
            return {"shared": replicated(), "alias": replicated()}

    shared = SharedAlias().eval()
    examples = text_inputs(shared, device="cpu")
    captured = capture(shared, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes)
    stages = partition(captured, spans)
    inferred = next(record for record in stages[0].plan.emission_plans if record.canonical_name == "shared")
    assert not inferred.tensor.explicit_owner and inferred.policy == "first_consumer"
    assert inferred.emitter_stage == 0 and inferred.consumer_stages == (0, 1)
    ties = tuple(replace(tie, owner="alias") if tie.logical == "shared" else tie for tie in captured.inventory.ties)
    inventory = replace(captured.inventory, ties=ties)
    with pytest.raises(ShardError, match="explicit TieDecl.owner 'alias'.*matched stages=\\(0, 1\\)"):
        partition(replace(captured, inventory=inventory), spans)
