"""Canonical byte/shard views; these tests execute no native GPU model kernels."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from safetensors.torch import load_file
from torch.multiprocessing.spawn import spawn

from isoexec import api
from isoexec.model.v2.capture import capture
from isoexec.model.v2.metadata import prepare_metadata
from isoexec.model.v2.partition import partition
from isoexec.model.v2.prepare import ModelPreparation, materialize_stage
from isoexec.model.v2.sharding import tensor_plan_facts
from isoexec.model.v2.tests.test_capture_cpu import Model
from isoexec.model.v2.tests.test_prepare_cpu import _fixture, _materialize
from isoexec.model.v2.text import text_inputs
from isoexec.model.v2.weights import WeightMap
from isoexec.nn import MoE
from isoexec.ops.abstract import AbstractOpTable
from isoexec.ops.moe.carriers import ExpertOutputs, RoutingResult
from isoexec.ops.moe.expert_parallel import expert_dispatch
from isoexec.ops.moe.reference import ref_combine, ref_expert_mlp
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import Axis, ShardError, torch_dtype
from isoexec.sync.v2 import CanonicalTransfer
from isoexec.sync.transfer_plan import TransferCapabilities, plan_wire_transfer
from isoexec.sync.pp_gather import pipeline_gathered_weights


class _PortHost:
    def __init__(self, port):
        self.canonical_weight_transfer = port

    @property
    def logical_model(self):
        raise AssertionError("canonical API must retain its transfer host")


def _expert_pipeline_model() -> Model:
    model = Model()
    # Ordinary disjoint stages isolate the weight schedule from PP tied-gradient
    # synchronization. This CPU fixture makes no native optimizer/kernel claim.
    model.readout.weight = torch.nn.Parameter(torch.empty_like(model.readout.weight))
    for block in model.units:
        block.ffn = MoE(hidden=16, num_experts=8, top_k=2, intermediate=32)
    return model


def _permuted_reference(x, routing, gate_up, down) -> ExpertOutputs:
    # The actual plain-Torch expert oracle returns per-slot rows; translate its
    # singleton dispatch batch to the existing transport's permutation ABI.
    output = ref_expert_mlp(x, routing, gate_up, down)
    return ExpertOutputs(output.rows[:, 0], "permuted", routing,
                         extra=torch.arange(x.shape[0], dtype=torch.int32))


def _permuted_reference_combine(routed: ExpertOutputs, shared) -> torch.Tensor:
    assert routed.combine_rows is not None
    return ref_combine(ExpertOutputs(routed.rows[routed.combine_rows.long()], "per_slot", routed.routing), shared)


def _expert_forward_backward(placement) -> None:
    """Real EP adjoints with a plain-Torch kernel oracle, not native OP admission."""
    gate_up = ((torch.arange(8 * 64 * 16).reshape(8, 64, 16) % 7 - 3) / 32).to(torch.bfloat16)
    down = ((torch.arange(8 * 16 * 32).reshape(8, 16, 32) % 5 - 2) / 16).to(torch.bfloat16)
    inputs = ((torch.arange(8 * 16).reshape(8, 16) % 11 + 1) / 16).to(torch.bfloat16)
    indices = torch.arange(8, dtype=torch.int32).reshape(4, 2).repeat(2, 1)
    probabilities = torch.tensor([[0.75, 0.25]], dtype=torch.float32).repeat(8, 1)
    lo, hi = placement.ep.rank * 2, (placement.ep.rank + 1) * 2
    start = placement.dp.rank * 4
    x = inputs[start:start + 4].clone().requires_grad_()
    p = probabilities[start:start + 4].clone().requires_grad_()
    g = gate_up[lo:hi].clone().requires_grad_()
    d = down[lo:hi].clone().requires_grad_()
    route = RoutingResult(indices[start:start + 4], p, None)
    dispatch = expert_dispatch(_permuted_reference, ep=4, ep_rank=placement.ep.rank,
                               ep_group=placement.ep.group, combine=_permuted_reference_combine,
                               placement=placement)
    actual = dispatch(x, route, g, d)
    expected_x, expected_p = inputs.clone().requires_grad_(), probabilities.clone().requires_grad_()
    expected_g, expected_d = gate_up.clone().requires_grad_(), down.clone().requires_grad_()
    expected = ref_combine(ref_expert_mlp(expected_x, RoutingResult(indices, expected_p, None),
                                         expected_g, expected_d), None)
    local = start + placement.tp.rank * 2
    assert actual.layout == "combined_local" and torch.equal(actual.rows, expected[local:local + 2])
    actual.rows.square().sum().backward()
    expected.square().sum().backward()
    for tensor, reference, region in ((x, expected_x, slice(start, start + 4)),
                                      (p, expected_p, slice(start, start + 4)),
                                      (g, expected_g, slice(lo, hi)), (d, expected_d, slice(lo, hi))):
        actual_gradient, expected_gradient = tensor.grad, reference.grad
        assert actual_gradient is not None and expected_gradient is not None
        assert torch.isfinite(actual_gradient).all() and torch.equal(actual_gradient, expected_gradient[region])


def _expert_pipeline_transfer(rank: int, rendezvous: str, checkpoint: str) -> None:
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=8,
                            timeout=timedelta(seconds=90))
    try:
        # Explicit native-shaped ownership: TP2 x PP2 x dense DP2; EP4 spans
        # each stage's TP/DP plane and ETP1 owns complete expert matrices.
        topology = {
            "tp": ((0, 1), (2, 3), (4, 5), (6, 7)),
            "dp": ((0, 2), (1, 3), (4, 6), (5, 7)),
            "pp": ((0, 4), (1, 5), (2, 6), (3, 7)),
            "ep": ((0, 1, 2, 3), (4, 5, 6, 7)),
        }
        axes: dict[str, Axis] = {}
        for name, groups in topology.items():
            for ranks in groups:
                group: Any = dist.new_group(ranks=list(ranks), backend="gloo", timeout=timedelta(seconds=90))
                if rank in ranks:
                    axes[name] = Axis(len(ranks), ranks.index(rank), group)
        engine_axes: dict[str, Axis] = {"tp": axes["tp"]}
        for name, groups in {
            "dp": ((0, 4), (1, 5), (2, 6), (3, 7)),
            "pp": ((0, 2), (1, 3), (4, 6), (5, 7)),
            "ep": ((0, 1, 4, 5), (2, 3, 6, 7)),
        }.items():
            for ranks in groups:
                group = dist.new_group(ranks=list(ranks), backend="gloo", timeout=timedelta(seconds=90))
                if rank in ranks:
                    engine_axes[name] = Axis(len(ranks), ranks.index(rank), group)
        placement = replace(trivial_placement(), tp=axes["tp"], pp=axes["pp"], dp=axes["dp"],
                            ep=axes["ep"], sp=True)
        model = _expert_pipeline_model()
        inputs = text_inputs(model, device="cpu")
        captured = capture(model, inputs.args, inputs.kwargs, dynamic_shapes=inputs.dynamic_shapes)
        metadata = prepare_metadata(model, captured)
        preparation = ModelPreparation(metadata, tensor_plan_facts(model, metadata.inventory),
                                       WeightMap({name: name for name in metadata.inventory}))
        stage = partition(captured, ((0, 1), (1, 2))).stages[axes["pp"].rank]
        prepared = materialize_stage(stage, preparation, replace(trivial_placement(), pp=axes["pp"]),
                                     device="cpu", checkpoint=checkpoint, op_table=OpTable(mode="reference"))
        # Explicit byte-view fixture, as in the single-stage expert exchange
        # test below. It never admits an EP model using reference/abstract OPs.
        # The production combine twin-class refusal remains intact.
        for path, component in prepared.module.named_modules():
            if isinstance(component, MoE):
                component.narrow_held(placement, site=path)
        specs = preparation.sharding.plan(placement)
        held = dict(prepared.module.named_parameters(remove_duplicate=False))
        bindings = tuple(binding for binding in prepared.bindings if binding.local_name in held)
        with torch.no_grad():
            for binding in bindings:
                tensor = held[binding.local_name]
                tensor.data = specs[binding.canonical_name].slice(tensor.detach()).clone()
        prepared = replace(prepared, placement=placement, bindings=bindings,
                           specs={binding.canonical_name: specs[binding.canonical_name] for binding in bindings})
        prepared.load(checkpoint)
        port = CanonicalTransfer(prepared)
        full = load_file(checkpoint, device="cpu")
        fallback = plan_wire_transfer(4, 4, TransferCapabilities(True, True))
        assert fallback.layout == "full"
        destination = trivial_placement(side="engine")
        for update in (0, 1):
            if update:
                with prepared.storage_update():
                    with torch.no_grad():
                        for tensor in port.live_tensors().values():
                            tensor.add_(1)
            emitted = dict(pipeline_gathered_weights(_PortHost(port), dst=destination, device="cpu"))
            assert emitted.keys() == full.keys()
            assert all(torch.equal(value, full[name] + update) for name, value in emitted.items())
            # Engine DP-major/PP-minor/TP-minor packing differs from the trainer
            # packing above. Full streams retain every expert; LocalSpec alone
            # projects each native-shaped engine holder's physical shard.
            engine_pp = engine_axes["pp"].rank
            engine = replace(placement, side="engine", sp=False,
                             tp=engine_axes["tp"], pp=engine_axes["pp"],
                             dp=engine_axes["dp"], ep=engine_axes["ep"])
            specs = preparation.sharding.plan(engine)
            held = partition(captured, ((0, 1), (1, 2))).stages[engine_pp].plan.tensors
            names = {binding.canonical_name for binding in held if specs[binding.canonical_name].ep_local}
            assert names
            for name in names:
                assert torch.equal(specs[name].slice(emitted[name]), specs[name].slice(full[name] + update))
        _expert_forward_backward(placement)
    finally:
        dist.destroy_process_group()


def test_ep_full_fallback_pipeline_schedule_with_real_tp_pp_dp_collectives(tmp_path: Path):
    """Actual CPU transfer schedule/bytes; no model execution or native GPU admission."""
    model = _expert_pipeline_model()
    inputs = text_inputs(model, device="cpu")
    captured = capture(model, inputs.args, inputs.kwargs, dynamic_shapes=inputs.dynamic_shapes)
    metadata = prepare_metadata(model, captured)
    full = {name: torch.full(spec.shape, index / 16, dtype=torch_dtype(spec.dtype), device="cpu")
            for index, (name, spec) in enumerate(metadata.inventory.items())}
    checkpoint = tmp_path / "expert-pipeline.safetensors"
    save_file(full, str(checkpoint))
    spawn(_expert_pipeline_transfer, args=(str(tmp_path / "gloo"), str(checkpoint)), nprocs=8, join=True)


def test_canonical_public_stream_metadata_preserves_ties_frozen_weights_and_destination_slices(tmp_path: Path, monkeypatch):
    _, preparation, stages, checkpoint, _ = _fixture(tmp_path, ((0, 2),))
    (prepared,) = _materialize(stages, preparation, checkpoint)
    prepared.module.get_parameter("lexicon.weight").requires_grad_(False)
    port = CanonicalTransfer(prepared)
    host = _PortHost(port)
    wrapped = SimpleNamespace(module=SimpleNamespace(module=host))
    full = port.live_tensors()
    assert port.live_tensors()["lexicon.weight"] is prepared.module.get_parameter("readout.weight")
    axis = Axis(2, 0, object())
    for rank in range(2):
        destination = replace(trivial_placement(side="engine"), tp=replace(axis, rank=rank), etp=replace(axis, rank=rank))
        specs = port.destination_specs(destination)
        plan = port.transfer_plan(dst=destination)
        assert all(entry.action == "slice_local" and entry.destination == specs[entry.canonical_name]
                   for entry in plan.tensors)
        rows = list(api.weights(wrapped, dst=destination))
        metadata = list(api.weights_metadata(wrapped, dst=destination))
        assert [name for name, _ in rows] == [name for name, _, _ in metadata]
        assert "lexicon.weight" in dict(rows) and "readout.weight" not in dict(rows)
        assert "offset" in dict(rows) and "constant" not in dict(rows)
        for (name, value), (_, dtype, shape) in zip(rows, metadata, strict=True):
            assert torch.equal(value, specs[name].slice(full[name]))
            assert value.dtype == torch_dtype(specs[name].dtype) and shape == list(value.shape)
            assert dtype == str(value.dtype).removeprefix("torch.")
    with pytest.raises(ShardError, match="synchronization owner's update transaction"):
        api.load(wrapped, (), layout="full")
    calls = []

    def owner_load(weights, *, strict, layout):
        calls.append((tuple(weights), strict, layout))
        return 7

    port.load_handler = owner_load
    assert api.load(wrapped, (), strict=False, layout="full") == 7 and calls == [((), False, "full")]

    # Metadata-only OP placement provides actual stored shards, not native
    # execution. A full-provider hook isolates the existing reshard arithmetic.
    sharded = materialize_stage(stages[0], preparation,
                                replace(trivial_placement(), tp=axis, etp=axis), device="cpu",
                                checkpoint=checkpoint, op_table=AbstractOpTable())
    sharded_port = CanonicalTransfer(sharded)
    matched = sharded_port.transfer_plan(dst=replace(sharded.placement, side="engine"))
    assert any(entry.action == "reuse_local" for entry in matched.tensors)
    recut = sharded_port.transfer_plan(dst=trivial_placement(side="engine"))
    assert any(entry.action == "gather_tensor_axis" for entry in recut.tensors)
    rebuilt = dict(sharded_port.stream_weights(dst=trivial_placement(side="engine"),
                                               full_provider=lambda name, tensor, spec: full[name]))
    assert rebuilt.keys() == full.keys()
    assert all(torch.equal(rebuilt[name], value) for name, value in full.items())
    # An external full provider remains independent of unrelated native groups.
    no_group = replace(sharded.placement, tp=replace(axis, group=None), etp=replace(axis, group=None))
    external = CanonicalTransfer(replace(sharded, placement=no_group))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    supplied = []

    def provider(name, tensor, spec):
        supplied.append(name)
        return full[name]

    external_rows = dict(external.stream_weights(dst=trivial_placement(side="engine"), full_provider=provider))
    assert supplied and all(torch.equal(external_rows[name], value) for name, value in full.items())


def test_pp_metadata_uses_one_parameter_and_buffer_owner_before_opening_a_stream(tmp_path: Path):
    _, preparation, stages, checkpoint, _ = _fixture(tmp_path)
    prepared = _materialize(stages, preparation, checkpoint)
    ports = tuple(CanonicalTransfer(stage) for stage in prepared)
    destination = trivial_placement(side="engine")
    metadata = [list(port.weight_metadata(dst=destination)) for port in ports]
    names = [[name for name, _, _ in rows] for rows in metadata]
    assert "lexicon.weight" in names[0] and "lexicon.weight" not in names[1]
    assert "offset" in names[0] and "offset" not in names[1]
    assert "lexicon.weight" in ports[1].live_tensors()  # A held alias is still a required receiver.
    assert set(names[0]).isdisjoint(names[1])
    whole = [list(port.whole_model_metadata()) for port in ports]
    expected = [*metadata[0], *metadata[1]]
    assert whole == [expected, expected]
    assert [name for name, _, _ in expected].count("lexicon.weight") == 1
    assert [name for name, _, _ in expected].count("offset") == 1
    for port in ports:
        with pytest.raises(ShardError, match="installed Phase 6 replica synchronization"):
            list(port.stream_weights(dst=destination))


def test_expert_exchange_uses_declared_identity_at_arbitrary_paths(tmp_path: Path, monkeypatch):
    import torch.distributed as dist

    model = Model()
    model.units[0].ffn = MoE(hidden=16, num_experts=4, top_k=2, intermediate=32)
    inputs = text_inputs(model, device="cpu")
    captured = capture(model, inputs.args, inputs.kwargs, dynamic_shapes=inputs.dynamic_shapes)
    metadata = prepare_metadata(model, captured)
    preparation = ModelPreparation(metadata, tensor_plan_facts(model, metadata.inventory),
                                   WeightMap({name: name for name in metadata.inventory}))
    full = {name: torch.full(spec.shape, index / 16, dtype=torch_dtype(spec.dtype))
            for index, (name, spec) in enumerate(metadata.inventory.items())}
    checkpoint = tmp_path / "experts.safetensors"
    save_file(full, str(checkpoint))
    (stage,) = partition(captured, ((0, 2),)).stages
    prepared = materialize_stage(stage, preparation, trivial_placement(), device="cpu", checkpoint=checkpoint,
                                 op_table=OpTable(mode="reference"))
    ep = Axis(2, 1, object())
    placement = replace(trivial_placement(), ep=ep, dp=ep)
    specs = preparation.sharding.plan(placement)
    # An explicit byte-view fixture narrows checkpoint-loaded storage to an EP
    # holder set. It never executes or admits a model with fake qualified OPs.
    experts_tree = prepared.module.get_submodule("units.0.ffn.experts")
    experts_tree._modules = {name: child for name, child in experts_tree._modules.items() if int(name) >= 2}
    held_names = set(dict(prepared.module.named_parameters(remove_duplicate=False)))
    prepared = replace(prepared, placement=placement,
                       specs={name: spec for name, spec in specs.items() if spec.ep_local},
                       bindings=tuple(binding for binding in prepared.bindings if binding.local_name in held_names))
    port = CanonicalTransfer(prepared)
    fallback = plan_wire_transfer(2, 1, TransferCapabilities(True, True))
    assert fallback.strategy == "logical_full_fallback" and fallback.layout == "full"
    assert "expert-shard routing" in fallback.reason
    with pytest.raises(ValueError, match="uniform collective schedule"):
        plan_wire_transfer(2, 1, TransferCapabilities(True, False))
    with pytest.raises(ValueError, match="uniform collective schedule"):
        plan_wire_transfer(1, 1, TransferCapabilities(False, False))
    transfer = port.transfer_plan(dst=trivial_placement(side="engine"))
    assert all(entry.action == "gather_expert_axis" for entry in transfer.tensors
               if entry.source.expert_id is not None)
    experts = [record.canonical_name for record in port.ownership
               if preparation.sharding.tensor_metadata[record.canonical_name].expert_id is not None]
    calls = []

    def broadcast(value, src, *, group):
        name = experts[len(calls)]
        facts = preparation.sharding.tensor_metadata[name]
        assert facts.expert_id is not None
        assert src == facts.expert_id // 2 and group is ep.group
        if src == ep.rank:
            assert torch.equal(value, full[name])
        else:
            value.copy_(full[name])
        calls.append(name)

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 1)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: [0, 1])
    monkeypatch.setattr(dist, "broadcast", broadcast)
    rows = dict(port.stream_weights(dst=trivial_placement(side="engine")))
    assert calls == experts and rows.keys() == full.keys()
    assert all(torch.equal(rows[name], value) for name, value in full.items())
