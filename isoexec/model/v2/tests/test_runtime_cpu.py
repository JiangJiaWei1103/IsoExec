"""Runtime admission and layout lowering with explicit CPU evidence boundaries."""

from collections.abc import Callable
from dataclasses import replace
from copy import copy
from pathlib import Path
from typing import cast
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

from isoexec.nn import Attention, DecoderBlock, MLP, RMSNorm
from isoexec.model.v2.capture import capture
from isoexec.nn.head import LMHead
from isoexec.model.v2.metadata import prepare_metadata
from isoexec.model.v2.partition import StageModule, partition
from isoexec.model.v2.prepare import ModelPreparation, materialize_stage
from isoexec.model.v2.runtime import RuntimeStage
from isoexec.model.v2.analysis import analyze_stage
from isoexec.model.v2.lowering import rewrite_stage
from isoexec.model.v2.dataflow import annotate_dataflow
from isoexec.model.v2.sharding import tensor_plan_facts
from isoexec.model.v2.tests.test_capture_cpu import Block, example_inputs
from isoexec.model.v2.tests.test_prepare_cpu import _fixture, _materialize, _run
from isoexec.model.v2.tests.test_values_cpu import ShapeModel
from isoexec.model.v2.text import text_inputs, text_roots
from isoexec.model.v2.weights import WeightMap
from isoexec.ops.abstract import AbstractOpTable
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import Axis, ShardError, col, replicated, torch_dtype
from isoexec.schema.token_layout import TokenLayoutContract, TokenLayoutEffect


def test_refresh_view_counts_supported_execution_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    original = StageModule._refresh_view
    refreshes = 0

    def counted(module: StageModule, program: torch.fx.GraphModule) -> torch.fx.GraphModule:
        nonlocal refreshes
        refreshes += 1
        return original(module, program)

    def measure(call: Callable[[], object]) -> int:
        nonlocal refreshes
        refreshes = 0
        call()
        return refreshes

    monkeypatch.setattr(StageModule, "_refresh_view", counted)
    _, preparation, stages, checkpoint, _ = _fixture(tmp_path, ((0, 2),))
    (prepared,) = _materialize(stages, preparation, checkpoint)
    runtime = RuntimeStage(prepared).admit()
    ids, seq = example_inputs()
    roots = {"input_ids": ids, "seq": seq}

    def body_and_head() -> None:
        with runtime.admitted_execution():
            runtime.compute_logits(*runtime.forward_body(roots))

    def final_run() -> None:
        with runtime.admitted_execution():
            runtime.run(roots)

    assert measure(body_and_head) == 2
    assert measure(final_run) == 0

    _, preparation, stages, checkpoint, _ = _fixture(tmp_path, ((0, 1), (1, 2)))
    first, _ = _materialize(stages, preparation, checkpoint)
    nonfinal = RuntimeStage(first).admit()

    def nonfinal_run() -> None:
        with nonfinal.admitted_execution():
            nonfinal.run(roots)

    assert measure(nonfinal_run) == 0


def test_runtime_admission_preserves_stage_dataflow_and_blocks_invalid_storage(tmp_path: Path):
    _, preparation, stages, checkpoint, _ = _fixture(tmp_path, ((0, 2),))
    (prepared,) = _materialize(stages, preparation, checkpoint)
    runtime = RuntimeStage(prepared)
    ids, seq = example_inputs()
    roots = {"input_ids": ids, "seq": seq}
    with pytest.raises(ShardError, match="not been admitted"):
        runtime.run(roots)
    runtime.admit()
    expected = _run((prepared,))
    assert torch.equal(runtime.run(roots), expected)
    assert torch.equal(runtime.compute_logits(*runtime.forward_body(roots)), expected)
    ids32 = ids.to(torch.int32)
    assert torch.equal(runtime.run({"input_ids": ids32, "seq": replace(seq, input_ids=ids32)}), expected)

    # Re-admission cannot endorse a changed local shape/dtype or a broken tie.
    head = prepared.module.get_submodule("readout")
    assert isinstance(head, LMHead)
    original = head.weight
    head.weight = nn.Parameter(original.detach().clone())
    with pytest.raises(ShardError, match="no longer share"):
        runtime.revalidate()
    head.weight = original
    original_dtype = original.dtype
    original.data = original.data.float()
    with pytest.raises(ShardError, match="shape/dtype plan"):
        runtime.revalidate()
    original.data = original.data.to(original_dtype)
    prepared.load(checkpoint)
    runtime.revalidate()
    assert torch.equal(runtime.run(roots), expected)
    prepared.load(checkpoint)
    with pytest.raises(ShardError, match="stale"):
        runtime.run(roots)
    runtime.revalidate()
    sibling = RuntimeStage(prepared).admit()
    with runtime.storage_update():
        with pytest.raises(ShardError, match="stale"):
            sibling.run(roots)
        original.data = original.data.clone()
    assert torch.equal(runtime.run(roots), expected)
    with pytest.raises(ShardError, match="stale"):
        sibling.run(roots)
    sibling.revalidate()
    with pytest.raises(RuntimeError, match="partial native update"):
        with runtime.storage_update():
            original.data.add_(0.25)
            raise RuntimeError("partial native update")
    assert prepared.receipt is None
    for view in (runtime, sibling):
        with pytest.raises(ShardError, match="admitted|stale"):
            view.run(roots)
    prepared.load(checkpoint)
    runtime.revalidate()
    original.requires_grad_(False)
    with pytest.raises(ShardError, match="trainability changed"):
        runtime.require_admission()
    with pytest.raises(ShardError, match="trainability changed"):
        runtime.revalidate()
    original.requires_grad_(True)
    runtime.revalidate()
    owner_buffer = prepared.module.get_buffer("offset")
    prepared.module.offset = owner_buffer.clone()
    with pytest.raises(ShardError, match="offset.*does not match"):
        runtime.revalidate()
    prepared.module.offset = owner_buffer
    runtime.revalidate()
    runtime.module.offset = owner_buffer.clone()
    with pytest.raises(ShardError, match="offset.*does not match"):
        runtime.require_admission()
    runtime.module.offset = owner_buffer
    owner_module = prepared.module.get_submodule("finish")
    replacement_module = copy(owner_module)
    prepared.module.set_submodule("finish", replacement_module)
    with pytest.raises(ShardError, match="finish.*does not match"):
        runtime.revalidate()
    prepared.module.set_submodule("finish", owner_module)
    runtime.revalidate()
    root = _sp_stage(tmp_path, LayoutModel(shape_data=False), trivial_placement(), OpTable(mode="reference"))
    root_runtime = RuntimeStage(root).admit()
    owner_parameter = root.module.get_parameter("bias")
    root.module.bias = nn.Parameter(owner_parameter.detach().clone())
    with pytest.raises(ShardError, match="bias.*does not match"):
        root_runtime.revalidate()
    root.module.bias = owner_parameter
    root_runtime.revalidate()
    root_runtime.module.bias = nn.Parameter(owner_parameter.detach().clone())
    with pytest.raises(ShardError, match="bias.*does not match"):
        root_runtime.require_admission()
    root_runtime.module.bias = owner_parameter
    runtime.module.eval()
    with pytest.raises(ShardError, match="training mode changed"):
        runtime.revalidate()


def test_admitted_execution_exits_after_return_entry_failure_and_exception(tmp_path: Path):
    _, preparation, stages, checkpoint, _ = _fixture(tmp_path, ((0, 2),))
    (prepared,) = _materialize(stages, preparation, checkpoint)
    runtime = RuntimeStage(prepared).admit()
    ids, seq = example_inputs()
    roots = {"input_ids": ids, "seq": seq}
    expected = _run((prepared,))

    def execute() -> None:
        assert torch.equal(runtime.compute_logits(*runtime.forward_body(roots)), expected)

    with runtime.admitted_execution():
        execute()

    prepared.load(checkpoint)
    with pytest.raises(ShardError, match="stale"):
        with runtime.admitted_execution():
            execute()

    runtime.revalidate()
    with pytest.raises(RuntimeError, match="runner failed"):
        with runtime.admitted_execution():
            execute()
            raise RuntimeError("runner failed")

    with runtime.admitted_execution():
        execute()


def test_revalidate_revokes_grant_without_ending_execution_scope(tmp_path: Path):
    _, preparation, stages, checkpoint, _ = _fixture(tmp_path, ((0, 2),))
    (prepared,) = _materialize(stages, preparation, checkpoint)
    runtime = RuntimeStage(prepared).admit()

    with runtime.admitted_execution():
        runtime.revalidate()
        with pytest.raises(ShardError, match="execution scope is already active"):
            with runtime.admitted_execution():
                pytest.fail("nested execution scope entered after grant revocation")


class LayoutModel(ShapeModel):
    def __init__(self, *, sharded_bias=False, mix_tokens=False, shape_data=True):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16, device="meta"))
        self.sharded_bias, self.mix_tokens = sharded_bias, mix_tokens
        self.shape_data = shape_data

    def tensor_axes(self):
        return {"bias": col() if self.sharded_bias else replicated()}

    def forward(self, input_ids, seq, *, factor=1.0):
        hidden = self.lexicon(input_ids)
        count = hidden.shape[0] // 2 + 1 if self.shape_data else 1
        for block in self.units:
            hidden = block(hidden, seq)
            view = hidden.view(hidden.shape[0], 2, 8)
            view += 0.25
            hidden = view.reshape_as(hidden) + count + self.bias
            if self.mix_tokens:
                hidden = hidden.roll(1, 0)
        return self.readout(self.finish(hidden) * factor)


def _sp_stage(tmp_path: Path, model: LayoutModel, placement=None, op_table: OpTable | None = None, *, dynamic=True):
    examples = text_inputs(model, device="cpu")
    captured = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes if dynamic else None,
                       root_layouts=examples.root_layouts)
    annotate_dataflow(captured.program)
    metadata = prepare_metadata(model, captured)
    plans = tensor_plan_facts(model, metadata.inventory)
    preparation = ModelPreparation(metadata, plans, WeightMap({name: name for name in metadata.inventory}))
    checkpoint = tmp_path / "layout.safetensors"
    save_file({name: torch.zeros(spec.shape, dtype=torch_dtype(spec.dtype))
               for name, spec in metadata.inventory.items()}, str(checkpoint))
    (stage,) = partition(captured, ((0, 4),))
    axis = Axis(2, 0, object())
    placement = replace(trivial_placement(), tp=axis, etp=axis, sp=True) if placement is None else placement
    return materialize_stage(stage, preparation, placement,
                             device="cpu", checkpoint=checkpoint,
                             op_table=AbstractOpTable() if op_table is None else op_table)


def test_sp_lowering_preserves_global_scalar_metadata_and_refuses_unowned_semantics(tmp_path: Path, monkeypatch):
    prepared = _sp_stage(tmp_path, LayoutModel())
    before = (str(prepared.module.graph), tuple((name, id(value), value.data_ptr())
                                               for name, value in prepared.module.named_parameters()))
    plan = analyze_stage(prepared)
    assert plan == analyze_stage(prepared)
    assert before == (str(prepared.module.graph), tuple((name, id(value), value.data_ptr())
                                                       for name, value in prepared.module.named_parameters()))
    # Rewriting consumes the frozen decisions; it must not consult declarations.
    with monkeypatch.context() as context:
        context.setattr(prepared.module.get_submodule("finish"), "NATIVE_LAYOUT", "unknown")
        rewrite_stage(prepared, plan)
        with pytest.raises(ShardError, match="unknown token layout declaration"):
            analyze_stage(prepared)
    with monkeypatch.context() as context:
        context.setattr(prepared.module.get_submodule("finish"), "NATIVE_LAYOUT",
                        TokenLayoutContract(TokenLayoutEffect.PRESERVE, token_axis=1))
        with pytest.raises(ShardError, match="token axis 1"):
            analyze_stage(prepared)
    runtime = RuntimeStage(prepared)
    assert "bias" in runtime.tp_gradient_parameters
    from isoexec.model.v2.lowering import _MetadataValue

    queries = [module for module in runtime.module.modules() if isinstance(module, _MetadataValue)]
    assert queries
    for tokens in (1, 8):
        ids, seq = example_inputs(tokens)
        seq.max_kv = seq.max_q
        roots = text_roots(ids, seq)
        values = {query(*(roots[name] for name in query.names)) for query in queries}
        assert tokens in values and tokens // 2 + 1 in values
    # This is layout/metadata evidence. Abstract bindings never execute as a
    # substitute for native TP/SP collectives or their numerical qualification.
    with pytest.raises(ShardError, match="metadata-only OP"):
        runtime.admit()
    with pytest.raises(ShardError, match="sharded parameter"):
        RuntimeStage(_sp_stage(tmp_path, LayoutModel(sharded_bias=True)))
    with pytest.raises(ShardError, match="no admitted native token-layout rule"):
        RuntimeStage(_sp_stage(tmp_path, LayoutModel(mix_tokens=True)))

    cp = replace(trivial_placement(), cp=Axis(2, 0, object()))
    RuntimeStage(_sp_stage(tmp_path, LayoutModel(shape_data=False), cp))
    with pytest.raises(ShardError, match="CP token shape used as numerical data"):
        RuntimeStage(_sp_stage(tmp_path, LayoutModel(), cp))
    with pytest.raises(ShardError, match="token-layout rule"):
        RuntimeStage(_sp_stage(tmp_path, LayoutModel(shape_data=False, mix_tokens=True), cp))

    class BroadcastAxisModel(LayoutModel):
        def forward(self, input_ids, seq, *, factor=1.0):
            hidden = self.lexicon(input_ids)
            for block in self.units:
                hidden = block(hidden, seq)
            extra = torch.zeros((1, hidden.shape[0], 16), dtype=hidden.dtype, device=hidden.device)
            return self.readout(self.finish(hidden + extra))

    with pytest.raises(ShardError, match="pointwise broadcasting|native token dimension"):
        RuntimeStage(_sp_stage(tmp_path, BroadcastAxisModel(shape_data=False)))


class ContextRootModel(nn.Module):
    def __init__(self, operation: str):
        super().__init__()
        from isoexec.nn import Embedding

        self.operation = operation
        self.embed = Embedding(vocab=32, hidden=16)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.head = LMHead(vocab=32, hidden=16, tied_to=self.embed.weight)

    def forward(self, input_ids, seq):
        if self.operation == 'root_roll':
            input_ids = input_ids.roll(1, 0)
        if self.operation == 'plus':
            input_ids = input_ids + 1
        hidden = self.embed(input_ids)
        if self.operation == 'hidden_roll':
            hidden = hidden.roll(1, 0)
        if self.operation == 'global_metadata':
            hidden = hidden + seq.cu_seqlens.roll(1, 0).sum()
        for block in self.blocks:
            hidden = block(hidden, seq)
        return self.head(hidden)


def _context_root(tmp_path: Path, operation: str, cp: int, rank: int = 0, *, declared: bool = True):
    model = ContextRootModel(operation)
    examples = text_inputs(model, device='cpu', max_tokens=16)
    captured = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes,
                       root_layouts=examples.root_layouts if declared else ())
    metadata = prepare_metadata(model, captured)
    preparation = ModelPreparation(metadata, tensor_plan_facts(model, metadata.inventory),
                                   WeightMap({name: name for name in metadata.inventory}))
    generator = torch.Generator().manual_seed(217)
    checkpoint = tmp_path / 'cp-root.safetensors'
    save_file({name: (torch.randn(spec.shape, generator=generator) * .07).to(torch_dtype(spec.dtype))
               for name, spec in metadata.inventory.items()}, str(checkpoint))
    (stage,) = partition(captured, ((0, 2),))
    placement = replace(trivial_placement(), cp=Axis(cp, rank, object()) if cp > 1 else Axis(1, 0))
    prepared = materialize_stage(stage, preparation, placement, device='cpu', checkpoint=checkpoint,
                                 op_table=OpTable(mode='reference'))
    return prepared, captured


@pytest.mark.parametrize('operation', ['plus', 'global_metadata'])
def test_cp_local_token_roots_preserve_pointwise_work_and_leave_global_metadata_global(tmp_path: Path, operation: str):
    from isoexec.ops.collectives.cp_gather import build_layout
    from isoexec.schema import make_sequence_context
    from isoexec.model.v2.values import root_source

    ids = torch.arange(1, 9, dtype=torch.int64)
    cu = torch.tensor([0, 8], dtype=torch.int32)
    def roots(local_ids, positions):
        seq = make_sequence_context(positions, cu.clone(), max_q=8, max_kv=8, input_ids=local_ids,
                                    cu_seqlens_cpu=cu.clone())
        return text_roots(local_ids, seq)
    baseline, _ = _context_root(tmp_path, operation, 1)
    expected = RuntimeStage(baseline).admit().run(roots(ids, torch.arange(8)))
    actual = torch.empty_like(expected)
    for rank in (0, 1):
        prepared, captured = _context_root(tmp_path, operation, 2, rank)
        runtime = RuntimeStage(prepared).admit()
        layout = build_layout([0, 8], 2, rank, 'cpu')
        actual[layout.mine] = runtime.run(roots(ids[layout.mine], layout.positions))
        source_nodes = {root_source(node): node for node in captured.program.graph.nodes if root_source(node) is not None}
        alias = next(node for source, node in source_nodes.items() if source is not None and source.path == (('attr', 'input_ids'),))
        assert alias.meta['isoexec_context_token_axis'] == 0
        assert not alias.meta['isoexec_sequence_stream']  # CP locality does not TP-scatter integer IDs.
        if operation == 'global_metadata':
            global_roll = next(node for node in captured.program.graph.nodes if node.target is torch.ops.aten.roll.default)
            assert global_roll.meta['isoexec_context_token_axis'] is None
    assert torch.isfinite(actual).all() and torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_cp_root_token_mixing_refuses_before_execution_and_cp1_preserves_original_roll(tmp_path: Path):
    from isoexec.schema import make_sequence_context

    ids = torch.arange(1, 9, dtype=torch.int64)
    def roots(value):
        seq = make_sequence_context(torch.arange(8), torch.tensor([0, 8], dtype=torch.int32),
                                    max_q=8, max_kv=8, input_ids=value, cu_seqlens_cpu=torch.tensor([0, 8], dtype=torch.int32))
        return text_roots(value, seq)
    rolled, _ = _context_root(tmp_path, 'root_roll', 1)
    plain, _ = _context_root(tmp_path, 'plain', 1)
    actual = RuntimeStage(rolled).admit().run(roots(ids))
    expected = RuntimeStage(plain).admit().run(roots(ids.roll(1)))
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert not torch.equal(actual, RuntimeStage(plain).admit().run(roots(ids)))
    for operation in ('root_roll', 'hidden_roll'):
        for rank in (0, 1):
            prepared, _ = _context_root(tmp_path, operation, 2, rank)
            with pytest.raises(ShardError, match='token-layout rule'):
                RuntimeStage(prepared)
    undeclared, _ = _context_root(tmp_path, 'plus', 2, declared=False)
    with pytest.raises(ShardError, match='CP root tensor ownership.*CaptureInputs.root_layouts'):
        RuntimeStage(undeclared)


def test_engine_sp_head_gather_uses_rewritten_node_ownership(tmp_path: Path) -> None:
    class HeadNormModel(LayoutModel):
        def forward(self, input_ids, seq, *, factor=1.0):
            hidden = self.lexicon(input_ids)
            for block in self.units:
                hidden = block(hidden, seq)
            return self.readout(self.finish(hidden))
    axis = Axis(2, 0, object())
    placement = replace(trivial_placement(side='engine'), tp=axis, etp=axis, sp=True)
    runtime = RuntimeStage(_sp_stage(tmp_path, HeadNormModel(shape_data=False), placement, AbstractOpTable()))
    assert runtime.module.head_inputs
    # Native validation nodes are renamed from _checked_output to _native_output.
    # The split body's actual output names must retain their sharded ownership.
    assert any(name.startswith('_native_output') for name in runtime.module.head_inputs)
    assert all(runtime._stream[name] for name in runtime.module.head_inputs)
    local = torch.arange(32, dtype=torch.float32).reshape(2, 16)
    events = []
    def gather(value):
        events.append('gather')
        return torch.cat((value, value + 32), dim=0)
    # A routing-only collaborator: no native admission, kernel, or distributed
    # numerical support is claimed. Exercise the actual forward_body decision.
    probe = SimpleNamespace(require_admission=lambda: events.append('guard'),
                            plan=runtime.plan,
                            _arguments=lambda *_args: (),
                            module=SimpleNamespace(head_inputs=runtime.module.head_inputs,
                                                   forward_body=lambda: (local,)),
                            prepared=runtime.prepared, _stream=runtime._stream, _gather=gather,
                            _sequence_layout=runtime._sequence_layout)
    result = RuntimeStage.forward_body(cast(RuntimeStage, probe), {})
    assert events == ['guard', 'gather'] and result[0].shape == (4, 16)
    assert torch.equal(result[0], torch.cat((local, local + 32)))


class NormPipelineModel(nn.Module):
    def __init__(self):
        super().__init__()
        from isoexec.nn import Embedding

        self.embed = Embedding(vocab=32, hidden=16)
        self.layers = nn.ModuleList([RMSNorm(hidden=16), RMSNorm(hidden=16)])
        self.head = LMHead(vocab=32, hidden=16)

    def forward(self, input_ids, seq):
        hidden = self.embed(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return self.head(hidden)


def _norm_pipeline(tmp_path: Path, placement, table: OpTable | AbstractOpTable):
    model = NormPipelineModel()
    examples = text_inputs(model, device='cpu', max_tokens=16)
    captured = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes,
                       root_layouts=examples.root_layouts)
    metadata = prepare_metadata(model, captured)
    preparation = ModelPreparation(metadata, tensor_plan_facts(model, metadata.inventory),
                                   WeightMap({name: name for name in metadata.inventory}))
    generator = torch.Generator().manual_seed(227)
    checkpoint = tmp_path / 'norm-pipeline.safetensors'
    save_file({name: (torch.randn(spec.shape, generator=generator) * .07).to(torch_dtype(spec.dtype))
               for name, spec in metadata.inventory.items()}, str(checkpoint))
    stage = partition(captured, ((0, 1), (1, 2)))[0]
    return materialize_stage(stage, preparation, placement, device='cpu', checkpoint=checkpoint, op_table=table)


def test_pp_sp_boundary_layout_resolves_logical_names_and_refuses_missing_required_metadata(tmp_path: Path):
    axis = Axis(2, 0, object())
    for side in ('trainer', 'engine'):
        placement = replace(trivial_placement(side=side), tp=axis, etp=axis, pp=Axis(2, 0, object()), sp=True)
        runtime = RuntimeStage(_norm_pipeline(tmp_path, placement, AbstractOpTable()))
        (value,) = runtime.activation_outputs
        assert value.name.startswith('_checked_output')
        actual = runtime._lowered_names[value.name]
        assert actual.startswith('_native_output') and runtime._stream[actual]
        assert runtime.activation_output_sequence_sharded == (side == 'trainer',)
        flag = runtime._stream.pop(actual)
        with pytest.raises(ShardError, match='required native token layout is missing'):
            _ = runtime.activation_output_sequence_sharded
        runtime._stream[actual] = flag

class GradientDomainModel(LayoutModel):
    def __init__(self, *, mixed_norm=False, mixed_functional=False, broadcast_norm=False, full_functional=False,
                 broadcast_shared_norm=False):
        super().__init__(shape_data=False)
        self.table = nn.Parameter(torch.zeros((32, 16), dtype=torch.bfloat16, device="meta"))
        self.offset_norm = RMSNorm(hidden=16)
        self.mixed_norm, self.mixed_functional = mixed_norm, mixed_functional
        self.broadcast_norm, self.full_functional = broadcast_norm, full_functional
        self.broadcast_shared_norm = broadcast_shared_norm

    def tensor_axes(self):
        return {**super().tensor_axes(), "table": replicated()}

    def forward(self, input_ids, seq, *, factor=1.0):
        hidden = self.lexicon(input_ids)
        if self.mixed_norm or self.broadcast_shared_norm:
            first = self.units[0]
            assert isinstance(first, Block)
            value = self.bias.unsqueeze(0)
            if self.mixed_norm:
                value = value.expand(input_ids.shape[0], 16)
            hidden = hidden + first.norm(value)
        if self.broadcast_norm:
            hidden = hidden + self.offset_norm(self.bias.unsqueeze(0))
        if self.mixed_functional or self.full_functional:
            hidden = hidden + F.embedding(input_ids, self.table)
        if self.mixed_functional:
            hidden = hidden + self.table.sum(0)
        for block in self.units:
            hidden = block(hidden, seq)
        return self.readout(self.finish(hidden) * factor)


def test_shared_parameters_refuse_mixed_gradient_domains_and_track_broadcast_norm(tmp_path: Path):
    class AliasedComponentModel(LayoutModel):
        def __init__(self):
            super().__init__(shape_data=False)
            self.units = nn.ModuleList([
                DecoderBlock(mixer=Attention(hidden=16, heads=4, kv_heads=2, head_dim=4, rope_theta=10000),
                             mlp=MLP(hidden=16, intermediate=32), hidden=16)
                for _ in range(4)
            ])
            first = cast(nn.ModuleList, self.units)[0]
            assert isinstance(first, DecoderBlock)
            self.bias = first.pre_attn_norm.weight

        def forward(self, input_ids, seq, *, factor=1.0):
            hidden = self.lexicon(input_ids)
            hidden += self.bias.unsqueeze(0).expand(input_ids.shape[0], 16)
            for block in cast(nn.ModuleList, self.units):
                hidden = block(hidden, seq)
            return self.readout(self.finish(hidden) * factor)

    # A single accumulated native gradient cannot be both complete (scatter
    # adjoint) and partial (SP norm), even across different authored use domains.
    with pytest.raises(ShardError, match="bias.*mixed partial and complete gradient paths"):
        RuntimeStage(_sp_stage(tmp_path, AliasedComponentModel()))
    with pytest.raises(ShardError, match="units.0.norm.weight.*mixed partial and complete gradient paths") as error:
        RuntimeStage(_sp_stage(tmp_path, GradientDomainModel(mixed_norm=True)))
    assert "at" in str(error.value) and "uses=" in str(error.value)
    with pytest.raises(ShardError, match="table.*mixed partial and complete gradient paths"):
        RuntimeStage(_sp_stage(tmp_path, GradientDomainModel(mixed_functional=True)))
    # A norm applied to a replicated broadcast vector receives partial gradient
    # from this rank's SP tokens. Replicated input alone does not mean full grad.
    broadcast = RuntimeStage(_sp_stage(tmp_path, GradientDomainModel(broadcast_norm=True)))
    assert {"bias", "offset_norm.weight"} <= broadcast.tp_gradient_parameters
    shared = RuntimeStage(_sp_stage(tmp_path, GradientDomainModel(broadcast_shared_norm=True)))
    assert "units.0.norm.weight" in shared.tp_gradient_parameters
    # Auto-scattering a replicated full-token lookup reconstructs its complete
    # gradient through the existing adjoint; another TP sum would duplicate it.
    complete = RuntimeStage(_sp_stage(tmp_path, GradientDomainModel(full_functional=True)))
    assert "table" not in complete.tp_gradient_parameters


def test_lifted_tensor_operands_retain_metadata_for_static_sp_scatter(tmp_path: Path):
    class StaticTensorModel(LayoutModel):
        def __init__(self):
            super().__init__(shape_data=False)
            self.bias = nn.Parameter(torch.zeros((4, 16), dtype=torch.bfloat16, device="meta"))
            self.constant = torch.zeros((4, 16), dtype=torch.bfloat16)

        def forward(self, input_ids, seq, *, factor=1.0):
            hidden = self.lexicon(input_ids) + self.bias + self.constant
            for block in self.units:
                hidden = block(hidden, seq)
            return self.readout(self.finish(hidden) * factor)

    prepared = _sp_stage(tmp_path, StaticTensorModel(), dynamic=False)
    attributes = {node.name: node for node in prepared.module.graph.nodes if node.op == "get_attr"}
    operands = {name for name, node in attributes.items() if tuple(node.meta["val"].shape) == (4, 16)}
    assert len(operands) == 2  # Parameter and lifted immutable tensor constant.
    plan = analyze_stage(prepared)
    assert operands <= {name for node in plan.nodes for name in node.scatter_inputs}
    runtime = RuntimeStage(prepared)
    assert "bias" not in runtime.tp_gradient_parameters  # Scatter adjoint owns the complete contribution.
    movements = [node for node in runtime.module.graph.nodes if node.op == "call_module"
                 and node.target == plan.scatter_name]
    assert operands <= {node.all_input_nodes[0].name for node in movements}
