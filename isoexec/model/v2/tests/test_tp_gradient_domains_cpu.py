"""TP ownership controls over real V2 programs and Gloo; no native CUDA proof."""

from dataclasses import replace
from datetime import timedelta
from math import prod
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import nn
from torch.multiprocessing.spawn import spawn
from safetensors.torch import save_file

from isoexec.core.bindings import BoundOp
from isoexec.model.v2.capture import capture
from isoexec.model.v2.metadata import prepare_metadata
from isoexec.model.v2.partition import partition
from isoexec.model.v2.prepare import ModelPreparation, materialize_stage
from isoexec.model.v2.runtime import RuntimeStage
from isoexec.model.v2.sharding import tensor_plan_facts
from isoexec.model.v2.text import text_inputs, text_roots
from isoexec.model.v2.weights import WeightMap
from isoexec.nn import Attention, Embedding, LMHead, RMSNorm
from isoexec.ops.abstract import AbstractOpTable
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import trivial_placement
from isoexec.schema import Axis, Placement, ShardError


class TPModel(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.embed = Embedding(vocab=32, hidden=4)
        self.blocks = nn.ModuleList([Attention(hidden=4, heads=2, kv_heads=2, head_dim=4,
                                               rope_theta=10000, out_gate=None) for _ in range(2)])
        self.head = LMHead(vocab=32, hidden=4)
        self.norm = RMSNorm(hidden=4, role="final")
        self.mode = mode
        if mode == "shared_partial":
            self.attention(1).q_norm = self.attention(0).q_norm
        if mode.startswith("complete_"):
            for name, parameter in self.attention(0).named_parameters():
                if name != "q_norm":
                    parameter.requires_grad_(False)

    def attention(self, index: int) -> Attention:
        return cast(Attention, self.blocks[index])

    def forward(self, input_ids: torch.Tensor, seq: Any) -> torch.Tensor:
        hidden = self.embed(input_ids)
        for index, block in enumerate(self.blocks):
            result = block(hidden, seq)
            hidden = hidden + result.detach() if self.mode.startswith("complete_") and index == 0 else result
        gamma = self.attention(0).q_norm
        assert gamma is not None
        if self.mode in ("bias", "complete_bias"):
            hidden = hidden + gamma
        elif self.mode in ("max_values", "complete_max_values"):
            hidden = hidden + torch.max(gamma, dim=0).values
        elif self.mode in ("sort_values", "complete_sort_values"):
            hidden = hidden + torch.sort(gamma, dim=0).values
        elif self.mode == "split_value":
            hidden = hidden + torch.split(gamma, [2, 2])[0].sum()
        elif self.mode == "sort_indices":
            hidden = hidden + torch.sort(gamma, dim=0).indices.to(hidden.dtype)
        elif self.mode == "sort_detached":
            hidden = hidden + torch.sort(gamma, dim=0).values.detach()
        elif self.mode == "norm_saved_stats":
            hidden = hidden + torch.ops.aten.native_layer_norm.default(gamma, [4], None, None, 1e-5)[1]
        elif self.mode == "unknown_tuple":
            hidden = hidden + torch.linalg.slogdet(torch.diag(gamma.float()))[1].to(hidden.dtype)
        elif self.mode == "component_input":
            hidden = hidden + self.norm(gamma)
        elif self.mode == "detach":
            hidden = hidden + gamma.view(1, 4).clone().detach()
        elif self.mode == "metadata":
            hidden = hidden + gamma.shape[0]
        elif self.mode == "ones_like":
            hidden = hidden + torch.ones_like(gamma)
        elif self.mode == "zeros_like":
            hidden = hidden + torch.zeros_like(gamma)
        elif self.mode == "full_like":
            hidden = hidden + torch.full_like(gamma, 0.25)
        elif self.mode == "bias_and_factory":
            hidden = hidden + gamma + torch.ones_like(gamma)
        return self.head(self.norm(hidden))


def _stages(folder: Path, mode: str, placement: Placement, pp: int, table: OpTable, *, training: bool = True):
    model = TPModel(mode).train(training)
    examples = text_inputs(model, device="cpu", max_tokens=16)
    cast(torch.Tensor, examples.args[0]).copy_(torch.tensor([1, 3, 17, 23]))
    captured = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes,
                       root_layouts=examples.root_layouts)
    metadata = prepare_metadata(model, captured)
    preparation = ModelPreparation(metadata, tensor_plan_facts(model, metadata.inventory),
                                   WeightMap({name: name for name in metadata.inventory}))
    checkpoint = folder / "weights.safetensors"
    save_file({name: ((torch.arange(prod(spec.shape)).reshape(spec.shape) % 17 - 8) / 64).bfloat16()
               for name, spec in metadata.inventory.items()}, str(checkpoint))
    spans = ((0, 2),) if pp == 1 else ((0, 1), (1, 2))
    stages = partition(captured, spans).stages
    return tuple(materialize_stage(stage, preparation, replace(placement, pp=Axis(pp, index)),
                                   device="cpu", checkpoint=checkpoint, op_table=table)
                 for index, stage in enumerate(stages)), examples


@pytest.mark.parametrize("pp", [1, 2])
@pytest.mark.parametrize("mode", ["bias", "component_input", "max_values", "sort_values", "split_value"])
def test_tp_without_sp_refuses_mixed_domains_on_every_pipeline_stage(tmp_path: Path, pp: int, mode: str) -> None:
    axis = Axis(2, 0, object())
    placement = replace(trivial_placement(), tp=axis, etp=axis, sp=False)
    stages, _ = _stages(tmp_path, mode, placement, pp, AbstractOpTable())
    for stage in stages:
        with pytest.raises(ShardError, match="blocks.0.q_norm.*mixed partial and complete gradient paths"):
            RuntimeStage(stage)


@pytest.mark.parametrize("mode", ["none", "metadata", "detach", "ones_like", "zeros_like", "full_like",
                                  "shared_partial", "sort_indices", "sort_detached", "norm_saved_stats"])
def test_tp_declarations_preserve_pure_sharing_and_nondifferentiable_reads(tmp_path: Path, mode: str) -> None:
    axis = Axis(2, 0, object())
    placement = replace(trivial_placement(), tp=axis, etp=axis, sp=False)
    (prepared,), _ = _stages(tmp_path, mode, placement, 1, AbstractOpTable())
    runtime = RuntimeStage(prepared)
    assert not runtime.sequence_sharded_parameters
    uses = prepared.module.plan.tp_gradient_contributions
    assert any(use.canonical == "blocks.0.q_norm" and use.partial for use in uses)
    assert all(use.partial for use in uses if use.canonical == "blocks.0.q_norm")
    assert any(use.canonical == "norm.weight" and not use.partial for use in uses)
    assert prepared.preparation.metadata.inventory["blocks.0.q_norm"].shard.reduce == "sum_over_tp"
    assert "blocks.0.q_norm" in runtime.tp_gradient_parameters


@pytest.mark.parametrize("sp", [False, True])
def test_detached_component_uses_the_resolved_functional_tp_policy(tmp_path: Path, sp: bool) -> None:
    axis = Axis(2, 0, object())
    (prepared,), _ = _stages(tmp_path, "complete_bias",
                             replace(trivial_placement(), tp=axis, etp=axis, sp=sp), 1, AbstractOpTable())
    runtime = RuntimeStage(prepared)
    # Without SP the bias sees every token. Under SP it sees local tokens and
    # needs SUM, independently of its detached component's old declaration.
    assert ("blocks.0.q_norm" in runtime.tp_gradient_parameters) is sp
    assert ("blocks.0.q_norm" in runtime.sequence_sharded_parameters) is sp
    assert prepared.preparation.metadata.inventory["blocks.0.q_norm"].shard.reduce == "sum_over_tp"
    uses = prepared.module.plan.tp_gradient_contributions
    assert any(use.canonical == "blocks.0.q_norm" for use in uses)
    assert all(not use.partial for use in uses if use.canonical == "blocks.0.q_norm")


def test_tp1_keeps_the_original_mixed_authored_program(tmp_path: Path) -> None:
    (prepared,), _ = _stages(tmp_path, "bias", trivial_placement(), 1, OpTable(mode="reference"))
    RuntimeStage(prepared).admit()


def test_unqualified_floating_auxiliary_refuses_only_native_trainer_tp(tmp_path: Path) -> None:
    axis = Axis(2, 0, object())
    (prepared,), _ = _stages(tmp_path, "unknown_tuple",
                             replace(trivial_placement(), tp=axis, etp=axis), 1, AbstractOpTable())
    with pytest.raises(ShardError, match="selected floating tuple/list output.*output-adjoint contract"):
        RuntimeStage(prepared)
    (single,), inputs = _stages(tmp_path, "unknown_tuple", trivial_placement(), 1, OpTable(mode="reference"))
    output = RuntimeStage(single).admit().run(text_roots(inputs.args[0], inputs.args[1]))
    output.sum().backward()
    assert single.module.get_parameter("blocks.0.q_norm").grad is not None


def test_native_norm_saved_statistics_are_floating_without_output_adjoints() -> None:
    inputs = torch.arange(8, dtype=torch.float32).reshape(2, 4).requires_grad_()
    weight = torch.ones(4, requires_grad=True)
    outputs = (
        torch.ops.aten.native_layer_norm.default(inputs, [4], weight, None, 1e-5),
        torch.ops.aten.native_batch_norm.default(inputs, weight, None, None, None, True, 0.1, 1e-5),
    )
    for result in outputs:
        # This interrogates actual PyTorch autograd, not the analyzer's table.
        assert all(value.is_floating_point() for value in result)
        assert [value.requires_grad for value in result] == [True, False, False]
        assert result[0].grad_fn is not None


def test_new_training_profile_cannot_change_a_constructed_native_finalizer_policy(tmp_path: Path,
                                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    from isoexec.runtimes.megatron import v2
    from isoexec.runtimes.megatron.checkpoint import HostTopology
    from isoexec.runtimes.megatron.tests.test_v2_cpu import _abi, _carrier

    _abi(monkeypatch)  # Native constructor seam only; no DDP or kernels execute.
    axis = Axis(2, 0, object())
    placement = replace(trivial_placement(), tp=axis, etp=axis)
    (prepared,), _ = _stages(tmp_path, "none", placement, 1, AbstractOpTable(), training=False)
    runtime = RuntimeStage(prepared)
    config = _carrier(1)
    config.hidden_size, config.tensor_model_parallel_size = 4, 2
    host = v2.V2MegatronModel(config, runtime, topo=HostTopology.from_placement(placement))
    parameter = prepared.module.get_parameter("blocks.0.q_norm")
    assert getattr(parameter, "reduce_grad_over_tp") is True
    training = TPModel("complete_bias")
    examples = text_inputs(training, device="cpu", max_tokens=16)
    graph = capture(training, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes,
                    root_layouts=examples.root_layouts)
    runtime.add_profile(partition(graph, ((0, 2),)).stages[0], training=True)
    assert "blocks.0.q_norm" not in runtime.training_tp_gradient_parameters
    with pytest.raises(ShardError, match="policy changed after native finalizer construction"):
        host.train()
    assert not host.training and not host.stage.training
    assert getattr(parameter, "reduce_grad_over_tp") is True


def test_metadata_factory_does_not_inherit_a_live_parameter_branch(tmp_path: Path) -> None:
    axis = Axis(2, 0, object())
    (prepared,), _ = _stages(tmp_path, "bias_and_factory",
                             replace(trivial_placement(), tp=axis, etp=axis), 1, AbstractOpTable())
    factories = {node.name for node in prepared.module.graph.nodes if node.target is torch.ops.aten.ones_like.default}
    assert factories
    assert all(use.node not in factories for use in prepared.module.plan.tp_gradient_contributions)
    with pytest.raises(ShardError, match="mixed partial and complete gradient paths"):
        RuntimeStage(prepared)  # The real bias remains a complete contribution.


def _gloo_worker(rank: int, rendezvous: str, directory: str) -> None:
    torch.distributed.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                                         timeout=timedelta(seconds=15))
    patch = pytest.MonkeyPatch()
    try:
        from isoexec.nn._seams import Seams
        from isoexec.ops.collectives.tests.test_seq_parallel_cpu import _install_cpu_shims
        from isoexec.ops.collectives.reference import ref_row_parallel
        from isoexec.runtimes.megatron import v2
        from isoexec.runtimes.megatron.checkpoint import HostTopology
        from isoexec.runtimes.megatron.tests.test_v2_cpu import _abi, _carrier

        _abi(patch)
        _install_cpu_shims()  # Real Gloo movement; only the CUDA tree-fold leaf is a CPU port.
        class Row(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
                ctx.save_for_backward(x, weight)
                partial = x.float() @ weight.float().t()
                peers = [torch.empty_like(partial) for _ in range(2)]
                torch.distributed.all_gather(peers, partial)
                return (peers[0] + peers[1]).to(x.dtype)

            @staticmethod
            def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor]:
                dy = grad_outputs[0]
                assert isinstance(dy, torch.Tensor)
                x, weight = ctx.saved_tensors
                return (dy @ weight).to(x.dtype), (dy.t() @ x).to(weight.dtype)

        def row(seam: Seams, **_kwargs: Any) -> BoundOp:
            fn = Row.apply if seam.placement.tp.size > 1 else ref_row_parallel(leaves=2, leaf_dtype="fp32")
            return BoundOp("collectives.row_parallel", "test.cpu_fp32_leaf_tree", None, "tests.cpu", fn=fn)
        patch.setattr(Seams, "row_parallel", row)
        class Table(OpTable):
            def bind(self, op: str, **kwargs: Any) -> BoundOp:
                if op == "logprobs.log_softmax":
                    def unused(*_args: Any, group: Any = None, **_kwargs: Any) -> None:
                        raise AssertionError("This control exercises raw logits, not distributed log-softmax")
                    return BoundOp(op, "test.unused_logsoftmax", None, "tests.cpu", fn=unused)
                return super().bind(op, **kwargs)
        one = replace(trivial_placement(), leaves=2, leaf_dtype="fp32")
        axis = Axis(2, rank, torch.distributed.group.WORLD)
        two = replace(one, tp=axis, etp=axis, sp=False)
        for mode in ("none", "shared_partial", "complete_bias", "complete_max_values", "complete_sort_values"):
            runs = []
            for size, placement in ((1, one), (2, two)):
                folder = Path(directory) / f"{rank}-{mode}-{size}"
                folder.mkdir()
                (prepared,), inputs = _stages(folder, mode, placement, 1, Table(mode="reference"))
                runtime = RuntimeStage(prepared)
                config = _carrier(1)
                config.hidden_size, config.tensor_model_parallel_size = 4, size
                host = v2.build_host(runtime, config, topo=HostTopology.from_placement(placement))
                parameter = prepared.module.get_parameter("blocks.0.q_norm")
                needs_sum = size == 2 and not mode.startswith("complete_")
                assert getattr(parameter, "reduce_grad_over_tp") is needs_sum
                if mode == "complete_bias" and size == 2:
                    # Eval has a different possible adjoint. The native
                    # finalizer still owns the original training policy.
                    evaluation = TPModel("none").eval()
                    inputs_eval = text_inputs(evaluation, device="cpu", max_tokens=16)
                    graph = capture(evaluation, inputs_eval.args, inputs_eval.kwargs,
                                    dynamic_shapes=inputs_eval.dynamic_shapes, root_layouts=inputs_eval.root_layouts)
                    runtime.add_profile(partition(graph, ((0, 2),)).stages[0], training=False)
                    assert "blocks.0.q_norm" in runtime._profiles[False]["tp_gradient_parameters"]
                    host.eval()
                    assert not getattr(parameter, "reduce_grad_over_tp")
                    host.train()
                    assert not getattr(parameter, "reduce_grad_over_tp")
                output = runtime.run(text_roots(inputs.args[0], inputs.args[1]))
                output.sum().backward()
                assert parameter.grad is not None
                gradient = parameter.grad.detach().float().clone()
                if getattr(parameter, "reduce_grad_over_tp"):
                    torch.distributed.all_reduce(gradient)
                runs.append((output.detach(), gradient))
                assert host.runtime is runtime
            full, reference = runs[0]
            local, summed = runs[1]
            assert torch.equal(local, full[:, rank * 16:(rank + 1) * 16])
            assert bool(full.abs().sum() > 0)
            assert bool(torch.isfinite(summed).all()) and bool(summed.abs().sum() > 0)
            torch.testing.assert_close(summed, reference, atol=0.002, rtol=0.02)
            # A small absolute tolerance alone could hide a missing TP SUM on
            # tiny gradients. Bound relative vector error independently too.
            assert bool(torch.linalg.vector_norm(summed - reference) <=
                        torch.linalg.vector_norm(reference) * 0.05)
            if mode.startswith("complete_"):
                # The functional-only adjoint is identical on both TP ranks;
                # the old declaration-driven SUM doubled these exact bytes.
                assert torch.equal(summed, reference)
    finally:
        patch.undo()
        torch.distributed.destroy_process_group()


def test_partial_and_complete_policies_preserve_gloo_logits_and_gradients(tmp_path: Path) -> None:
    spawn(_gloo_worker, args=((tmp_path / "rendezvous").as_uri(), str(tmp_path)), nprocs=2, join=True)
