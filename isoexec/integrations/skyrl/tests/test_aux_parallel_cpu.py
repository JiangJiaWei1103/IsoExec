"""Actual Gloo EP/SP communication and independent aux gradients; not CUDA qualification."""

from datetime import timedelta
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.multiprocessing.spawn import spawn

from isoexec.integrations.skyrl.aux_loss import _merge_metrics, _native_aux_loss
from isoexec.ops.collectives.tp_bytes import make_seq_all_gather_replicated, make_seq_scatter
from isoexec.ops.moe.carriers import RoutingResult
from isoexec.ops.moe.expert_parallel import expert_dispatch
from isoexec.ops.moe.reference import ref_combine, ref_expert_mlp
from isoexec.ops.moe.tests.test_after_fc2_parallel_cpu import _combine, _expert_reference
from isoexec.schema import Axis, Placement


def _check(rank, group, world, sp, after_fc2):
    generator = torch.Generator().manual_seed(190)
    tokens, experts = 4 * world, 2 * world
    tensors = [(torch.randn(shape, generator=generator) * 0.2).to(dtype) for shape, dtype in (
        ((tokens, 16), torch.bfloat16), ((experts, 16), torch.float32),
        ((experts, 32, 16), torch.bfloat16), ((experts, 16, 16), torch.bfloat16))]
    source_x, source_router, source_gate_up, source_down = tensors
    token_slice, expert_slice = slice(rank * 4, (rank + 1) * 4), slice(rank * 2, (rank + 1) * 2)
    x = (source_x[token_slice] if sp else source_x).clone().requires_grad_()
    router = source_router.clone().requires_grad_()
    gate_up = source_gate_up[expert_slice].clone().requires_grad_()
    down = source_down[expert_slice].clone().requires_grad_()
    one, pair = Axis(1, 0), Axis(world, rank, group)
    placement = Placement(tp=pair, pp=one, dp=one, ep=pair, etp=one, cp=one,
                          sp=sp, side="trainer", leaves=8)
    gathered = make_seq_all_gather_replicated(placement)(x) if sp else x
    probabilities = (gathered.float() @ router.t()).softmax(-1)
    selected_probs, indices = probabilities.topk(2, dim=-1)
    routing = RoutingResult(indices.to(torch.int32), selected_probs, probabilities)
    dispatch = expert_dispatch(_expert_reference, ep=world, ep_rank=rank, ep_group=group,
                               combine=_combine, placement=placement)
    output = dispatch(gathered, routing, gate_up, down, weight_after_fc2=after_fc2).rows.bfloat16()
    local_scores = make_seq_scatter(placement)(probabilities) if sp else probabilities
    mask = torch.tensor([1., 1., 0., 1.]).repeat(world)
    local_mask = mask[token_slice] if sp else mask
    helper = _native_aux_loss((("router.scores_full", experts, 2),), placement, 0.25)
    auxiliary, metrics = helper({"router.scores_full": local_scores}, local_mask,
                                 torch.tensor([0, local_mask.numel()]))
    (output.float().square().sum() + auxiliary).backward()

    xx, rr, ww1, ww2 = [value.clone().requires_grad_() for value in tensors]
    full_scores = (xx.float() @ rr.t()).softmax(-1)
    full_probs, full_indices = full_scores.topk(2, dim=-1)
    expected = ref_combine(ref_expert_mlp(xx, RoutingResult(full_indices.to(torch.int32), full_probs, full_scores),
        ww1, ww2, weight_after_fc2=after_fc2), None).bfloat16()
    # Independent Switch formula for the complete microbatch, not rank-local counts.
    counts = torch.nn.functional.one_hot(full_indices[mask.bool()], experts).sum((0, 1))
    valid_tokens = 3 * world
    aux_reference = (full_scores[mask.bool()].sum(0) * counts).sum() * (
        0.25 * experts / (2 * valid_tokens * valid_tokens))
    (expected.float().square().sum() + aux_reference).backward()
    torch.testing.assert_close(output, expected[token_slice] if sp else expected, rtol=0, atol=0)
    torch.testing.assert_close(metrics["moe_aux_loss"], aux_reference.detach() / 0.25)
    assert router.grad is not None and rr.grad is not None
    torch.testing.assert_close(router.grad, rr.grad, rtol=1e-5, atol=1e-7)
    assert x.grad is not None and xx.grad is not None
    torch.testing.assert_close(x.grad, xx.grad[token_slice] if sp else xx.grad)
    for actual, reference in ((gate_up, ww1), (down, ww2)):
        assert actual.grad is not None and reference.grad is not None
        torch.testing.assert_close(actual.grad, reference.grad[expert_slice])


def _check_dp(rank, group, world):
    one = Axis(1, 0)
    placement = Placement(tp=one, pp=one, dp=Axis(world, rank, group), ep=one, etp=one, cp=one,
                          side="trainer", leaves=8)
    helper = _native_aux_loss((("router.scores_full", 4, 2),), placement, 0.25)
    initial = torch.randn(4, 3, generator=torch.Generator().manual_seed(77))
    router = initial.clone().requires_grad_()

    def inputs(owner, micro):
        return torch.randn(2 + owner + micro, 3, generator=torch.Generator().manual_seed(101 + 3 * owner + micro))

    for micro in range(2):
        scores = (inputs(rank, micro) @ router.t()).softmax(-1)
        loss, _ = helper({"router.scores_full": scores}, torch.ones(scores.shape[0]), torch.tensor([0, scores.shape[0]]))
        (loss / 2).backward()
    assert router.grad is not None
    dist.all_reduce(router.grad, group=group)
    router.grad.div_(world)
    reference = initial.clone().requires_grad_()
    objective = reference.sum() * 0
    for owner in range(world):
        for micro in range(2):
            scores = (inputs(owner, micro) @ reference.t()).softmax(-1)
            counts = torch.nn.functional.one_hot(scores.topk(2, dim=-1).indices, 4).sum((0, 1))
            objective = objective + (scores.sum(0) * counts).sum() * (
                0.25 * 4 / (2 * scores.shape[0] ** 2)) / (2 * world)
    objective.backward()
    torch.testing.assert_close(router.grad, reference.grad)


def _check_groups(rank, world):
    from isoexec.nn import MoE, inventory
    from isoexec.runtimes.megatron.mesh import validate_native_groups
    from isoexec.schema import ShardError

    own = None
    for owner in range(world):
        group = dist.new_group([owner])
        if rank == owner:
            own = group
    one = Axis(1, 0, own)
    placement = Placement(tp=one, pp=Axis(world, rank, dist.group.WORLD), dp=one, ep=one, etp=one, cp=one,
                          side="trainer", leaves=8)
    groups = SimpleNamespace(tp=own, pp=dist.group.WORLD, dp=own, ep=own, expt_tp=own, cp=own)
    tensors = inventory(MoE(hidden=16, num_experts=4, top_k=2, intermediate=16))
    validate_native_groups(tensors, placement, groups)
    with pytest.raises(ShardError, match="size/rank"):
        validate_native_groups(tensors, replace(placement, pp=Axis(world, (rank + 1) % world, dist.group.WORLD)), groups)
    if world == 4:
        tp = dp = None
        for members in ([0, 1], [2, 3], [0, 2], [1, 3]):
            group = dist.new_group(members)
            if rank in members:
                if members in ([0, 1], [2, 3]):
                    tp = group
                else:
                    dp = group
        placement = replace(placement, tp=Axis(2, rank % 2, tp), etp=Axis(2, rank % 2, tp),
                            pp=one, dp=Axis(2, rank // 2, dp))
        groups = SimpleNamespace(tp=tp, pp=own, dp=dp, ep=own, expt_tp=tp, cp=own)
        validate_native_groups(tensors, placement, groups)
        groups.tp = dp  # Same degree, different members: size alone cannot validate this.
        with pytest.raises(ShardError, match="membership/order|size/rank"):
            validate_native_groups(tensors, placement, groups)


def _worker(rank, rendezvous, world):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=45))
    try:
        if world in (2, 4):  # Full Qwen TP must divide its heads and fixed reduction leaves.
            for sp in (False, True):
                for after_fc2 in (False, True):
                    _check(rank, dist.group.WORLD, world, sp, after_fc2)
        _check_dp(rank, dist.group.WORLD, world)
        _check_groups(rank, world)
        one = Axis(1, 0)
        placement = Placement(tp=one, pp=Axis(world, rank, dist.group.WORLD), dp=one, ep=one, etp=one,
                              cp=one, side="trainer", leaves=8)
        reports = [{"moe_aux_loss": float(2 + rank + 2 * micro), "moe_aux_loss_coeff": 0.25,
                    f"moe_aux/layer_{rank}": float(2 + rank + 2 * micro)} for micro in range(2)]
        merged = _merge_metrics(placement, reports, real_count=2)
        assert [report["moe_aux_loss"] for report in merged] == [world * (world + 3) / 4 + world * micro
                                                                for micro in range(2)]
        assert all(report["moe_aux_loss_coeff"] == 0.25 for report in merged)
        assert all({f"moe_aux/layer_{owner}" for owner in range(world)} <= report.keys() for report in merged)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo required")
@pytest.mark.parametrize("world", [2, 3, 4])
def test_auxiliary_groups_and_gradients_match_reference(tmp_path, world):
    spawn(_worker, args=(str(tmp_path / "group"), world), nprocs=world, join=True)
