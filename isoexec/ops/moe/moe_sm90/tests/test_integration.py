"""Unified provider: grad/no-grad parity, ETP leaf composition, and all four VJPs."""

import pytest
import torch

from isoexec.ops.moe.carriers import RoutingResult
from isoexec.ops.moe.moe_sm90 import ops
from isoexec.ops.moe.moe_sm90.integration import _Experts, expert_mlp

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="SM90 CUDA required")


def bits(a, b):
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize("weight_after_fc2", [False, True])
@pytest.mark.parametrize("capacity,hidden,intermediate,experts", [(33, 128, 128, 4), (3264, 2048, 512, 64)])
def test_padded_engine_rows_skip_gemm_tiles_and_replay(capacity, hidden, intermediate, experts, weight_after_fc2):
    """Discarded EP capacity changes no live bits, including routing changes during replay."""
    torch.manual_seed(798)
    x = torch.randn(capacity, hidden, device="cuda", dtype=torch.bfloat16) * 0.1
    w1 = torch.randn(experts, 2 * intermediate, hidden, device="cuda", dtype=x.dtype) * 0.02
    w2 = torch.randn(experts, hidden, intermediate, device="cuda", dtype=x.dtype) * 0.02
    idx = torch.randint(experts, (capacity, 1), device="cuda", dtype=torch.int32)
    idx[capacity // 4:] = -1
    probs = torch.rand(capacity, 1, device="cuda")
    probs[capacity // 4:] = 0
    routing = RoutingResult(idx, probs, None)

    def check(got):
        original = got.rows.index_select(0, got.extra.argsort())
        valid = idx[:, 0] >= 0
        reference = expert_mlp(x[valid], RoutingResult(idx[valid], probs[valid], None), w1, w2,
                               weight_after_fc2=weight_after_fc2)
        expected = reference.rows.index_select(0, reference.extra.argsort())
        bits(original[valid], expected)

    with torch.no_grad():
        for _ in range(3):
            expert_mlp(x, routing, w1, w2, weight_after_fc2=weight_after_fc2, padded=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = expert_mlp(x, routing, w1, w2, weight_after_fc2=weight_after_fc2, padded=True)
        for live in (capacity // 4, capacity // 2, 1):
            idx.random_(experts)
            idx[live:] = -1
            probs.uniform_()
            probs[live:] = 0
            graph.replay()
            check(got)
        counts = torch.bincount(idx[:, 0].clamp_min(0).long(), weights=(idx[:, 0] >= 0).float(), minlength=experts)
        plan = ops.make_plan_from_counts(counts.to(torch.int32), capacity)
        assert plan.offsets[-1].item() == 1
        assert plan.total.item() == 1
        idx.fill_(-1)
        graph.replay()  # An EP owner with no live routes must also be graph-safe.
        empty = ops.make_plan_from_counts(torch.zeros(experts, device="cuda", dtype=torch.int32), capacity)
        assert empty.offsets[-1].item() == empty.total.item() == 0


@pytest.mark.parametrize("rows", [1, 33, 257])
@pytest.mark.parametrize("weight_after_fc2", [False, True])
@pytest.mark.parametrize("hidden,intermediate", [(128, 128), (2048, 1408)], ids=["small", "qwen15"])
def test_training_forward_and_backward(rows, weight_after_fc2, hidden, intermediate):
    torch.manual_seed(71)
    E, H, I = 4, hidden, intermediate
    x = (torch.randn(rows, H, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_()
    p = torch.rand(rows, device="cuda", requires_grad=True)
    w1 = (torch.randn(E, 2 * I, H, device="cuda", dtype=x.dtype) * 0.1).requires_grad_()
    w2 = (torch.randn(E, H, I, device="cuda", dtype=x.dtype) * 0.1).requires_grad_()
    offsets = torch.tensor([0, rows // 3, rows // 3, rows // 2, rows], device="cuda", dtype=torch.int32)
    plan = ops.make_plan(offsets, rows)
    out = _Experts.apply(x, p, w1, w2, plan, 8, weight_after_fc2, False)
    with torch.no_grad():
        inter = ops.fc1(x, w1, plan)
        activation = ops.fc1_glu(x, w1, plan, None if weight_after_fc2 else p)
        root = ops.fc2(activation, w2, plan, leaves=8)
        expected = root
        if weight_after_fc2:
            expected = (expected.to(x.dtype) * p[:, None].to(x.dtype)).float()
        bits(out, expected)
    dy = torch.randn_like(out) * 0.1
    grads = torch.autograd.grad(out, (x, p, w1, w2), dy)
    # Independent per-expert PyTorch VJP at the actual rounded operands.
    # FC2 merges eight BF16 leaves; a single cuBLAS GEMM has different rounding
    # and therefore is not the operand used by the probability multiplication.
    refs = [torch.zeros_like(t) for t in (x, p, w1, w2)]
    for e, (lo, hi) in enumerate(zip(offsets.tolist(), offsets.tolist()[1:])):
        if lo == hi:
            continue
        xx, pp = x[lo:hi].detach().requires_grad_(), p[lo:hi].detach().requires_grad_()
        a, b = w1[e].detach().requires_grad_(), w2[e].detach().requires_grad_()
        linear = xx @ a.t()
        raw = inter[lo:hi] + (linear - linear.detach())
        g, u = raw.chunk(2, -1)
        h = torch.nn.functional.silu(g) * u
        if not weight_after_fc2:
            h = (h.float() * pp[:, None]).to(x.dtype)
        h = activation[lo:hi] + (h - h.detach())
        y = h @ b.t()
        if weight_after_fc2:
            y = root[lo:hi].to(x.dtype) + (y - y.detach())
            y = y * pp[:, None].to(x.dtype)
        gx, gp, ga, gb = torch.autograd.grad(y, (xx, pp, a, b), dy[lo:hi].to(x.dtype))
        refs[0][lo:hi], refs[1][lo:hi], refs[2][e], refs[3][e] = gx, gp, ga, gb
    for got, ref in zip(grads, refs):
        assert torch.isfinite(got).all() and got.abs().sum() > 0
        torch.testing.assert_close(got.float(), ref.float(), atol=0.003, rtol=0.08)
    if weight_after_fc2:
        bits(grads[1], refs[1])
    assert torch.count_nonzero(grads[2][1]) == torch.count_nonzero(grads[3][1]) == 0


def test_route_and_etp_composition():
    torch.manual_seed(7)
    E, H, I, T = 8, 128, 512, 29
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn(E, 2 * I, H, device="cuda", dtype=x.dtype) * 0.02
    w2 = torch.randn(E, H, I, device="cuda", dtype=x.dtype) * 0.02
    idx = torch.randint(E, (T, 1), device="cuda", dtype=torch.int32)
    routing = RoutingResult(idx, torch.rand(T, 1, device="cuda"), None)
    with torch.no_grad():
        full = expert_mlp(x, routing, w1, w2)
        for etp in (2, 4, 8):
            parts = []
            for rank in range(etp):
                lo, hi = rank * I // etp, (rank + 1) * I // etp
                a = torch.cat((w1[:, lo:hi], w1[:, I + lo : I + hi]), dim=1)
                local = expert_mlp(x, routing, a, w2[:, :, lo:hi], n_leaves=8 // etp)
                parts.append(local.rows)
            while len(parts) > 1:
                parts = [parts[j] + parts[j + 1] for j in range(0, len(parts), 2)]
            bits(full.rows, parts[0])
