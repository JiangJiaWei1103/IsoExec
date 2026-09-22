"""Unified provider: grad/no-grad parity, ETP leaf composition, and all four VJPs."""

import pytest
import torch

from isoexec.common.moe.routing import RoutingResult
from isoexec.ops.moe.moe_sm90 import ops
from isoexec.ops.moe.moe_sm90.integration import _Experts, expert_mlp

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="SM90 CUDA required")


def bits(a, b):
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize("rows", [1, 33, 257])
def test_training_forward_and_backward(rows):
    torch.manual_seed(71)
    E, H, I = 4, 128, 128
    x = (torch.randn(rows, H, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_()
    p = torch.rand(rows, device="cuda", requires_grad=True)
    w1 = (torch.randn(E, 2 * I, H, device="cuda", dtype=x.dtype) * 0.1).requires_grad_()
    w2 = (torch.randn(E, H, I, device="cuda", dtype=x.dtype) * 0.1).requires_grad_()
    offsets = torch.tensor([0, rows // 3, rows // 3, rows // 2, rows], device="cuda", dtype=torch.int32)
    plan = ops.make_plan(offsets, rows)
    out = _Experts.apply(x, p, w1, w2, plan, 8)
    with torch.no_grad():
        bits(out, ops.fc2(ops.fc1_glu(x, w1, plan, p), w2, plan, leaves=8))
    dy = torch.randn_like(out) * 0.1
    grads = torch.autograd.grad(out, (x, p, w1, w2), dy)
    # Independent per-expert VJP through the rounded activation chain. Raw FC1
    # supplies the CUDA-rounded values; the surrogate below has linear's VJP.
    refs = [torch.zeros_like(t) for t in (x, p, w1, w2)]
    for e, (lo, hi) in enumerate(zip(offsets.tolist(), offsets.tolist()[1:])):
        if lo == hi:
            continue
        xx, pp = x[lo:hi].detach().requires_grad_(), p[lo:hi].detach().requires_grad_()
        a, b = w1[e].detach().requires_grad_(), w2[e].detach().requires_grad_()
        raw = xx @ a.t()
        g, u = raw.chunk(2, -1)
        h = ((torch.nn.functional.silu(g) * u).float() * pp[:, None]).to(x.dtype)
        y = h @ b.t()
        gx, gp, ga, gb = torch.autograd.grad(y, (xx, pp, a, b), dy[lo:hi].to(x.dtype))
        refs[0][lo:hi], refs[1][lo:hi], refs[2][e], refs[3][e] = gx, gp, ga, gb
    for got, ref in zip(grads, refs):
        assert torch.isfinite(got).all() and got.abs().sum() > 0
        torch.testing.assert_close(got.float(), ref.float(), atol=0.003, rtol=0.08)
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
