"""Gates for the SM90 GDN core, arithmetic version 1.

Every equality claim is compared on integer views (``ops._testing.bitwise_equal``), never ``torch.equal``.
The claim map is in tests/README.md. Run:

    PYTHONPATH=. $VENV/bin/python -m pytest -q isoexec/ops/gdn/gdn_sm90/tests
"""

from __future__ import annotations

import math

import pytest
import torch

from isoexec.ops._testing import assert_hazard_exercised, bitwise_equal
from isoexec.ops.gdn.gdn_sm90 import ops as G
from isoexec.ops.gdn.gdn_sm90.reference import gdn_reference

DECODE_ROWS = list(G._DECODE_ROWS)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="SM90 GPU required"
)

DEV = "cuda"
BF = torch.bfloat16
ALL_PLANS = [G.Plan(*p) for p in sorted(G._PLANS)]  # every shipped (rows/lane, window, lanes/row)


def make(lanes, hk, hv, seed=0, scale=1.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    T = sum(lanes)
    r = lambda *s: (torch.randn(*s, device=DEV, generator=g) * scale).to(BF)  # noqa: E731
    q, k = r(T, hk, 128), r(T, hk, 128)
    v = r(T, hv, 128)
    a, b = r(T, hv), r(T, hv)
    A_log = torch.log(torch.empty(hv, device=DEV).uniform_(1, 16, generator=g))
    dt_bias = torch.randn(hv, device=DEV, generator=g) * 0.5
    cu = [0]
    for L in lanes:
        cu.append(cu[-1] + L)
    return dict(q=q, k=k, v=v, a=a, b=b, A_log=A_log, dt_bias=dt_bias, cu=cu,
                cut=torch.tensor(cu, device=DEV, dtype=torch.int32))


def pool(n, hv, seed=None, fill=None):
    """State pool with a dead row 0 (the NULL target) and one row per sequence."""
    st = torch.zeros(n + 1, hv, 128, 128, device=DEV, dtype=torch.float32)
    if fill is not None:
        st[1:] = fill
    elif seed is not None:
        gen = torch.Generator(device=DEV).manual_seed(seed)
        st[1:] = torch.randn(n, hv, 128, 128, device=DEV, generator=gen) * 0.05
    return st


def slots(n, dev=DEV):
    return torch.arange(1, n + 1, device=dev, dtype=torch.int32)


def run_prefill(d, lanes, *, state=None, sl=None, plan=None, cut=None):
    return G.prefill(d["q"], d["k"], d["v"], d["a"], d["b"], d["A_log"], d["dt_bias"],
                     cut if cut is not None else d["cut"], state=state, slot_in=sl, plan=plan)


def run_decode_stream(d, lanes, state, *, rows_per_lane=32, order=None):
    """Feed the same tokens one at a time, N sequences per step (engine decode)."""
    cu = d["cu"]
    T = sum(lanes)
    out = torch.zeros(T, d["v"].size(1), 128, device=DEV, dtype=BF)
    n = len(lanes)
    for t in range(max(lanes)):
        idx = [i for i in range(n) if t < lanes[i]]
        if order:
            idx = [i for i in order if i in idx]
        rows = torch.tensor([cu[i] + t for i in idx], device=DEV)
        sl = torch.tensor([i + 1 for i in idx], device=DEV, dtype=torch.int32)
        o = G.decode(d["q"][rows], d["k"][rows], d["v"][rows], d["a"][rows], d["b"][rows], d["A_log"],
                     d["dt_bias"], state, sl, rows_per_lane=rows_per_lane)
        out[rows] = o
    return out


# --------------------------------------------------------------------------------- site parity
def test_decode_prefill_trainer_are_one_identity():
    lanes, hk, hv = [61, 128, 7], 2, 4
    d = make(lanes, hk, hv, seed=1)
    st_p = pool(len(lanes), hv, seed=2)
    ref_state = st_p.clone()
    o_pre = run_prefill(d, lanes, state=st_p, sl=slots(len(lanes)))
    st_d = ref_state.clone()
    o_dec = run_decode_stream(d, lanes, st_d)
    assert bitwise_equal(o_dec, o_pre), "decode stream != prefill"
    assert bitwise_equal(st_d, st_p), "decode state != prefill state"
    # trainer forward: zero initial state, no state write-back
    st_t = pool(len(lanes), hv)
    o_tr = run_prefill(d, lanes, state=st_t, sl=slots(len(lanes)))
    st_z = pool(len(lanes), hv)
    o_dz = run_decode_stream(d, lanes, st_z)
    assert bitwise_equal(o_tr, o_dz)
    # numerical sanity against the float64 oracle
    ro, rs = gdn_reference(d["q"], d["k"], d["v"], d["a"], d["b"], d["A_log"], d["dt_bias"], d["cu"],
                           initial_state=ref_state[1:])
    assert (o_pre.double() - ro).abs().max().item() <= 2e-3 + 2e-2 * ro.abs().max().item()
    assert (st_p[1:].double() - rs).abs().max().item() <= 1e-4 * max(1.0, rs.abs().max().item())


@pytest.mark.parametrize("rows_per_lane", [32, 16, 8, 4, 2, 1])
def test_decode_execution_plans_agree(rows_per_lane):
    lanes, hv = [5, 5], 4
    d = make(lanes, 2, hv, seed=3)
    a = pool(2, hv, seed=4)
    b = a.clone()
    o0 = run_decode_stream(d, lanes, a, rows_per_lane=32)  # the plan the other cases do not use
    o1 = run_decode_stream(d, lanes, b, rows_per_lane=rows_per_lane)
    assert bitwise_equal(o0, o1) and bitwise_equal(a, b)


def test_prefill_execution_plans_agree():
    lanes, hv = [37, 64, 5, 1, 70], 6
    d = make(lanes, 2, hv, seed=5)
    base_state, base_out = None, None
    for plan in ALL_PLANS:
        st = pool(len(lanes), hv, seed=6)
        o = run_prefill(d, lanes, state=st, sl=slots(len(lanes)), plan=plan)
        if base_out is None:
            base_out, base_state = o.clone(), st.clone()
        assert bitwise_equal(o, base_out), f"plan {plan} changed the output"
        assert bitwise_equal(st, base_state), f"plan {plan} changed the state"


# --------------------------------------------------------------------------------- resume exactness
@pytest.mark.parametrize("splits", [[64], [1], [63, 1], [17, 46, 3], [32, 32, 2]])
def test_chunked_prefill_matches_unsplit(splits):
    total = 66
    d = make([total], 2, 4, seed=7)
    hv = 4
    st_full = pool(1, hv, seed=8)
    o_full = run_prefill(d, [total], state=st_full, sl=slots(1))
    st = pool(1, hv, seed=8)
    o_parts = torch.zeros_like(o_full)
    pos = 0
    for length in splits + [total - sum(splits)]:
        if length <= 0:
            continue
        sl = slice(pos, pos + length)
        cut = torch.tensor([0, length], device=DEV, dtype=torch.int32)
        part = G.prefill(d["q"][sl], d["k"][sl], d["v"][sl], d["a"][sl], d["b"][sl], d["A_log"], d["dt_bias"],
                         cut, state=st, slot_in=slots(1))
        o_parts[sl] = part
        pos += length
    assert bitwise_equal(o_parts, o_full)
    assert bitwise_equal(st, st_full)


# --------------------------------------------------------------------------------- batch invariance
def test_row_is_independent_of_batchmates_and_position():
    lanes, hv = [23, 40, 9], 4
    d = make(lanes, 2, hv, seed=9)
    cu = d["cu"]
    st = pool(len(lanes), hv, seed=10)
    ref = run_prefill(d, lanes, state=st, sl=slots(len(lanes)))
    for i, L in enumerate(lanes):
        sl = slice(cu[i], cu[i + 1])
        st_one = pool(1, hv)
        st_one[1] = pool(len(lanes), hv, seed=10)[i + 1]
        cut = torch.tensor([0, L], device=DEV, dtype=torch.int32)
        alone = G.prefill(d["q"][sl], d["k"][sl], d["v"][sl], d["a"][sl], d["b"][sl], d["A_log"], d["dt_bias"],
                          cut, state=st_one, slot_in=slots(1))
        assert bitwise_equal(alone, ref[sl]), f"sequence {i} changed with its batchmates"
        assert bitwise_equal(st_one[1:], st[i + 1:i + 2])


def test_decode_batch_composition_and_null_lanes():
    hv = 4
    d = make([1, 1, 1], 2, hv, seed=11)
    st_all = pool(3, hv, seed=12)
    st_solo = st_all.clone()
    o_all = G.decode(d["q"], d["k"], d["v"], d["a"], d["b"], d["A_log"], d["dt_bias"], st_all, slots(3))
    # sequence 1 alone, and again in a padded batch whose other lanes are NULL (slot -1)
    o_solo = G.decode(d["q"][1:2], d["k"][1:2], d["v"][1:2], d["a"][1:2], d["b"][1:2], d["A_log"], d["dt_bias"],
                      st_solo, torch.tensor([2], device=DEV, dtype=torch.int32))
    assert bitwise_equal(o_solo[0], o_all[1])
    st_pad = st_all.clone()
    pad_before = st_pad.clone()
    qpad = torch.cat([d["q"], torch.full_like(d["q"][:2], float("nan"))])
    kpad = torch.cat([d["k"], torch.full_like(d["k"][:2], float("nan"))])
    vpad = torch.cat([d["v"], torch.full_like(d["v"][:2], float("nan"))])
    apad = torch.cat([d["a"], torch.full_like(d["a"][:2], float("nan"))])
    bpad = torch.cat([d["b"], torch.full_like(d["b"][:2], float("nan"))])
    sl = torch.tensor([1, 2, 3, -1, -1], device=DEV, dtype=torch.int32)
    st_pad2 = pool(3, hv, seed=12)
    o_pad = G.decode(qpad, kpad, vpad, apad, bpad, d["A_log"], d["dt_bias"], st_pad2, sl)
    assert_hazard_exercised("null_lane", int((sl < 0).sum().item()))
    assert_hazard_exercised("nonfinite_neighbor", int(torch.isnan(qpad).any()))
    assert bitwise_equal(o_pad[:3], o_all), "a NULL/NaN lane changed a real lane"
    assert bitwise_equal(st_pad2, st_all), "a NULL lane wrote state"
    assert bitwise_equal(pad_before[0], st_pad2[0]), "the NULL slot row was touched"


def test_prefill_ignores_empty_and_null_sequences():
    hv = 4
    lanes = [12, 0, 9]
    d = make([12, 9], 2, hv, seed=13)
    cut = torch.tensor([0, 12, 12, 21], device=DEV, dtype=torch.int32)
    st = pool(3, hv, seed=14)
    ref_pool = st.clone()
    sl = torch.tensor([1, 2, -1], device=DEV, dtype=torch.int32)
    o = G.prefill(d["q"], d["k"], d["v"], d["a"], d["b"], d["A_log"], d["dt_bias"], cut, state=st, slot_in=sl)
    assert_hazard_exercised("empty_sequence", int((cut[1:] == cut[:-1]).sum().item()))
    # sequence 2 wrote nothing (slot -1); sequence 1 is untouched by the empty lane
    assert bitwise_equal(st[3], ref_pool[3])
    d2 = make([12], 2, hv, seed=13)
    st2 = pool(1, hv)
    st2[1] = ref_pool[1]
    o2 = G.prefill(d2["q"], d2["k"], d2["v"], d2["a"], d2["b"], d2["A_log"], d2["dt_bias"],
                   torch.tensor([0, 12], device=DEV, dtype=torch.int32), state=st2, slot_in=slots(1))
    assert bitwise_equal(o[:12], o2)


@pytest.mark.parametrize("hk,hv", [(2, 6), (4, 12), (5, 5), (2, 4), (1, 3)])
def test_non_power_of_two_heads(hk, hv):
    lanes = [13, 4]
    d = make(lanes, hk, hv, seed=15)
    st = pool(2, hv, seed=16)
    ref_state = st.clone()
    o = run_prefill(d, lanes, state=st, sl=slots(2))
    st_d = ref_state.clone()
    o_d = run_decode_stream(d, lanes, st_d)
    assert bitwise_equal(o, o_d) and bitwise_equal(st, st_d)
    ro, _ = gdn_reference(d["q"], d["k"], d["v"], d["a"], d["b"], d["A_log"], d["dt_bias"], d["cu"],
                          initial_state=ref_state[1:])
    assert (o.double() - ro).abs().max().item() <= 2e-3 + 2e-2 * ro.abs().max().item()


# --------------------------------------------------------------------------------- graph replay
def test_decode_cuda_graph_replay_is_bitwise_eager():
    hv, n = 4, 8
    d = make([1] * n, 2, hv, seed=17)
    st0 = pool(n, hv, seed=18)
    sl = torch.cat([slots(n - 2), torch.full((2,), -1, device=DEV, dtype=torch.int32)])
    out = torch.empty(n, hv, 128, device=DEV, dtype=BF)
    st = st0.clone()

    def step():
        G.decode(d["q"], d["k"], d["v"], d["a"], d["b"], d["A_log"], d["dt_bias"], st, sl, out=out)

    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        for _ in range(3):
            st.copy_(st0)
            step()
    torch.cuda.current_stream().wait_stream(side)
    st.copy_(st0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
        step()
    st.copy_(st0)
    graph.replay()
    torch.cuda.synchronize()
    replay_out, replay_state = out.clone(), st.clone()
    st.copy_(st0)
    step()
    step()
    torch.cuda.synchronize()
    assert bitwise_equal(out, replay_out) and bitwise_equal(st, replay_state)


# --------------------------------------------------------------------------------- degenerate shapes
def test_degenerate_shapes():
    hv = 4
    d = make([1], 2, hv, seed=19)
    empty_cut = torch.tensor([0, 0], device=DEV, dtype=torch.int32)
    o = G.prefill(d["q"][:0], d["k"][:0], d["v"][:0], d["a"][:0], d["b"][:0], d["A_log"], d["dt_bias"], empty_cut)
    assert o.shape == (0, hv, 128)
    st = pool(1, hv, seed=20)
    one = run_prefill(d, [1], state=st, sl=slots(1))
    st2 = pool(1, hv, seed=20)
    dec = G.decode(d["q"], d["k"], d["v"], d["a"], d["b"], d["A_log"], d["dt_bias"], st2, slots(1))
    assert bitwise_equal(one, dec) and bitwise_equal(st, st2)
    # non-contiguous (strided) inputs, as a fused qkv split hands them over
    big = torch.randn(4, 2 * 2 * 128 + hv * 128, device=DEV).to(BF)
    q = big[:, : 2 * 128].view(4, 2, 128)
    k = big[:, 2 * 128 : 4 * 128].view(4, 2, 128)
    v = big[:, 4 * 128 :].view(4, hv, 128)
    a = torch.randn(4, hv, device=DEV).to(BF)
    b = torch.randn(4, hv, device=DEV).to(BF)
    stv = pool(1, hv)
    cut = torch.tensor([0, 4], device=DEV, dtype=torch.int32)
    o1 = G.prefill(q, k, v, a, b, d["A_log"], d["dt_bias"], cut, state=stv, slot_in=slots(1))
    stv2 = pool(1, hv)
    o2 = G.prefill(q.contiguous(), k.contiguous(), v.contiguous(), a, b, d["A_log"], d["dt_bias"], cut,
                   state=stv2, slot_in=slots(1))
    assert bitwise_equal(o1, o2) and bitwise_equal(stv, stv2)


def test_subnormal_and_signed_zero_state_survives():
    """A state whose rows are subnormal or -0 must be reproducible across sites (FTZ is off)."""
    hv = 4
    d = make([6, 6], 2, hv, seed=21)
    st = pool(2, hv)
    st[1:] = 0.0
    st[1, :, :, 0] = -0.0
    st[1, :, 0, 1] = 1e-42  # subnormal fp32
    st[2, :, :, 2] = 4e-45
    ref = st.clone()
    assert_hazard_exercised("fp32_subnormal", int((st[st != 0].abs() < 1.18e-38).numel()))
    assert_hazard_exercised("negative_zero", int(torch.signbit(st[1, :, :, 0]).sum().item()))
    o = run_prefill(d, [6, 6], state=st, sl=slots(2))
    st_d = ref.clone()
    o_d = run_decode_stream(d, [6, 6], st_d)
    assert bitwise_equal(o, o_d) and bitwise_equal(st, st_d)


# --------------------------------------------------------------------------------- backward
def test_backward_matches_float64_reference():
    from isoexec.ops.gdn.gdn_sm90.integration import gdn_sm90_core

    lanes, hk, hv = [37, 70], 2, 4
    d = make(lanes, hk, hv, seed=22)
    leaves = [d[n].detach().clone().requires_grad_(True) for n in ("q", "k", "v", "a", "b", "A_log", "dt_bias")]
    do = (torch.randn(sum(lanes), hv, 128, device=DEV) * 0.01).to(BF)
    o = gdn_sm90_core(*leaves, d["cut"])
    grads = torch.autograd.grad(o, leaves, do)
    assert all(g is not None for g in grads), "every differentiable input must receive a gradient"
    ref_leaves = [d[n].detach().double().clone().requires_grad_(True)
                  for n in ("q", "k", "v", "a", "b", "A_log", "dt_bias")]
    ro, _ = gdn_reference(*ref_leaves, d["cu"])
    rgrads = torch.autograd.grad(ro, ref_leaves, do.double())
    for name, got, want in zip(("q", "k", "v", "a", "b", "A_log", "dt_bias"), grads, rgrads):
        g64 = got.double()
        assert torch.isfinite(g64).all(), f"d{name} is not finite"
        scale = max(want.abs().max().item(), 1e-30)
        rel_max = (g64 - want).abs().max().item() / scale
        rel_l2 = ((g64 - want).norm() / max(want.norm().item(), 1e-30)).item()
        # The chunked backward computes in bf16/fp32 with its own (atomic, run-to-run varying) reduction
        # order. Token-wise gradients land within 1e-2 in norm; dA_log / ddt_bias are one scalar per head
        # summed over every token with heavy cancellation, so their tolerance is looser by construction.
        l2_tol = 5e-2 if name in ("A_log", "dt_bias") else 1e-2
        assert rel_l2 <= l2_tol, f"d{name} relative L2 error {rel_l2:.3g}"
        assert rel_max <= 5e-2, f"d{name} relative max error {rel_max:.3g}"


def test_forward_bits_do_not_depend_on_grad_mode():
    from isoexec.ops.gdn.gdn_sm90.integration import gdn_sm90_core

    lanes, hv = [16, 9], 4
    d = make(lanes, 2, hv, seed=23)
    with torch.no_grad():
        o0 = gdn_sm90_core(d["q"], d["k"], d["v"], d["a"], d["b"], d["A_log"], d["dt_bias"], d["cut"])
    leaves = [d[n].detach().clone().requires_grad_(True) for n in ("q", "k", "v", "a", "b", "A_log", "dt_bias")]
    o1 = gdn_sm90_core(*leaves, d["cut"])
    assert bitwise_equal(o0, o1.detach())


def test_backward_agrees_with_fla_chunk():
    """Loose agreement with upstream FLA's chunked gradients (a different rounding of the same function)."""
    pytest.importorskip("triton")
    from isoexec.ops.gdn.gdn_sm90.integration import _fla_chunk, gdn_sm90_core

    try:
        chunk = _fla_chunk()
    except Exception as exc:  # pragma: no cover - FLA checkout missing
        pytest.skip(f"no FLA checkout: {exc}")
    lanes, hv = [64, 33], 4
    d = make(lanes, 2, hv, seed=24)
    names = ("q", "k", "v", "a", "b", "A_log", "dt_bias")
    leaves = [d[n].detach().clone().requires_grad_(True) for n in names]
    do = (torch.randn(sum(lanes), hv, 128, device=DEV) * 0.01).to(BF)
    o = gdn_sm90_core(*leaves, d["cut"])
    ours = torch.autograd.grad(o, leaves, do)
    fla_leaves = [d[n].detach().clone().requires_grad_(True) for n in names]
    cu = d["cut"].long()
    of, _ = chunk(fla_leaves[0].unsqueeze(0), fla_leaves[1].unsqueeze(0), fla_leaves[2].unsqueeze(0),
                  fla_leaves[3].unsqueeze(0), fla_leaves[4].unsqueeze(0), use_qk_l2norm_in_kernel=True,
                  use_beta_sigmoid_in_kernel=True, use_gate_in_kernel=True, A_log=fla_leaves[5].float(),
                  dt_bias=fla_leaves[6].float(), cu_seqlens=cu, cu_seqlens_cpu=cu.cpu())
    theirs = torch.autograd.grad(of, fla_leaves, do.unsqueeze(0))
    for name, got, want in zip(names, ours, theirs):
        w = want.double()
        scale = max(w.abs().max().item(), 1e-30)
        assert (got.double() - w).abs().max().item() <= 5e-2 * scale, f"d{name} disagrees with FLA"
