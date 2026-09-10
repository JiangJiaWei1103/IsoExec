"""L1 (CPU, gloo): the two trainer TP wires -- ``tp_copy`` and ``all_gather`` -- on a real process
group, with real transport.

Five claims, each one a thing that would be silently wrong if it were not checked:

1. ``all_gather`` forward is the RANK-ORDERED concat along the last dim. If it were not, a kv gather
   would assemble a head out of the right bytes in the wrong order and the forward would still look
   plausible -- same norm, same dtype, same shape.
2. ``select=(lo, hi)`` keeps exactly the rank slots asked for, and ``make_kv_gather`` picks THIS
   rank's head window (``step = tp // kv_heads``, head ``rank // step``).
3. ``all_gather``'s ADJOINT is the reduce-scatter of the scattered gradient: rank ``r`` receives the
   sum of exactly the peers whose ``select`` window covered ``r``, and nothing from the rest. A
   wrong slot map here would add another head's gradient into this head's, which is invisible in
   the forward.
4. ``tp_copy`` forward is a VIEW -- same storage, no copy, no kernel -- and its backward reduces this
   rank's contiguous gradient over the TP group and returns the sum.
5. ``T == 0`` returns empty on every rank without a collective. A rank-DEPENDENT decision to skip a
   collective is a hang, so the short-circuit has to be driven by a replicated quantity.

NOT here: the TP=1 identity. It cannot be stated inside a world-4 process group (a ``group=None``
placement would reduce over the DEFAULT group, which is the four ranks) and it is not a property of
these callables anyway -- at TP=1 ``sharded_op_table`` installs NO entry, so the module attribute
stays ``common.bindings.identity`` and neither Function is ever constructed.
``runtimes/tests/test_shard_names_cpu.py`` is where that is asserted, against a real table.

TWO CPU SHIMS, the same two ``test_tree_reduce_scatter_cpu.py`` uses, and for the same reasons:

* pik's ``_tree_reduce`` is a triton kernel and cannot run on CPU. It is replaced by the torch twin
  that evaluates the SAME balanced tree (``pik.plan.combine_order`` over the stacked rank axis) in
  fp32. So the arithmetic under test here is the tree's shape, not its kernel -- the kernel is its
  own battery's subject.
* gloo's ``all_gather_into_tensor`` insists the output chunk has the INPUT's rank; NCCL treats the
  output as flat. Both pik and ``tp_bytes`` allocate flat and view, so only pik's internal one-shot
  buffer needs the shim.

Everything else is the real thing: real gloo collectives moving real bytes in rank order, the real
``_AllGather``/``_TpCopy`` autograd Functions, the real slot arithmetic.

The processes are SPAWNED, not forked: a gloo group in a forked child inherits the parent's torch
state and the failures are unreadable.
"""

from __future__ import annotations

import multiprocessing as mp
import os

import pytest
import torch

WORLD = 4
T, N = 5, 3
LO, HI = 1, 3  # the select window claim (2) and claim (3) are stated against


def _placement(tp: int, rank: int, group):
    from isoexec.schema import Axis, Placement

    t, one = Axis(tp, rank, group), Axis(1, 0, None)
    return Placement(tp=t, ep=one, dp=one, pp=one, etp=t, cp=one, side="trainer", leaves=8, leaf_dtype="bf16")


def _install_cpu_shims():
    """The two shims described in the module docstring. Returns the patched pik module."""
    import torch.distributed as dist

    from isoexec.ops.collectives.pik import allreduce as PA
    from isoexec.ops.collectives.pik import plan as PP

    def _tree_reduce_cpu(stacked: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        c = stacked.shape[0]
        if c == 1:
            out.copy_(stacked[0])
            return out
        slots = [stacked[i].clone() for i in range(c)]
        for dst, lhs, rhs in PP.combine_order(c):
            slots[dst] = slots[lhs] + slots[rhs]
        out.copy_(slots[0])
        return out

    PA._tree_reduce = _tree_reduce_cpu

    orig = dist.all_gather_into_tensor

    def _ag_flat(out, inp, group=None, **kw):
        world = dist.get_world_size(group)
        inp = inp.contiguous()
        return orig(out.view(world * inp.shape[0], *inp.shape[1:]), inp, group=group, **kw)

    PA.dist.all_gather_into_tensor = _ag_flat
    return PA


def _body(rank: int, world: int, out: dict) -> None:
    import torch.distributed as dist

    from isoexec.ops.collectives.tp_bytes import (
        make_all_gather,
        make_kv_gather,
        make_tp_copy,
    )

    dist.init_process_group("gloo", rank=rank, world_size=world)
    _install_cpu_shims()
    group = dist.group.WORLD
    pl = _placement(world, rank, group)
    ag = make_all_gather(pl)
    res: dict = {}

    # (1) rank-ordered concat: rank r's block is exactly r*100 + the local column index
    base = torch.arange(T * N, dtype=torch.float32).reshape(T, N)
    want = torch.cat([base + r * 100 for r in range(world)], dim=1)
    x = (base + rank * 100).requires_grad_(True)
    y = ag(x)
    res["concat_rank_order"] = bool(torch.equal(y.detach(), want))
    res["concat_shape"] = list(y.shape)

    # (2) select keeps exactly those rank slots; kv_gather picks this rank's head window
    res["select_is_slot_slice"] = bool(torch.equal(ag(x, select=(LO, HI)).detach(), want[:, LO * N : HI * N]))
    u = rank // 2  # world=4, 2 kv heads -> step 2
    res["kv_gather_head"] = bool(torch.equal(make_kv_gather(pl, 2)(x).detach(), want[:, u * 2 * N : (u + 1) * 2 * N]))

    # (3) the ADJOINT. Every rank feeds ones and weights the gathered output by its own (rank+1), so
    #     rank r's dx is sum over the peers p whose window [LO, HI) contains r of (p+1) -- which is
    #     0 for a rank outside every peer's window, and world*(...) for one inside all of them.
    x2 = torch.ones(T, N, requires_grad=True)
    (ag(x2, select=(LO, HI)) * float(rank + 1)).sum().backward()
    inside = float(sum(p + 1 for p in range(world))) if LO <= rank < HI else 0.0
    res["adjoint_is_the_window_sum"] = bool(torch.equal(x2.grad, torch.full((T, N), inside)))
    res["adjoint_value"] = float(x2.grad[0, 0])

    # (4) tp_copy: view forward, group SUM backward
    tc = make_tp_copy(pl)
    z = torch.full((T, N), float(rank + 1), requires_grad=True)
    coeff = torch.arange(1, T * N + 1, dtype=torch.float32).reshape(T, N)
    (tc(z) * coeff).sum().backward()
    res["tp_copy_backward_is_sum"] = bool(torch.equal(z.grad, coeff * world))
    v = tc(z)
    res["tp_copy_forward_is_view"] = bool(v.data_ptr() == z.data_ptr() and v is not z)
    gs = [torch.empty_like(z.grad) for _ in range(world)]
    dist.all_gather(gs, z.grad.contiguous(), group=group)
    res["tp_copy_backward_rank_identical"] = all(torch.equal(gs[0], g) for g in gs[1:])
    # (5) T == 0: empty on every rank, no collective (a rank-dependent skip would hang here)
    e = torch.zeros(0, N, requires_grad=True)
    o = ag(e, select=(0, 2))
    res["t_zero_shape"] = list(o.shape)
    o.sum().backward()
    res["t_zero_grad_shape"] = list(e.grad.shape)

    out[rank] = res
    dist.barrier(group=group)
    dist.destroy_process_group()


def _run(rank, world, out, addr, port):
    os.environ.update({"MASTER_ADDR": addr, "MASTER_PORT": str(port), "RANK": str(rank), "WORLD_SIZE": str(world)})
    _body(rank, world, out)


@pytest.fixture(scope="module")
def results():
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    ctx = mp.get_context("spawn")
    mgr = ctx.Manager()
    out = mgr.dict()
    procs = [ctx.Process(target=_run, args=(r, WORLD, out, "127.0.0.1", port)) for r in range(WORLD)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=240)
    codes = [p.exitcode for p in procs]
    assert codes == [0] * WORLD, f"worker exit codes {codes}"
    return dict(out)


def test_all_gather_is_the_rank_ordered_concat(results):
    for r, res in results.items():
        assert res["concat_rank_order"], r
        assert res["concat_shape"] == [T, WORLD * N], r


def test_select_is_a_slot_slice_and_kv_gather_picks_this_ranks_head(results):
    for r, res in results.items():
        assert res["select_is_slot_slice"], r
        assert res["kv_gather_head"], r


def test_all_gather_adjoint_sums_exactly_the_peers_that_share_the_window(results):
    """A wrong slot map would put another head's gradient into this head's -- invisible forward."""
    for r, res in results.items():
        expected = float(sum(p + 1 for p in range(WORLD))) if LO <= r < HI else 0.0
        assert res["adjoint_is_the_window_sum"], (r, res["adjoint_value"], expected)
        assert res["adjoint_value"] == expected, (r, res["adjoint_value"], expected)


def test_tp_copy_is_a_view_forward_and_the_group_sum_backward(results):
    for r, res in results.items():
        assert res["tp_copy_forward_is_view"], r
        assert res["tp_copy_backward_is_sum"], r
        assert res["tp_copy_backward_rank_identical"], r


def test_zero_tokens_short_circuits_without_a_collective(results):
    for r, res in results.items():
        assert res["t_zero_shape"] == [0, 2 * N], r
        assert res["t_zero_grad_shape"] == [0, N], r
