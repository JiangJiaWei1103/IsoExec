"""L0 (CPU, two gloo ranks): a PLACED ``nn.Attention`` at cp=2 computes the cp=1 rows, bitwise.

WHY THIS FILE EXISTS BESIDE ``ops/collectives/tests/test_cp_gather_cpu.py``

That file proves the WIRE: hand ``make_cp_attention_core`` an inner core and the gather restores the
global stream, the kept rows are the cp=1 rows, and the adjoint is the sum of the two contributors.
It proves nothing about whether anything in the fleet actually installs it.

This file proves the INSTALLATION, which is the half the component tier owns. Both sides are a real
``nn.Attention``, built from ONE description (``_fixtures.spec``) so the case cannot drift into
comparing two different rows, carrying the SAME weights, and placed through the ordinary
``nn.place`` walk -- one at cp=1 over the whole packed batch, one at cp=2 over this rank's zigzag
half. The claim is the one context parallelism means: not "close", not "converges", but that the
rows this rank keeps are BIT FOR BIT the rows the cp=1 module computed for the same tokens.

WHAT THE HOST OWES, AND WHY IT IS SPELLED OUT HERE

The seam gathers inside itself, so the component's own token count is this rank's LOCAL count on
both sides of it. What the component cannot supply for itself is the ``SequenceContext``, and the
two halves of it are exactly the two things ``runtimes/megatron/host.py::
_context_parallel_sequence_context`` builds: ``cu_seqlens`` stays the GLOBAL packed boundaries (the
gather permutes into that stream, so anything else would cut the wrong sequences), while
``positions`` are each LOCAL token's position inside its own sequence (the rope angle table is read
at the token's true position, not at its index in this rank's slice). Getting either wrong is
silent -- attention keeps running and returns numbers -- so both are stated here by construction
and the bit comparison is what judges them.

THE COMPARISON IS ON BIT PATTERNS, not ``allclose``. ``_fixtures.bits`` reads the integer view, so
``-0.0`` against ``+0.0`` and one NaN payload against another are differences this can see, which
is what a rounding-schedule change produces and what a float equality would pass.

WHAT THIS DOES NOT CLAIM. The gradients. The adjoint is proved one tier down, in float64 over the
same layout (``test_cp_gather_cpu.py::gradients_match_cp1``, ``gather_adjoint_is_the_group_sum_of_
own_rows``), and restating it here in bf16 would be a weaker claim wearing a stronger file's name.
Nothing here ran on a GPU: gloo carries the two ranks, and the arch is pinned to the
non-accelerator arm so both sides resolve ``ops/reference.py`` -- the same pin this folder's
``conftest.py`` applies, restated in the child because a spawned process runs no fixture.
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
import os
import time

import pytest
import torch

from isoexec.ops.table import OpTable

WORLD = 2
#: Two packed sequences of 8 and 12 tokens. Both are multiples of ``2*cp`` = 4, which is what the
#: zigzag cut requires and what the worker's own padding guarantees
#: (``cp_layout._chunk_sizes`` refuses anything else rather than padding it here).
CU = [0, 8, 20]
SEED = 11


def _placement(cp: int, rank: int, group):
    from isoexec.schema import Axis, Placement

    one = Axis(1, 0, None)
    return Placement(
        tp=one, ep=one, dp=one, pp=one, etp=one,
        cp=Axis(cp, rank, group) if cp > 1 else one,
        side="trainer", leaves=8,
    )


def _global_positions():
    return torch.cat([torch.arange(b - a) for a, b in itertools.pairwise(CU)]).to(torch.int64)


def _body(rank: int, world: int, out: dict) -> None:
    import torch.distributed as dist

    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    # The same pin this folder's conftest applies; a spawned child runs no fixture, and without it
    # both sides would resolve the sm90 kernels on an H100 box and fail on CPU tensors.
    _dispatch.ARCH = NON_ACCELERATOR_ARCH

    from isoexec.nn import place
    from isoexec.ops.collectives.cp_layout import local_positions, local_to_global
    from isoexec.schema import make_sequence_context

    from . import _fixtures as F

    dist.init_process_group("gloo", rank=rank, world_size=world)
    group = dist.group.WORLD
    res: dict = {}

    row = F.spec()
    reference = F.component(row, device="cpu")
    contextual = F.component(row, device="cpu")
    F.mirror_weights(reference, contextual, seed=SEED)
    place(reference, _placement(1, 0, None), prefix=F.SITE, op_table=OpTable(mode="reference"))
    place(contextual, _placement(world, rank, group), prefix=F.SITE, op_table=OpTable(mode="reference"))

    # (1) the installation: the cp=2 module resolves the gather, the cp=1 module records no movement
    gather = contextual.slots.resolved()["cp_gather"]
    res["cp2_resolves_the_gather"] = (gather.op, gather.impl, dict(gather.inputs)) == (
        "collectives.cp_gather", "all_gather_unzigzag_fwd_sum_rs_bwd", {"cp": world}
    )
    res["cp1_resolves_no_movement"] = reference.slots.resolved()["cp_gather"].impl == "none"
    res["the_core_that_runs_is_the_wrapped_one"] = (
        contextual.slots.resolved()["core"].fn.cp_layout == "gather_full_keep_owned"
    )
    res["the_cores_name_the_same_kernel"] = (
        contextual.slots.resolved()["core"].impl == reference.slots.resolved()["core"].impl
    )

    # (2) the numbers. One input, one set of weights; the cp rank sees only its own rows.
    total = CU[-1]
    gen = torch.Generator().manual_seed(SEED + 1)
    x = torch.randn(total, F.HIDDEN, generator=gen, dtype=torch.float32).to(torch.bfloat16)
    mine = local_to_global(CU, world, rank)
    cu = torch.tensor(CU, dtype=torch.int32)
    max_q = max(b - a for a, b in itertools.pairwise(CU))

    with torch.no_grad():
        whole = reference(x, make_sequence_context(_global_positions(), cu, max_q=max_q))
        # The host's two halves: GLOBAL boundaries, LOCAL positions.
        local_seq = make_sequence_context(
            torch.tensor(local_positions(CU, world, rank), dtype=torch.int64), cu, max_q=max_q
        )
        part = contextual(x[mine], local_seq)

    res["local_row_count"] = int(part.shape[0])
    res["expected_row_count"] = len(mine)
    res["cp2_rows_are_the_cp1_rows_bitwise"] = bool(torch.equal(F.bits(part), F.bits(whole[mine])))
    # Not vacuous: this rank must NOT hold every row, or "the rows it keeps" is the whole batch.
    res["the_cut_is_real"] = 0 < len(mine) < total
    # Nor may the comparison pass by both sides being zero or constant.
    res["the_output_varies"] = bool(part.to(torch.float32).std() > 0)
    with torch.no_grad():
        again = contextual(x[mine], local_seq)
    res["repeatable"] = bool(torch.equal(F.bits(part), F.bits(again)))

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
    out = ctx.Manager().dict()
    procs = [ctx.Process(target=_run, args=(r, WORLD, out, "127.0.0.1", port)) for r in range(WORLD)]
    # One deadline for the world, and stragglers are killed rather than joined one at a time. The
    # per-process `join(timeout=600)` this replaces made a worker that dies inside the collective
    # cost the gate ten minutes PER RANK before the exitcode assertion, and left the survivors
    # running after it -- the shape `runtimes/tests/test_ep_empty_owner_cpu.py` already avoids.
    try:
        for p in procs:
            p.start()
        deadline = time.monotonic() + 180
        for p in procs:
            p.join(timeout=max(0, deadline - time.monotonic()))
        assert not any(p.is_alive() for p in procs), "the cp=2 gloo world timed out"
        assert [p.exitcode for p in procs] == [0] * WORLD
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            if p.pid is not None:
                p.join(timeout=5)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=5)
    return dict(out)


CLAIMS = (
    "cp2_resolves_the_gather",
    "cp1_resolves_no_movement",
    "the_core_that_runs_is_the_wrapped_one",
    "the_cores_name_the_same_kernel",
    "cp2_rows_are_the_cp1_rows_bitwise",
    "the_cut_is_real",
    "the_output_varies",
    "repeatable",
)


@pytest.mark.parametrize("claim", CLAIMS)
def test_a_placed_attention_row_under_context_parallelism(results, claim):
    assert sorted(results) == list(range(WORLD))
    for rank, res in results.items():
        assert res[claim], (claim, rank)


def test_the_two_ranks_between_them_hold_every_token_exactly_once(results):
    """The other half of ``the_cut_is_real``: a claim about "this rank's rows" is only a claim about
    the batch if the ranks tile it. ``cp_layout.gathered_to_global`` refuses a layout that does not,
    and this is that refusal read back from the live run."""
    assert sum(res["local_row_count"] for res in results.values()) == CU[-1]
    for res in results.values():
        assert res["local_row_count"] == res["expected_row_count"] == CU[-1] // WORLD


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
