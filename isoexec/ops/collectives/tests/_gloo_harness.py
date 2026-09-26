"""One spawned gloo world per module, shared by the three CPU wire tests.

``test_tp_bytes_cpu.py``, ``test_seq_parallel_cpu.py`` and ``test_cp_gather_cpu.py`` each state a
dozen-odd claims about one collective, and each claim has to be checked on every rank. Spawning a
world per claim would cost one cold ``torch`` import per rank per claim, so instead the world runs
once, each rank writes a ``{claim: bool}`` dict into a shared ``Manager`` dict, and each claim is
its own collected test reading that dict. A failure still names one claim and one rank.

WHY A FILE RENDEZVOUS AND NOT A PORT. Two of the three used to pick a port by binding a socket to
``:0``, reading the number back and closing it. Between that close and rank 0's bind, any other job
on this shared node can take the port -- and the module then fails on another process's luck rather
than on anything it asserts. ``file://`` cannot race: the path is in this test's own tmpdir.
"""

from __future__ import annotations

import multiprocessing as mp


def run_world(body, *, world: int, rendezvous, timeout_s: int = 240) -> dict:
    """Spawn ``world`` ranks running ``body(rank, world, out, init_method)`` and return ``{rank: res}``.

    ``body`` initialises its own process group from ``init_method`` -- the gloo shims each of these
    modules installs have to be in place before the first collective, and only the body knows
    which.
    """
    ctx = mp.get_context("spawn")
    out = ctx.Manager().dict()
    init_method = f"file://{rendezvous}"
    procs = [ctx.Process(target=body, args=(rank, world, out, init_method)) for rank in range(world)]
    try:
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=timeout_s)
        codes = [p.exitcode for p in procs]
        assert codes == [0] * world, f"worker exit codes {codes}"
        results = dict(out)
        # A rank that exited 0 having written nothing would make every claim an empty loop.
        assert sorted(results) == list(range(world)), f"ranks that reported: {sorted(results)}"
        return results
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(5)


def assert_claim(results: dict, claim: str, world: int) -> None:
    """``claim`` holds on every rank. A missing rank is a failure, not an empty loop."""
    assert sorted(results) == list(range(world)), f"ranks that reported: {sorted(results)}"
    for rank, res in results.items():
        assert res[claim], (claim, rank)
