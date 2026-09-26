"""``CrossEPGather``'s destination-sliced all-to-all must deliver the SAME BITS as the all-gather.

The class used to ``all_gather_into_tensor`` the whole logical expert from every EP rank and then
throw away every part of it the destination shard does not want. At the production shape (trainer
EP=8, engine TP=8) that is 8x the bytes the IPC transport actually ships -- 512 MiB per (layer,
role) group, 120 groups, 60 GiB per rank per sync on an EP group the recipe pins to one NCCL
channel, to deliver 7.5 GiB.

Slicing to each destination BEFORE the exchange is pure index selection plus a copy, so it must be
bit-preserving. These tests run a real 4-rank gloo group on CPU and compare, expert by expert, the
tensor the new transport emits against the tensor the old one produced -- including a strided
(Megatron ``stride=2``) destination axis, a replicated (below-``units``) destination that must fall
back to the all-gather, and a permuted rank->destination map that a hardcoded identity would fail.

ALL FOUR CLAIMS SHARE ONE 4-RANK WORLD. Each used to spawn its own from a bind/close free-port
probe, which races every other job on this node between the probe and rank 0's bind; the file
rendezvous below cannot race, and the four jobs run in sequence inside the one world.
"""

from __future__ import annotations

import time
import traceback

import pytest
import torch
import torch.multiprocessing as mp

from isoexec.runtimes.parallel import (
    LocalSpec,
    colwise_ranges,
    ranges_extent,
)
from isoexec.schema import (
    Axis,
    Placement,
    col,
    expert,
    row,
)
from isoexec.sync import weights as S

WORLD = 4
NS = "lm.layers.0"
NUM_EXPERTS = 8  # 2 per EP rank at WORLD=4

# role -> (full shape, destination ShardAxis). `flat` is the replicated case: 2 units below tp=4.
ROLES = {
    "gate": ((8, 6), col()),
    "down": ((6, 8), row()),
    "strided": ((8, 6), col(stride=2)),
    # 2 units over tp=4: each destination holds a WHOLE unit, so the exchange is still a strict
    # subset (duplicated across pairs of destinations) and the all-to-all still applies.
    "units": ((4, 6), col(units=2)),
    # 1 unit over tp=4: every destination holds the WHOLE tensor. There is no slice to send, so
    # this one must fall back to the all-gather rather than exchange ragged splits.
    "flat": ((4, 6), col(units=1)),
}

DST_MAPS = {"identity": [0, 1, 2, 3], "permuted": [2, 0, 3, 1]}
JOBS = (*(f"a2a-{name}" for name in DST_MAPS), "full-refuses", "full-revisit")


def _name(e: int, role: str) -> str:
    return f"{NS}.mlp.experts.{e}.{role}"


def _truth(e: int, role: str) -> torch.Tensor:
    """The global value of expert ``e``'s ``role`` tensor -- known to every rank, held by one."""
    shape = ROLES[role][0]
    # NOT hash(role): PYTHONHASHSEED is randomized per process, and every rank must agree.
    g = torch.Generator().manual_seed(1000 * e + sorted(ROLES).index(role))
    return torch.randn(*shape, generator=g)


def _src_spec(e: int, role: str, held: bool) -> LocalSpec:
    shape = ROLES[role][0]
    return LocalSpec(
        name=_name(e, role),
        full_shape=shape,
        axis=expert(),
        dim=None,
        ranges=((0, shape[0]),),
        dtype="fp32",
        tp=1,
        expert_id=e,
        ep_local=held,
    )


def _dst_spec(e: int, role: str, dst_tp: int, dst_rank: int) -> LocalSpec:
    shape, axis = ROLES[role]
    return LocalSpec(
        name=_name(e, role),
        full_shape=shape,
        axis=axis,
        dim=axis.dim,
        ranges=colwise_ranges(
            shape[axis.dim],
            dst_tp,
            dst_rank,
            stride=axis.stride,
            units=axis.units,
            below_units="replicate",
        ),
        dtype="fp32",
        tp=dst_tp,
        stride=axis.stride,
        units=axis.units,
        # Decision 1 is a per-tensor field since M4, and ``ranges_for`` refuses without it. This is
        # an ENGINE destination (the vLLM host at TP=4), so a granule below TP replicates.
        policy=("replicate" if (axis.units is not None and axis.units < dst_tp) else None),
        expert_id=e,
    )


class _StubModel:
    """The three attributes ``CrossEPGather`` reads off a sharded model, and nothing else."""

    def __init__(self, ep_rank: int, ep: int):
        lo = ep_rank * (NUM_EXPERTS // ep)
        hi = lo + NUM_EXPERTS // ep
        self.shard_plan = {_name(e, r): _src_spec(e, r, lo <= e < hi) for r in ROLES for e in range(NUM_EXPERTS)}
        # A non-held expert is NOT a parameter at all since M4 (shard_meta unregisters it); it is
        # the PLAN that still carries its row, which is what CrossEPGather counts the group off.
        self._params = {_name(e, r): _truth(e, r) for r in ROLES for e in range(lo, hi)}
        self.range = (lo, hi)

    def named_parameters(self):
        return list(self._params.items())


def _placement(rank: int, ep: int, group) -> Placement:
    # EP>1 runs at ETP=1: each expert whole on its owner.
    one = Axis(1, 0, None)
    return Placement(
        tp=one,
        ep=Axis(ep, rank, group),
        dp=Axis(ep, rank, None),
        pp=one,
        etp=one,
        cp=one,
        side="trainer",
        leaves=1,
    )


def _a2a(rank: int, world: int, dst_map: list[int]) -> dict:
    import torch.distributed as dist

    model = _StubModel(rank, world)
    placement = _placement(rank, world, dist.group.WORLD)
    my_dst = dst_map[rank]
    dst_plan = {_name(e, r): _dst_spec(e, r, world, my_dst) for r in ROLES for e in range(NUM_EXPERTS)}

    sliced = S.CrossEPGather(model, placement, dst_plan=dst_plan, dst_rank=my_dst)
    reference = S.CrossEPGather(model, placement)  # the old, unconditional all-gather

    # Walk every expert of every group in a fixed order on every rank, exactly as extract_weights
    # does, so both objects see the same schedule.
    mismatch = []
    for role in ROLES:
        for e in range(NUM_EXPERTS):
            d = dst_plan[_name(e, role)]
            got = sliced.emit(NS, role, e, d)
            full = reference.full(NS, role, e)
            want = d.slice(full).contiguous() if d.sharded else full
            if got.shape != want.shape or not torch.equal(got, want):
                mismatch.append((role, e, tuple(got.shape), tuple(want.shape)))
            # ... and against the truth, independently of either transport.
            truth = _truth(e, role)
            if not torch.equal(want, d.slice(truth).contiguous() if d.sharded else truth):
                mismatch.append((role, e, "truth", None))

    return dict(
        rank=rank,
        my_dst=my_dst,
        mismatch=mismatch,
        a2a_groups=sliced.a2a_groups,
        collectives=sliced.collectives,
        sliced_bytes=sliced.gathered_bytes,
        reference_bytes=reference.gathered_bytes,
        sliced_wire=sliced.exchanged_bytes,
        reference_wire=reference.exchanged_bytes,
        cache_after=len(sliced._cache),
        ref_cache_after=len(reference._cache),
    )


def _refuse(rank: int, world: int) -> str:
    """`full()` must not silently hand back a shard: the full expert was never moved."""
    import torch.distributed as dist

    model = _StubModel(rank, world)
    dst_plan = {_name(e, r): _dst_spec(e, r, world, rank) for r in ROLES for e in range(NUM_EXPERTS)}
    g = S.CrossEPGather(model, _placement(rank, world, dist.group.WORLD), dst_plan=dst_plan, dst_rank=rank)
    try:
        g.full(NS, "gate", 0)
    except Exception as exc:  # noqa: BLE001 - the refusal IS the result
        return str(exc)
    return "NO REFUSAL"


def _revisit(rank: int, world: int) -> dict:
    """The smoke gate's access pattern: walk THIS rank's held range, then re-read expert 0.

    Ranks reach different expert ids, so any eviction policy keyed on "the last expert of the
    group" would retire the group on the LAST EP rank only, and its re-read would issue a
    collective no other rank issues. That is a hang, not a wrong answer, so the check is the
    per-rank collective COUNT -- it has to be identical on every rank.
    """
    import torch.distributed as dist

    from isoexec.runtimes.parallel import expert_range

    model = _StubModel(rank, world)
    g = S.CrossEPGather(model, _placement(rank, world, dist.group.WORLD))
    bitwise = 0
    lo, hi = expert_range(NUM_EXPERTS, world, rank)
    for role in ("gate", "down"):
        for e in range(lo, hi):
            bitwise += int(torch.equal(g.full(NS, role, e), _truth(e, role)))
        bitwise += int(torch.equal(g.full(NS, role, 0), _truth(0, role)))
    return {"rank": rank, "collectives": g.collectives, "bitwise": bitwise}


def _job(rank: int, world: int, job: str):
    if job.startswith("a2a-"):
        return _a2a(rank, world, DST_MAPS[job[len("a2a-") :]])
    if job == "full-refuses":
        return _refuse(rank, world)
    return _revisit(rank, world)


def _worker(rank: int, world: int, store: str, out) -> None:  # pragma: no cover - child
    import torch.distributed as dist
    from datetime import timedelta

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world, timeout=timedelta(seconds=60)
    )
    try:
        halted = None
        for job in JOBS:
            if halted:
                out[(rank, job)] = ("error", halted)
                continue
            try:
                out[(rank, job)] = ("ok", _job(rank, world, job))
                failed = 0
            except BaseException:  # noqa: BLE001 - reported to the parent, not swallowed
                out[(rank, job)] = ("error", traceback.format_exc())
                failed = 1
            flag = torch.tensor([failed])
            try:
                dist.all_reduce(flag)
            except BaseException as exc:  # noqa: BLE001
                out[(rank, job)] = ("error", f"the world desynchronised after this job: {exc!r}")
                flag = torch.tensor([1])
            if int(flag):
                halted = f"not run: job {job!r} failed on some rank and the world was stopped"
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    # A file rendezvous: a bind/close "free port" probe races other jobs before rank 0 starts,
    # which is how this file came to fail under load rather than because of what it asserts.
    store = str(tmp_path_factory.mktemp("cross-ep-rendezvous") / "store")
    ctx = mp.get_context("spawn")
    manager = ctx.Manager()
    out = manager.dict()
    procs = [ctx.Process(target=_worker, args=(r, WORLD, store, out)) for r in range(WORLD)]
    try:
        for p in procs:
            p.start()
        deadline = time.monotonic() + 300
        for p in procs:
            p.join(timeout=max(0, deadline - time.monotonic()))
        yield {
            "results": dict(out),
            "codes": [p.exitcode for p in procs],
            "alive": [p.is_alive() for p in procs],
        }
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(5)


def _payloads(world, job):
    """Every rank's result for ``job``, in rank order, failing on the first recorded error."""
    got = []
    for rank in range(WORLD):
        assert (rank, job) in world["results"], f"rank {rank} recorded no result for {job!r}"
        status, payload = world["results"][(rank, job)]
        assert status == "ok", payload
        got.append(payload)
    return got


def test_the_four_rank_world_started_and_exited_cleanly(world):
    assert not any(world["alive"]), "the cross-EP gloo world timed out"
    assert world["codes"] == [0] * WORLD, world["codes"]


@pytest.mark.parametrize("dst_map_name", list(DST_MAPS), ids=list(DST_MAPS))
def test_destination_sliced_all_to_all_is_bit_identical_to_the_all_gather(world, dst_map_name):
    dst_map = DST_MAPS[dst_map_name]
    results = sorted(_payloads(world, f"a2a-{dst_map_name}"), key=lambda r: r["rank"])
    assert [r["mismatch"] for r in results] == [[]] * WORLD
    assert [r["my_dst"] for r in results] == dst_map

    per = NUM_EXPERTS // WORLD
    for r in results:
        # Four of the five roles shard at the destination and take the all-to-all; `flat`
        # replicates the whole tensor onto every destination and must fall back.
        assert r["a2a_groups"] == 4, r
        assert r["collectives"] == 5, r
        # The byte counts are ANALYTIC, not a fudge: the buffer each transport allocates is
        # ep * per * (whole expert) for the all-gather and ep * per * (destination shard) for the
        # all-to-all, and only (ep-1)/ep of either crosses the wire.
        ref = sliced = 0
        for role, (shape, axis) in ROLES.items():
            elems = 1
            for x in shape:
                elems *= x
            extent = ranges_extent(
                colwise_ranges(
                    shape[axis.dim],
                    WORLD,
                    r["my_dst"],
                    stride=axis.stride,
                    units=axis.units,
                    below_units="replicate",
                )
            )
            ref += WORLD * per * elems * 4
            sliced += WORLD * per * (elems // shape[axis.dim] * extent) * 4
        assert (r["reference_bytes"], r["sliced_bytes"]) == (ref, sliced), r
        assert r["reference_wire"] == ref // WORLD * (WORLD - 1), r
        assert r["sliced_wire"] == sliced // WORLD * (WORLD - 1), r
        # `emit` retired every group on its last expert; `full` keeps the layer's groups, which
        # is what makes a revisit safe (see test_full_revisiting_an_expert_issues_no_extra_collective)
        assert r["cache_after"] == 0, r
        assert r["ref_cache_after"] == len(ROLES), r


def test_full_refuses_on_a_destination_sliced_group(world):
    msgs = _payloads(world, "full-refuses")
    assert all("destination-sliced" in m for m in msgs), msgs


def test_full_revisiting_an_expert_issues_no_extra_collective(world):
    got = sorted(_payloads(world, "full-revisit"), key=lambda d: d["rank"])
    assert {d["collectives"] for d in got} == {2}, got  # one per (layer, role) group, on every rank
    assert {d["bitwise"] for d in got} == {2 * (NUM_EXPERTS // WORLD) + 2}, got
