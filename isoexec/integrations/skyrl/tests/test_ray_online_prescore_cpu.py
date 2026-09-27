"""L0 (CPU) -- ``PrescoreCollector`` over the REAL Ray actor transport, not a stand-in.

``test_online_prescore_cpu.py`` drives the same state machine through a hand-written ``LocalActor``
that forwards ``.remote(...)`` to a direct call in this process. That is the right shape for the
gate's logic, and it is blind to exactly one class of defect: anything that only appears when the
collector's arguments and return values cross a process boundary. ``PrescorePlan``,
``PrescoreReport``, ``RowIdentity`` and ``ComparedShard`` are frozen dataclasses that Ray must
pickle both ways, the collector runs as a real serial actor rather than as reentrant local calls,
and the participants race for ``preflight``/``preflight_status`` from separate workers. This module
is the only place any of that is witnessed.

It used to be ``ray_online_prescore_cpu.py``: a ``main()`` script that ``python_files`` never
matched, so it was collected by nothing and run by no one.

THIS TEST NEVER JOINS AN AMBIENT CLUSTER. On a node that is already running Ray -- which is the
normal case for a training box, and is the case this file was recovered on -- ``ray.init()`` reads
``/tmp/ray/ray_current_cluster`` and ATTACHES to that cluster, so a test would submit its actor
into somebody's live training job. ``address="local"`` is what forbids that: it always starts a
fresh, private instance. The private ``_temp_dir`` keeps this instance's sockets and logs out of
the shared ``/tmp/ray`` tree, and ``num_gpus=0`` keeps it off the accelerators.
"""

from __future__ import annotations

import dataclasses
import shutil
import tempfile
import time

import pytest

from isoexec.checks.prescore import ComparedShard, PrescorePlan, PrescoreReport, RowIdentity
from isoexec.integrations.skyrl.online_prescore import PrescoreCollector

ray = pytest.importorskip("ray", reason="UNWITNESSED: the multi-process Ray transport for PrescoreCollector")

TP = 2
VOCAB = 8
#: Each participant compares a contiguous quarter-open slice of the row; together they tile ``VOCAB``.
SHARD = VOCAB // TP


@ray.remote(num_cpus=0)
def participant(collector, plan, tp_rank):
    """One TP rank: preflight, wait for the whole group, then report its compared slice."""
    row = plan.calls[0][0]
    base = PrescoreReport(
        plan.id,
        "ray-probe:00000000000000000001",
        1,
        0,
        (0, 0, 0, tp_rank),
        (1, 1, 1, TP),
        (row,),
        (),
        False,
    )
    ray.get(collector.preflight.remote(base), timeout=60)
    deadline = time.monotonic() + 60
    while True:
        status = ray.get(collector.preflight_status.remote(plan.id, 0), timeout=60)
        if status.get("error"):
            raise RuntimeError(status["error"])
        if status.get("ready"):
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"preflight timeout: {status}")
        time.sleep(0.02)
    start, stop = tp_rank * SHARD, (tp_rank + 1) * SHARD
    ray.get(
        collector.report.remote(
            dataclasses.replace(base, shards=(ComparedShard(row, start, stop, SHARD),), completed=True)
        ),
        timeout=60,
    )
    return status


@pytest.fixture(scope="module")
def private_ray():
    """A fresh, private, CPU-only Ray instance -- never the ambient cluster (see the module docstring)."""
    if ray.is_initialized():
        pytest.skip("UNWITNESSED: Ray was already initialized in this process; refusing to reuse it")
    # Short path on purpose: Ray's worker sockets are AF_UNIX, whose sun_path caps at ~107 bytes.
    temp_dir = tempfile.mkdtemp(prefix="rayix-")
    try:
        ray.init(
            address="local",  # never read /tmp/ray/ray_current_cluster; always a new instance
            num_cpus=TP,
            num_gpus=0,
            object_store_memory=128 * 1024 * 1024,
            include_dashboard=False,
            log_to_driver=False,
            configure_logging=False,
            _temp_dir=temp_dir,
        )
    except Exception as e:  # noqa: BLE001 -- a box that cannot host a private instance is not a failure
        shutil.rmtree(temp_dir, ignore_errors=True)
        pytest.skip(f"UNWITNESSED: cannot start a private Ray instance here ({type(e).__name__}: {e})")
    try:
        yield
    finally:
        ray.shutdown()
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_the_collector_tiles_one_row_across_two_ray_worker_processes(private_ray):
    """Two real Ray workers preflight, are released together, and their slices finalize as one row."""
    remote_collector = ray.remote(num_cpus=0, max_restarts=0, max_task_retries=0)(PrescoreCollector)
    collector = remote_collector.remote()
    row = RowIdentity(7, 0, 3, (10, 11))
    plan = PrescorePlan("ray-transport", 1, 1, VOCAB, ((row,),))

    assert ray.get(collector.begin.remote(plan), timeout=60) == plan.id

    statuses = ray.get([participant.remote(collector, plan, rank) for rank in range(TP)], timeout=60)
    # Every rank observed the barrier open, which only happens once ALL of them had preflighted.
    assert all(status["ready"] for status in statuses)

    receipt = ray.get(collector.finalize.remote(plan.id), timeout=60)
    assert receipt["rows"] == 1
    assert receipt["compared_elements"] == VOCAB
    assert receipt["participant_completions"] == TP


def test_finalize_refuses_a_plan_whose_participants_never_reported(private_ray):
    """The barrier is load-bearing: a plan nobody completed must not finalize as if it had.

    Without this, the test above would still pass against a collector that finalized unconditionally,
    and the whole transport witness would be vacuous.
    """
    collector = ray.remote(num_cpus=0, max_restarts=0, max_task_retries=0)(PrescoreCollector).remote()
    row = RowIdentity(1, 0, 0, (5,))
    plan = PrescorePlan("ray-transport-empty", 1, 1, VOCAB, ((row,),))
    assert ray.get(collector.begin.remote(plan), timeout=60) == plan.id

    with pytest.raises(ray.exceptions.RayTaskError, match="prescore.coverage"):
        ray.get(collector.finalize.remote(plan.id), timeout=60)
