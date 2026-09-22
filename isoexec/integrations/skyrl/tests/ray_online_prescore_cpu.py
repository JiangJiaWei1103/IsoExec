"""Explicit local-Ray transport probe; run directly, never on a PSC login node."""

import time

import ray

from isoexec.checks.prescore import ComparedShard, PrescorePlan, PrescoreReport, RowIdentity
from isoexec.integrations.skyrl.online_prescore import PrescoreCollector


@ray.remote
def participant(collector, plan, tp_rank):
    row = plan.calls[0][0]
    base = PrescoreReport(
        plan.id, "ray-probe:00000000000000000001", 1, 0,
        (0, 0, 0, tp_rank), (1, 1, 1, 2), (row,), (), False,
    )
    ray.get(collector.preflight.remote(base))
    deadline = time.monotonic() + 30
    while True:
        status = ray.get(collector.preflight_status.remote(plan.id, 0))
        if status.get("error"):
            raise RuntimeError(status["error"])
        if status.get("ready"):
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"preflight timeout: {status}")
        time.sleep(0.02)
    start, stop = tp_rank * 4, (tp_rank + 1) * 4
    ray.get(collector.report.remote(PrescoreReport(
        **{**base.__dict__, "shards": (ComparedShard(row, start, stop, 4),), "completed": True}
    )))
    return status


def main():
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    try:
        remote_collector = ray.remote(num_cpus=0, max_restarts=0, max_task_retries=0)(PrescoreCollector)
        collector = remote_collector.remote()
        row = RowIdentity(7, 0, 3, (10, 11))
        plan = PrescorePlan("ray-transport", 1, 1, 8, ((row,),))
        assert ray.get(collector.begin.remote(plan)) == plan.id
        statuses = ray.get([participant.remote(collector, plan, rank) for rank in range(2)])
        assert all(status["ready"] for status in statuses)
        receipt = ray.get(collector.finalize.remote(plan.id))
        assert receipt["rows"] == 1 and receipt["compared_elements"] == 8
        assert receipt["participant_completions"] == 2
        print({"status": "PASS", "receipt": receipt})
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
