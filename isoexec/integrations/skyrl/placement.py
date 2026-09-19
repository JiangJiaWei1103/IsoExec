"""Pure validation of colocated trainer/engine GPU pairing."""

from collections import Counter
from isoexec.checks import Refusal


def pair_colocated_destinations(trainer_uuids, reports, *, tp, ep, dp, pp, num_engines):
    """Resolve the engine on each trainer GPU, independent of server/executor list order.

    Spare trainers in asymmetric colocation still enter extraction collectives. They repeat a
    verified destination from the engine prefix; no engine opens those spare GPU handles.
    """

    def refuse(reason):
        raise Refusal(f"weight_sync.destination: {reason}")

    if (
        not trainer_uuids
        or any(not isinstance(u, str) or not u for u in trainer_uuids)
        or len(set(trainer_uuids)) != len(trainer_uuids)
    ):
        refuse("trainer GPU UUIDs must be nonempty and unique")
    if ep > 1 and (dp <= 1 or ep != dp * tp or pp != 1):
        refuse("engine EP requires DP > 1, EP = DP x TP, and PP = 1")
    if not isinstance(reports, dict) or len(reports) != num_engines * dp:
        refuse("missing or extra DP server reports")
    by_uuid, owners = {}, Counter()
    for server, workers in reports.items():
        if not isinstance(workers, list) or len(workers) != tp * pp:
            refuse(f"{server}: expected {tp * pp} worker reports")
        server_owners, dp_ranks = set(), set()
        for worker in workers:
            if not isinstance(worker, dict):
                refuse(f"{server}: malformed worker report")
            uuid, dst, stage = worker.get("gpu_uuid"), worker.get("destination"), worker.get("pp")
            if not isinstance(uuid, str) or not uuid or uuid in by_uuid:
                refuse(f"duplicate or missing engine GPU UUID {uuid!r}")
            if not isinstance(dst, dict) or set(dst) != {"tp", "ep"}:
                refuse(f"{server}: missing TP/EP identity")
            # Check types/ranges without accepting bools or coercing string ranks.
            for axis, size in (("tp", tp), ("ep", ep), ("pp", pp)):
                pair = stage if axis == "pp" else dst[axis]
                if (
                    not isinstance(pair, (list, tuple))
                    or len(pair) != 2
                    or any(type(v) is not int for v in pair)
                    or pair[1] != size
                    or not 0 <= pair[0] < size
                ):
                    refuse(f"{server}: invalid {axis} rank/size {pair!r}, expected size {size}")
            tr, er, pr = dst["tp"][0], dst["ep"][0], stage[0]
            if ep > 1 and er % tp != tr:
                refuse(f"{server}: EP rank {er} is not DP-major/TP-minor for TP rank {tr}")
            server_owners.add((pr, tr))
            dp_ranks.add(er // tp if ep > 1 else 0)
            owners[er] += 1
            by_uuid[uuid] = {axis: list(dst[axis]) for axis in ("tp", "ep")}
        if len(server_owners) != tp * pp or len(dp_ranks) != 1:
            refuse(f"{server}: duplicate TP/PP worker or inconsistent DP rank")
    if ep > 1 and owners != Counter({r: num_engines for r in range(ep)}):
        refuse("engine EP owners do not cover every destination exactly once per engine")
    count = num_engines * dp * tp * pp
    if set(by_uuid) != set(trainer_uuids[:count]):
        refuse("engine GPUs must match the colocated trainer GPU prefix exactly")
    return [
        by_uuid[uuid] if uuid in by_uuid else by_uuid[trainer_uuids[r % count]] for r, uuid in enumerate(trainer_uuids)
    ]
