"""Projection rules shared by serving runtimes."""

from isoexec.schema import ShardAxis

from .errors import ProjectionError
from .parallel import ShardError, colwise_ranges, ranges_extent


def divide_sharded(n: int, tp: int, shard: ShardAxis) -> int:
    """Compute a local dimension using the same split or unit-replication policy as sharding."""
    if tp < 1:
        raise ProjectionError(f"tp must be >= 1, got {tp}")
    if shard.kind == "replicated" or tp == 1:
        return n
    try:
        return ranges_extent(colwise_ranges(n, tp, 0, stride=shard.stride, units=shard.units, below_units="replicate"))
    except ShardError as exc:
        raise ProjectionError(str(exc)) from exc
