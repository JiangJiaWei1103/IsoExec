"""The whole model's weight stream on every pipeline rank.

``api.weights`` yields this rank's stage: after ``_slice_stage`` a pipeline stage holds only its own
rows, and the sync layer's collectives span the TP/EP groups, never the pipeline. A single sender
(trainer rank 0 for the NCCL broadcast; the rank whose GPU the colocated engine opens for CUDA IPC)
therefore never sees the other stages' tensors. ``pipeline_gathered_weights`` closes that gap
without changing any byte: every stage advertises ``api.weights_metadata`` over the pipeline group,
the ranks walk the stages in order, and each tensor is broadcast from the stage that owns it, so
every pipeline rank yields the identical full stream in the identical order (and computes the same
digest), exactly as the TP ranks of one stage already do.
"""

from __future__ import annotations

import os
from typing import Any, Iterable, Iterator, Sequence

import torch

from ..runtimes.parallel import ShardError

Meta = tuple[str, str, list[int]]


def stage_schedule(metadata_by_stage: Sequence[Sequence[Meta]]) -> list[tuple[int, str, str, list[int]]]:
    """Flatten per-stage ``(name, dtype, shape)`` advertisements into the lockstep broadcast order:
    stage 0's stream, then stage 1's, ... -- each in the order its ``api.weights`` yields. A name
    advertised by two stages refuses (a tied alias emitted twice would double-count the digest)."""
    seen: dict[str, int] = {}
    out: list[tuple[int, str, str, list[int]]] = []
    for stage, metas in enumerate(metadata_by_stage):
        for name, dtype, shape in metas:
            if name in seen:
                raise ShardError(f"pipeline gather: {name!r} advertised by stages {seen[name]} and {stage}")
            seen[name] = stage
            out.append((stage, str(name), str(dtype), [int(d) for d in shape]))
    return out


def destination_identity(dst) -> tuple[int, ...]:
    """The layout facts ``api.weights`` cuts a tensor by: the destination's TP, EP and expert-TP rank."""
    return tuple(
        int(v)
        for v in (dst.tp.size, dst.tp.rank, dst.ep.size, dst.ep.rank, dst.etp.size, dst.etp.rank)
    )


def agreed_destination(identities: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """Every pipeline peer must cut its stage for the SAME destination rank.

    The gather hands each peer the other stages' tensors exactly as their owner cut them. A peer that
    asked for a different destination rank (a trainer whose ``TP x CP x DP`` is not a multiple of the
    engine TP pairs pipeline peers with different engine TP ranks under the ``local`` layout) would
    forward another rank's slice: a self-consistent stream with a matching digest and the wrong
    weights. Refuse instead of sending it."""
    distinct = sorted({tuple(int(v) for v in identity) for identity in identities})
    if len(distinct) != 1:
        raise ShardError(
            "pipeline gather: pipeline peers cut their stages for different destination ranks "
            f"(tp.size, tp.rank, ep.size, ep.rank, etp.size, etp.rank) = {distinct}; one weight stream must be "
            "cut for one destination, so the trainer's TP x CP x DP must be a multiple of the engine TP"
        )
    return distinct[0]


def _torch_dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name.split(".")[-1], None)
    if not isinstance(dtype, torch.dtype):
        raise ShardError(f"pipeline gather: unknown dtype name {name!r}")
    return dtype


def pipeline_gathered_weights(
    model, *, dst, synced_buffers: Iterable[str] | None = None, device: Any = None
) -> Iterator[tuple[str, torch.Tensor]]:
    """``api.weights(model, dst=dst)`` completed across the pipeline: yields ``(logical name, tensor)``
    for the WHOLE model on every pipeline rank. At ``pp == 1`` it is ``api.weights`` itself.

    Collective on the pipeline group (one ``all_gather_object`` for the schedule, one ``broadcast``
    per tensor) and, through ``api.weights``, on the TP/EP groups; every rank of all three groups
    must iterate it to exhaustion. The owner's tensor is broadcast as the bytes ``api.weights``
    produced (contiguous); receivers allocate the advertised shape/dtype transiently."""
    import torch.distributed as dist

    from .. import api

    placement = getattr(model, "placement", None)
    if placement is None:
        raise ShardError("pipeline_gathered_weights needs a model that went through shard()")
    pp = placement.pp
    kwargs = {} if synced_buffers is None else {"synced_buffers": synced_buffers}
    if int(pp.size) == 1:
        yield from api.weights(model, dst=dst, **kwargs)
        return
    if pp.group is None or not dist.is_initialized():
        raise ShardError("pipeline_gathered_weights at pp>1 needs the live pipeline process group")
    local = [(name, dtype, list(shape)) for name, dtype, shape in api.weights_metadata(model, dst=dst)]
    if synced_buffers is not None:
        wanted = set(synced_buffers)
        held = {n for n, _ in model.named_buffers()}
        local = [m for m in local if m[0] not in held or m[0] in wanted]
    gathered: list[Any] = [None] * int(pp.size)
    dist.all_gather_object(gathered, (destination_identity(dst), local), group=pp.group)
    agreed_destination([identity for identity, _ in gathered])
    schedule = stage_schedule([metas for _, metas in gathered])
    group_ranks = dist.get_process_group_ranks(pp.group)
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else "cpu"
    mine = iter(api.weights(model, dst=dst, **kwargs))
    per_stage = [0] * int(pp.size)
    per_stage_bytes = [0] * int(pp.size)
    for stage, name, dtype, shape in schedule:
        if stage == int(pp.rank):
            try:
                got_name, tensor = next(mine)
            except StopIteration as exc:
                raise ShardError(f"pipeline gather: stage {stage} advertised {name!r} but its stream ended") from exc
            if got_name != name:
                raise ShardError(f"pipeline gather: stage {stage} yielded {got_name!r} where {name!r} was advertised")
            buf = tensor.detach().contiguous()
            if list(buf.shape) != shape or buf.dtype != _torch_dtype(dtype):
                raise ShardError(
                    f"pipeline gather: {name!r} is {tuple(buf.shape)}/{buf.dtype}, advertised {shape}/{dtype}"
                )
        else:
            buf = torch.empty(shape, dtype=_torch_dtype(dtype), device=device)
        dist.broadcast(buf, src=group_ranks[stage], group=pp.group)
        per_stage[stage] += 1
        per_stage_bytes[stage] += buf.numel() * buf.element_size()
        yield name, buf
    leftover = next(mine, None)
    if leftover is not None:
        raise ShardError(f"pipeline gather: stage {int(pp.rank)} yielded {leftover[0]!r} beyond its advertisement")
    # One line per completed gather per rank: which stage contributed how many tensors/bytes. The
    # campaign reads it to show that every stage really contributed and every rank saw the union.
    print(
        f"[ISOEXEC-PP-GATHER] pid={os.getpid()} pp_rank={int(pp.rank)} pp={int(pp.size)} "
        f"group_ranks={list(group_ranks)} tensors_by_stage={per_stage} bytes_by_stage={per_stage_bytes} "
        f"total_tensors={sum(per_stage)}",
        flush=True,
    )


__all__ = ["agreed_destination", "destination_identity", "pipeline_gathered_weights", "stage_schedule"]
