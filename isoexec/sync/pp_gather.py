"""The whole model's weight stream on every pipeline rank.

``api.weights`` yields this rank's stage: after ``_slice_stage`` a pipeline stage holds only its own
rows, and the sync layer's collectives span the TP/EP groups, never the pipeline. A single sender
(trainer rank 0 for the NCCL broadcast; the rank whose GPU the colocated engine opens for CUDA IPC)
therefore never sees the other stages' tensors. ``pipeline_gathered_weights`` closes that gap:
every stage advertises ``api.weights_metadata`` over the pipeline group and broadcasts its tensors
in stage order. Agreeing destinations retain the owner's cuts byte for byte; differing TP ranks
broadcast full logical tensors and each recipient applies the same ``LocalSpec`` cut as ``api.weights``.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any, Iterable, Iterator, Sequence

import torch

from ..runtimes.parallel import ShardError, placement_spec_of
from .weights import destination_plan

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


def _needs_recut(placement, dst, identities) -> bool:
    """Agree on the source stream without requiring different TP/DP columns to share a destination."""
    import torch.distributed as dist

    recut = len(set(identities)) > 1
    refusals = set()
    if placement.ep.size != 1:
        refusals.add(f"source EP={placement.ep.size} (requires EP=1)")
    if any(ep != 1 or ep_rank != 0 for _, _, ep, ep_rank, _, _ in identities):
        refusals.add("destination EP layout (requires EP=1, ep_rank=0)")
    if any(etp != tp or etp_rank != rank for tp, rank, _, _, etp, etp_rank in identities):
        refusals.add("destination ETP layout (requires ETP=TP with the same rank)")
    if len({identity[0] for identity in identities}) != 1:
        refusals.add("different destination TP degrees within a pipeline group")
    if dst.side != "engine":
        refusals.add(f"destination side={dst.side!r} (requires engine)")

    # A column may agree while its neighbor needs recutting. Both enter the same source TP/EP
    # collectives, so they must select the same source stream before either iterator is opened.
    # Propagate refusals too: raising in just one column would strand its source-group peers.
    for axis in (placement.tp, placement.ep, placement.pp):
        if int(axis.size) == 1:
            continue
        if axis.group is None:
            raise ShardError("pipeline recut agreement needs live source TP/EP and pipeline groups")
        peers: list[Any] = [None] * int(axis.size)
        dist.all_gather_object(peers, (recut, sorted(refusals)), group=axis.group)
        recut = any(needed for needed, _ in peers)
        refusals = {reason for _, reasons in peers for reason in reasons}
    if recut and refusals:
        raise ShardError("pipeline gather: unsupported per-recipient recut: " + "; ".join(sorted(refusals)))
    return recut


def pipeline_gathered_weights(
    model, *, dst, synced_buffers: Iterable[str] | None = None, device: Any = None
) -> Iterator[tuple[str, torch.Tensor]]:
    """``api.weights(model, dst=dst)`` completed across the pipeline: yields ``(logical name, tensor)``
    for the WHOLE model on every pipeline rank. At ``pp == 1`` it is ``api.weights`` itself.

    Collective on the pipeline group (metadata and one broadcast per tensor), with mode/refusal
    votes over TP/EP/PP and, through ``api.weights``, source TP/EP gathers. Every rank must exhaust it.
    When every pipeline group agrees, the original tensor path is unchanged. If any column needs
    recutting, connected columns all use a full source stream to keep source gathers lockstep.

    Recutting covers engine destinations differing only in TP rank within each pipeline group:
    source and destination EP=1, destination ETP=TP with the same rank. Other EP/ETP layouts,
    differing destination TP degrees within a pipeline group, and trainer destinations raise
    ``ShardError`` before tensor collectives. Agreeing layouts retain their existing admission.

    The recut path holds one full logical tensor while broadcasting/cutting it, never a full model.
    A compact shard owns its storage before yield; full temporaries are released even on the owner.
    Excluding resident weights and consumer buckets, the peak is one full tensor plus up to two
    destination shards while slicing/cloning; source TP assembly also needs its existing gathered
    shard workspace (one full tensor's worth). Replicated outputs are themselves full tensors."""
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
    # Refuse unsupported layouts collectively BEFORE planning their shapes: one peer's invalid
    # TP degree must not raise locally while the other peers are waiting on its advertisement.
    identities: list[Any] = [None] * int(pp.size)
    dist.all_gather_object(identities, destination_identity(dst), group=pp.group)
    recut = _needs_recut(placement, dst, identities)
    source_dst = dst
    if recut:
        dst_plan = destination_plan(model, placement_spec_of(dst), dst_rank=dst.tp.rank, dst_ep_rank=dst.ep.rank)
        source_dst = api.destination(replace(placement_spec_of(dst), tp=1, ep=1, dp=1, etp=1))
    else:
        agreed_destination(identities)
    local = [(name, dtype, list(shape)) for name, dtype, shape in api.weights_metadata(model, dst=source_dst)]
    if synced_buffers is not None:
        wanted = set(synced_buffers)
        held = {n for n, _ in model.named_buffers()}
        local = [m for m in local if m[0] not in held or m[0] in wanted]
    gathered: list[Any] = [None] * int(pp.size)
    dist.all_gather_object(gathered, (destination_identity(dst), local), group=pp.group)
    schedule = stage_schedule([metas for _, metas in gathered])
    group_ranks = dist.get_process_group_ranks(pp.group)
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else "cpu"
    mine = iter(api.weights(model, dst=source_dst, **kwargs))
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
        if recut:
            if name in dst_plan and dst_plan[name].sharded:
                # A contiguous column slice may still alias the full tensor. Clone so a transport
                # bucket cannot pin full weights; LocalSpec owns all stride/segment/unit arithmetic.
                buf = dst_plan[name].slice(buf).clone(memory_format=torch.contiguous_format)
            if stage == int(pp.rank):
                del tensor
        yield name, buf
        if recut:
            del buf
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
