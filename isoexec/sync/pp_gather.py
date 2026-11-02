"""Gather pipeline stages into a complete logical weight stream on every rank."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any, Iterable, Iterator, Mapping, Sequence, cast

import torch

from ..runtimes.parallel import LocalSpec, ShardError, placement_spec_of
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
    """Require pipeline peers to agree on the destination shard before gathering weights."""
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

    # Agree on recutting and refusals across source groups before opening any collective iterator.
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


def broadcast_stage_stream(
    schedule: Sequence[tuple[int, str, str, list[int]]],
    local: Iterator[tuple[str, torch.Tensor]],
    *,
    group,
    device: Any,
) -> Iterator[tuple[int, str, torch.Tensor]]:
    """Broadcast every stage's tensors in ``stage_schedule`` order on every rank of ``group``.

    The owning stage's ``local`` stream must yield exactly its advertised names, shapes and dtypes,
    in order; a mismatch or a tensor beyond the advertisement refuses.
    """
    import torch.distributed as dist

    rank = dist.get_rank(group)
    group_ranks = dist.get_process_group_ranks(group)
    for stage, name, dtype, shape in schedule:
        if stage == rank:
            try:
                got_name, tensor = next(local)
            except StopIteration as exc:
                raise ShardError(f"pipeline gather: stage {stage} advertised {name!r} but its stream ended") from exc
            if got_name != name:
                raise ShardError(f"pipeline gather: stage {stage} yielded {got_name!r} where {name!r} was advertised")
            buf = tensor.detach().contiguous()
            del tensor
            if list(buf.shape) != shape or buf.dtype != _torch_dtype(dtype):
                raise ShardError(
                    f"pipeline gather: {name!r} is {tuple(buf.shape)}/{buf.dtype}, advertised {shape}/{dtype}"
                )
        else:
            buf = torch.empty(shape, dtype=_torch_dtype(dtype), device=device)
        dist.broadcast(buf, src=group_ranks[stage], group=group)
        yield stage, name, buf
    leftover = next(local, None)
    if leftover is not None:
        raise ShardError(f"pipeline gather: stage {rank} yielded {leftover[0]!r} beyond its advertisement")


def pipeline_gathered_weights(
    model, *, dst, synced_buffers: Iterable[str] | None = None, device: Any = None
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield the complete model weight stream collectively across pipeline stages."""
    import torch.distributed as dist

    from .. import api
    from ..runtimes.host_protocol import canonical_weight_host

    canonical = canonical_weight_host(model)
    transfer = None if canonical is None else canonical.canonical_weight_transfer
    placement = getattr(model, "placement", None) if transfer is None else transfer.placement
    if placement is None:
        raise ShardError("pipeline_gathered_weights needs a model that went through shard()")
    pp = placement.pp
    if int(pp.size) == 1:
        yield from api.weights(model, dst=dst, synced_buffers=synced_buffers)
        return
    if pp.group is None or not dist.is_initialized():
        raise ShardError("pipeline_gathered_weights at pp>1 needs the live pipeline process group")
    # Refuse unsupported layouts collectively BEFORE planning their shapes: one peer's invalid
    # TP degree must not raise locally while the other peers are waiting on its advertisement.
    identities: list[Any] = [None] * int(pp.size)
    dist.all_gather_object(identities, destination_identity(dst), group=pp.group)
    recut = _needs_recut(placement, dst, identities)
    source_dst = dst
    dst_plan: Mapping[str, LocalSpec] = {}
    if recut:
        dst_plan = (destination_plan(model, placement_spec_of(dst), dst_rank=dst.tp.rank, dst_ep_rank=dst.ep.rank)
                    if transfer is None else transfer.destination_specs(dst))
        source_dst = api.destination(replace(placement_spec_of(dst), tp=1, ep=1, dp=1, etp=1))
    else:
        agreed_destination(identities)
    metadata = (api.weights_metadata(model, dst=source_dst) if transfer is None
                else transfer.weight_metadata(dst=source_dst, synced_buffers=synced_buffers))
    local = [(name, dtype, list(shape)) for name, dtype, shape in metadata]
    if synced_buffers is not None and transfer is None:
        wanted = set(synced_buffers)
        held = {n for n, _ in model.named_buffers()}
        local = [m for m in local if m[0] not in held or m[0] in wanted]
    gathered: list[Any] = [None] * int(pp.size)
    dist.all_gather_object(gathered, (destination_identity(dst), local), group=pp.group)
    schedule = stage_schedule([metas for _, metas in gathered])
    group = cast(dist.ProcessGroup, pp.group)
    group_ranks = dist.get_process_group_ranks(group)
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else "cpu"
    mine = iter(api.weights(model, dst=source_dst, synced_buffers=synced_buffers))
    per_stage = [0] * int(pp.size)
    per_stage_bytes = [0] * int(pp.size)
    for stage, name, buf in broadcast_stage_stream(schedule, mine, group=group, device=device):
        per_stage[stage] += 1
        per_stage_bytes[stage] += buf.numel() * buf.element_size()
        if recut and name in dst_plan and dst_plan[name].sharded:
            # A contiguous column slice may still alias the full tensor. Clone so a transport
            # bucket cannot pin full weights; LocalSpec owns all stride/segment/unit arithmetic.
            buf = dst_plan[name].slice(buf).clone(memory_format=torch.contiguous_format)
        yield name, buf
        if recut:
            del buf
    # Record each stage's contribution to the completed weight gather.
    print(
        f"[ISOEXEC-PP-GATHER] pid={os.getpid()} pp_rank={int(pp.rank)} pp={int(pp.size)} "
        f"group_ranks={list(group_ranks)} tensors_by_stage={per_stage} bytes_by_stage={per_stage_bytes} "
        f"total_tensors={sum(per_stage)}",
        flush=True,
    )


__all__ = ["agreed_destination", "broadcast_stage_stream", "destination_identity", "pipeline_gathered_weights",
           "stage_schedule"]
