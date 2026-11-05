"""Reshard logical weights using tensor declarations and the resolved placement."""

from __future__ import annotations

from typing import Callable, Iterable, Iterator, Sequence
from dataclasses import replace

import torch

from isoexec.schema import TORCH_DTYPES as TORCH_DTYPE_NAMES
from isoexec.schema import ties_for, torch_dtype
from isoexec.runtimes.parallel import (
    LocalSpec,
    PlanFacts,
    ShardError,
    assemble_full,
    expert_parallel,
    expert_range,
    placement_from_spec,
    ranges_extent,
    slice_ranges,
    units_replicate,
)
from isoexec.schema import Axis, ModelConfig, PlacementSpec


# Buffers that are model state on the logprob path and must ride the sync alongside
# ``named_parameters()``. An explicit allowlist rather than ``include_buffers=True``, because most
# buffers are per-forward inference scratch (rope caches, per-expert token counters) that the engine
# rebuilds itself. Matched on a dotted-name suffix, so layer-index and wrapper-prefix independent.
SYNCED_BUFFER_SUFFIXES = (
    "mlp.router.expert_bias",  # GLM-4.7-Flash / DeepSeek noaux_tc routing bias (fp32, replicated)
)


def is_synced_buffer(name: str, declared=None) -> bool:
    """True for a buffer that must ride the weight sync.

    ``declared=None`` keeps the shipped suffix allowlist (``SYNCED_BUFFER_SUFFIXES``). The unified
    model passes its DECLARED syncable buffer set instead (schema 04 section 6: "declared-syncable
    buffers ride along") -- exact logical names or dotted-name suffixes -- and nothing outside it
    syncs, so a new buffer is a declaration, never a guess.
    """
    suffixes = SYNCED_BUFFER_SUFFIXES if declared is None else tuple(declared)
    return any(name == s or name.endswith("." + s) for s in suffixes)


def tie_owner(name: str, ties) -> str | None:
    """The logical name that OWNS ``name`` under the declared ``TieDecl``s: ``name`` itself when it is
    a declared owner, the owner's name when ``name`` is a declared alias, None when untied."""
    for t in ties or ():
        aliases = tuple(getattr(t, "aliases", ()))
        owner_field = getattr(t, "owner", "first")
        members = (t.logical,) + aliases
        owner = t.logical if owner_field == "first" else owner_field
        if owner not in members:
            raise ValueError(f"TieDecl {t.logical!r}: owner {owner!r} is not a member of {members}")
        if name in members:
            return owner
    return None


def emits_under_ties(name: str, ties) -> bool:
    """TieDecl-aware emission (A29 / 04 section 6): only the declared owner of a tied tensor emits or
    syncs it; every alias is a declared replica and is never double-shipped."""
    owner = tie_owner(name, ties)
    return owner is None or owner == name


def _gather_tp_to_full(shard: torch.Tensor, dim: int, stride: int, tp_group) -> torch.Tensor:
    """All-gather a TP shard across the group and rebuild the full tensor along ``dim``.

    Reconstruction matches Megatron's own sharding (``_initialize_affine_weight_*``): the full
    dim is split into ``world*stride`` equal pieces and rank r owns pieces ``[r, r+world, ...]``
    (strided). So master piece k came from rank ``k % world``'s ``(k // world)``-th sub-piece.
    stride==1 (the common case) collapses to a plain concat in rank order.
    """
    import torch.distributed as dist

    world = dist.get_world_size(tp_group)
    if world == 1:
        return shard
    shard = shard.contiguous()
    gathered = [torch.empty_like(shard) for _ in range(world)]
    dist.all_gather(gathered, shard, group=tp_group)
    if stride == 1:
        return torch.cat(gathered, dim=dim)
    subs = [torch.chunk(gathered[r], stride, dim=dim) for r in range(world)]  # [world][stride]
    pieces = [None] * (world * stride)
    for r in range(world):
        for j in range(stride):
            pieces[r + j * world] = subs[r][j]
    return torch.cat(pieces, dim=dim)


def canonical_parameters(model, *, parameters: Iterable[tuple[str, torch.Tensor]] | None = None) -> dict[str, torch.Tensor]:
    """Live held storage keyed by declared owners, including local PP replicas."""
    ties = ties_for(model.cfg)
    result = {}
    for name, parameter in model.named_parameters() if parameters is None else parameters:
        owner = tie_owner(name, ties) or name
        if owner in result and result[owner] is not parameter:
            raise ShardError(f"{owner}: local tied aliases do not share one Parameter")
        result[owner] = parameter
    return result


def canonical_local_plan(model) -> dict[str, LocalSpec]:
    ties = ties_for(model.cfg)
    result = {}
    for name, spec in model.shard_plan.items():
        owner = tie_owner(name, ties) or name
        if owner != name:
            spec = replace(spec, name=owner)
        if owner in result and result[owner] != spec:
            raise ShardError(f"{owner}: tied local aliases have different shard geometry")
        result[owner] = spec
    return result

# Include only declared synchronization buffers, such as router expert bias.
DECLARED_SYNCED_BUFFERS: tuple[str, ...] = ("mlp.router.expert_bias",)

FullProvider = Callable[[str, torch.Tensor, LocalSpec], torch.Tensor]


def gather_full(local: torch.Tensor, spec: LocalSpec, group) -> torch.Tensor:
    """The FULL logical tensor from this rank's shard, identical on every rank of ``group``."""
    if not spec.sharded:
        return local
    if group is None:
        raise ShardError(f"{spec.name}: gathering a tp={spec.tp} shard needs the Placement's group handle")
    import torch.distributed as dist

    world = dist.get_world_size(group)
    if world != spec.tp:
        raise ShardError(f"{spec.name}: group world {world} != the shard's tp {spec.tp}")
    local = local.contiguous()
    if spec.segments is None and not units_replicate(spec.tp, spec.units, spec.policy or "replicate"):
        assert spec.dim is not None
        return _gather_tp_to_full(local, spec.dim, spec.stride, group)
    shards = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(shards, local, group=group)
    return assemble_full(dict(enumerate(shards)), spec, spec.tp)


def _expert_group(name: str) -> tuple[str, str, int] | None:
    """``(layer namespace, role, expert id)`` of ``<ns>.mlp.experts.<e>.<role>``; ``None`` otherwise."""
    head, _, tail = name.partition(".mlp.experts.")
    if not tail:
        return None
    parts = tail.split(".")
    if len(parts) != 2 or not parts[0].isdigit():
        return None
    return head, parts[1], int(parts[0])


def gather_expert_stack(held: Sequence[torch.Tensor], group) -> torch.Tensor:
    """All-gather each EP rank's contiguous held experts into one stack in global expert order."""
    import torch.distributed as dist

    local = torch.stack(held)
    out = torch.empty((dist.get_world_size(group) * local.shape[0], *local.shape[1:]),
                      dtype=local.dtype, device=local.device)
    dist.all_gather_into_tensor(out, local.contiguous(), group=group)
    return out


class CrossEPGather:
    """Gather one expert role across EP ranks, retaining only the stacks needed by the current sweep."""

    def __init__(self, model, placement, *, dst_plan: dict[str, LocalSpec] | None = None, dst_rank: int = 0) -> None:
        xp = expert_parallel(placement)
        if xp.etp != 1:
            raise ShardError(
                f"cross-EP weight sync needs ETP=1 at the source (got etp={xp.etp}); EP>1 with ETP>1 is "
                "refused by validate_placement, so this should be unreachable"
            )
        if xp.ep_group is None:
            raise ShardError("cross-EP weight sync needs the Placement's ep.group handle")
        self.ep, self.ep_rank, self.group = xp.ep, xp.ep_rank, xp.ep_group
        self.params = dict(model.named_parameters())
        self.plan = model.shard_plan
        # Count global experts from the shared logical plan, including experts not held locally.
        self.group_size: dict[tuple[str, str], int] = {}
        for n in self.plan:
            g = _expert_group(n)
            if g is not None:
                self.group_size[(g[0], g[1])] = self.group_size.get((g[0], g[1]), 0) + 1
        self._cache: dict[tuple[str, str], torch.Tensor] = {}
        self._sliced: set[tuple[str, str]] = set()
        self._cached_ns: str | None = None
        self.collectives = 0
        self.gathered_bytes = 0
        self.exchanged_bytes = 0  # what actually crossed the wire: (ep-1)/ep of the buffer
        self.a2a_groups = 0
        self._dst_plan = dst_plan
        self._peer_dst_ranks: list[int] | None = None
        if dst_plan is not None:
            import torch.distributed as dist

            # Exchange destination shard requirements once across the EP group.
            peers: list[object] = [None] * self.ep
            dist.all_gather_object(peers, int(dst_rank), group=self.group)
            if any(type(rank) is not int for rank in peers):
                raise ShardError("Expert destination requirements must be integer ranks")
            self._peer_dst_ranks = [rank for rank in peers if isinstance(rank, int)]

    # the two entry points

    def full(self, ns: str, role: str, expert_id: int) -> torch.Tensor:
        """Return a full logical expert for random-access checks, retaining the current layer's stacks."""
        key = (ns, role)
        if self._cached_ns != ns:
            self._cache.clear()
            self._sliced.clear()
            self._cached_ns = ns
        out = self._stacked(key)[expert_id]
        if key in self._sliced:
            raise ShardError(
                f"{ns}.mlp.experts/{role}: this gather is destination-sliced; use `emit()` -- the "
                "full expert was deliberately never moved"
            )
        return out

    def emit(self, ns: str, role: str, expert_id: int, dst: LocalSpec) -> torch.Tensor | None:
        """Emit one destination expert shard during an ordered, single-pass weight sweep."""
        key = (ns, role)
        row = self._stacked(key)[expert_id]
        sliced = key in self._sliced
        self._retire(key, expert_id)
        if not dst.ep_local:
            return None  # Participate and retire in lockstep; an unowned expert has no slice ranges.
        if sliced:
            return row
        # Clone unsharded rows so consumer buffers do not retain an entire expert stack.
        return dst.slice(row).contiguous() if dst.sharded else row.clone()

    # cache

    def _stacked(self, key: tuple[str, str]) -> torch.Tensor:
        stack = self._cache.get(key)
        if stack is None:
            stack = self._cache[key] = self._exchange(*key)
        return stack

    def _retire(self, key: tuple[str, str], expert_id: int) -> None:
        """Release a completed expert-role stack after its final emitted expert."""
        if expert_id == self.group_size[key] - 1:
            self._cache.pop(key, None)
            self._sliced.discard(key)

    # transports

    def _held(self, ns: str, role: str) -> tuple[list[torch.Tensor], tuple[int, ...], int, int]:
        lo, hi = expert_range(self.group_size[(ns, role)], self.ep, self.ep_rank)
        per = hi - lo
        if per <= 0:
            raise ShardError(f"{ns}.mlp.experts/{role}: EP rank {self.ep_rank} holds no expert of the group")
        shape = tuple(self.plan[f"{ns}.mlp.experts.{lo}.{role}"].full_shape)
        held = [self.params[f"{ns}.mlp.experts.{e}.{role}"].detach() for e in range(lo, hi)]
        bad = [tuple(h.shape) for h in held if tuple(h.shape) != shape]
        if bad:
            raise ShardError(
                f"{ns}.mlp.experts/{role}: held expert shapes {bad[:2]} != logical {shape} (ETP=1 expected)"
            )
        return held, shape, per, lo

    def _dst_ranges(self, ns: str, role: str, lo: int, shape: tuple[int, ...]):
        """Return agreed destination ranges, or use a full gather when ranges are incompatible."""
        if self._dst_plan is None or self._peer_dst_ranks is None:
            return None
        d0 = self._dst_plan.get(f"{ns}.mlp.experts.{lo}.{role}")
        if d0 is None or d0.dim is None or d0.tp == 1:
            return None
        ranges = [d0.ranges_for(r, d0.tp) for r in self._peer_dst_ranks]
        extents = {ranges_extent(rr) for rr in ranges}
        if len(extents) != 1 or extents.pop() >= shape[d0.dim]:
            return None
        return d0.dim, ranges

    def _exchange(self, ns: str, role: str) -> torch.Tensor:
        import torch.distributed as dist

        held, shape, per, lo = self._held(ns, role)
        plan = self._dst_ranges(ns, role, lo, shape)
        if plan is None:
            out = gather_expert_stack(held, self.group)
            self.collectives += 1
            self.gathered_bytes += out.numel() * out.element_size()
            self.exchanged_bytes += (out.numel() - out.numel() // self.ep) * out.element_size()
            return out

        # Slice for each destination before all-to-all; preserve global expert order on receipt.
        dim, ranges = plan
        sub = list(shape)
        sub[dim] = ranges_extent(ranges[0])
        block = per * int(torch.Size(sub).numel())
        send = torch.empty(self.ep * block, dtype=held[0].dtype, device=held[0].device)
        for j, rr in enumerate(ranges):
            view = send[j * block : (j + 1) * block].view(per, *sub)
            # Write destination slices directly into the send buffer, avoiding a full expert-stack copy.
            torch.stack([slice_ranges(h, dim, rr, ndim=len(shape)) for h in held], out=view)
        out = torch.empty_like(send)
        dist.all_to_all_single(out, send, group=self.group)
        self.collectives += 1
        self.a2a_groups += 1
        self.gathered_bytes += out.numel() * out.element_size()
        self.exchanged_bytes += (out.numel() - block) * out.element_size()
        self._sliced.add((ns, role))
        return out.view(self.ep * per, *sub)


def plan_facts_of(model) -> PlanFacts:
    """Return whole-model PlanFacts from either model representation for destination sharding."""
    facts = getattr(model, "plan_facts", None)
    if facts is not None:
        return facts
    cfg = getattr(model, "cfg", None)
    if isinstance(cfg, ModelConfig):
        return PlanFacts.of_config(cfg)
    raise ShardError(
        f"{type(model).__name__}: a weight sender needs the model's plan facts, and this model has "
        "neither a ModelConfig `cfg` (the incumbent tier) nor the `plan_facts` shard_component "
        "records (the component tier) -- it did not go through shard() or shard_component()"
    )


def destination_plan(
    model, dst: PlacementSpec, *, dst_rank: int, dst_ep_rank: int = 0, facts: PlanFacts | None = None
) -> dict[str, LocalSpec]:
    """Build a destination shard plan without process-group handles."""
    return (plan_facts_of(model) if facts is None else facts).plan(
        placement_from_spec(
            dst,
            tp=Axis(dst.tp, dst_rank, None),
            ep=Axis(dst.ep, dst_ep_rank, None),
            dp=Axis(dst.dp, 0, None),
            pp=Axis(1, 0, None),
            etp=Axis(dst.etp, dst_rank if dst.etp > 1 else 0, None),
            cp=Axis(1, 0, None),
        )
    )


def _gather_and_slice(
    name: str, tensor: torch.Tensor, source: LocalSpec, destination: LocalSpec, group,
    full_provider: FullProvider | None,
) -> torch.Tensor | None:
    # Gather collectively, then release full tensors before yielding compact destination shards.
    full = full_provider(name, tensor, source) if full_provider is not None else gather_full(tensor, source, group)
    if tuple(full.shape) != source.full_shape:
        raise ShardError(f"{name}: gathered {tuple(full.shape)} != logical {source.full_shape}")
    if not destination.ep_local:
        return None
    return destination.slice(full).contiguous()


def _sync_groups(plan, destination_ep):
    """Complete each expert role's gathers before yielding tensors to collective IPC consumers."""
    groups = {}
    for name in plan:
        expert_group = _expert_group(name) if destination_ep > 1 else None
        key = expert_group[:2] if expert_group is not None else name
        groups.setdefault(key, []).append(name)
    return groups.values()


def extract_weights(
    model,
    *,
    dst_placement_spec: PlacementSpec,
    dst_rank: int = 0,
    dst_ep_rank: int = 0,
    synced_buffers: Iterable[str] = DECLARED_SYNCED_BUFFERS,
    full_provider: FullProvider | None = None,
    parameter_provider: Callable[[str], torch.Tensor] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield destination shards in logical-name order; every source rank follows the same collective walk."""
    plan = getattr(model, "shard_plan", None)
    placement = getattr(model, "placement", None)
    if plan is None or placement is None:
        raise ShardError("extract_weights needs a model that went through shard()")
    ties = ties_for(model.cfg)
    dst_plan = destination_plan(model, dst_placement_spec, dst_rank=dst_rank, dst_ep_rank=dst_ep_rank)
    same_tp_rank = dst_rank == placement.tp.rank
    if dst_placement_spec.ep > 1 and placement.tp.size == dst_placement_spec.tp > 1:
        import torch.distributed as dist

        if not dist.is_initialized():
            if not same_tp_rank:
                raise ShardError("local EP weight sync: a different TP shard needs a live TP process group")
        elif placement.tp.group is None:
            raise ShardError("local EP weight sync needs the Placement's tp.group handle")
        else:
            same_ranks = [None] * placement.tp.size
            dist.all_gather_object(same_ranks, same_tp_rank, group=placement.tp.group)
            same_tp_rank = all(same_ranks)
    # Agree across ranks before creating expert gathers, even if only some destinations need them.
    ep_gather = None
    if placement.ep.size > 1:
        needs_remote = any(dst_plan[n].ep_local and not s0.ep_local for n, s0 in plan.items())
        if dst_placement_spec.ep > 1:
            import torch.distributed as dist

            if not dist.is_initialized():
                if needs_remote:
                    raise ShardError("cross-EP weight sync needs a live EP process group for remote experts")
            elif placement.ep.group is None:
                raise ShardError("cross-EP weight sync needs the Placement's ep.group handle")
            else:
                needs = [None] * placement.ep.size
                dist.all_gather_object(needs, needs_remote, group=placement.ep.group)
                needs_remote = any(needs)
        if needs_remote:
            ep_gather = CrossEPGather(model, placement, dst_plan=dst_plan, dst_rank=dst_rank)
    # Iterate the shared logical plan so every rank enters collectives in the same order.
    params = None if parameter_provider is not None else dict(model.named_parameters())
    for names in _sync_groups(plan, dst_placement_spec.ep):
        pending = []
        for name in names:
            if not emits_under_ties(name, ties):
                continue
            s, d = plan[name], dst_plan[name]
            if parameter_provider is not None:
                p = parameter_provider(name)
            else:
                assert params is not None
                p = params.get(name)
            group = _expert_group(name) if ep_gather is not None else None
            if group is not None:
                assert ep_gather is not None
                # Every peer participates, including owners that discard this expert. Retirement
                # follows the global expert id; no owner can advance to IPC halfway through a role.
                shard = ep_gather.emit(*group, d)
                if d.ep_local:
                    pending.append((name, shard))
                continue
            if not d.ep_local and (not s.ep_local or not s.sharded):
                continue
            if not s.ep_local or p is None:
                raise ShardError(
                    f"{name}: this rank does not hold the expert and no cross-EP gather was planned "
                    "(source EP>1 to a destination that wants it needs CrossEPGather)"
                )
            t = p.detach()
            if not s.sharded:
                value = d.slice(t) if d.sharded else t
                # A storage provider can reclaim a parameter on the next lookup. A role batch must
                # own retained bytes until it yields; ordinary one-tensor groups still borrow them.
                if parameter_provider is not None and len(names) > 1:
                    value = value.clone()
                pending.append((name, value))
                continue
            if s.tp == d.tp and (dst_placement_spec.ep == 1 or same_tp_rank):
                if dst_rank != placement.tp.rank:
                    raise ShardError(
                        f"{name}: matched-TP extraction (tp={s.tp}) must target this rank's own shard (dst_rank "
                        f"{dst_rank} != {placement.tp.rank}); a cross-rank copy at matched TP would make the gather "
                        "decision rank-dependent"
                    )
                pending.append((name, t))
                continue
            # EP=1 sources tensor-shard every expert. All TP peers gather even an unowned expert.
            shard = _gather_and_slice(name, t, s, d, placement.tp.group, full_provider)
            if shard is not None:
                pending.append((name, shard))
            # Do not retain a full gathered tensor across generator yields after its destination slice is consumed.
            del shard
        # Hand each tensor out WITHOUT keeping it in ``pending``: ``yield from pending`` would pin every
        # tensor of the group until the group is exhausted.
        while pending:
            yield pending.pop(0)
    declared = tuple(synced_buffers)
    for name, b in model.named_buffers():
        if b is not None and is_synced_buffer(name, declared=declared):
            yield name, b.detach()  # replicated, native dtype (a bf16 round could flip a top-k boundary)


def resharded_metadata(
    model, *, dst_placement_spec: PlacementSpec, dst_rank: int = 0, dst_ep_rank: int = 0
) -> Iterator[tuple[str, str, list[int]]]:
    """``(name, dtype name, LOCAL shape)`` of what ``extract_weights`` sends -- analytic, no collective."""
    facts = plan_facts_of(model)
    dst_plan = destination_plan(
        model, dst_placement_spec, dst_rank=dst_rank, dst_ep_rank=dst_ep_rank, facts=facts
    )
    plan = getattr(model, "shard_plan", None)
    if plan is None:
        raise ShardError("resharded_metadata needs a model that went through shard()")
    # Describe the logical weight stream, including remotely gathered experts, from declarations.
    table = facts.table
    ties = ties_for(model.cfg)
    for names in _sync_groups(plan, dst_placement_spec.ep):
        for name in names:
            if not emits_under_ties(name, ties) or not dst_plan[name].ep_local:
                continue
            yield name, TORCH_DTYPE_NAMES[table[name].dtype], list(dst_plan[name].local_shape)
    for name, b in model.named_buffers():
        if b is not None and is_synced_buffer(name, declared=DECLARED_SYNCED_BUFFERS):
            yield name, str(b.dtype).split(".")[-1], list(b.shape)


def local_weights(
    model, weights: Iterable[tuple[str, torch.Tensor]], *, buffers=None
) -> Iterator[tuple[str, torch.Tensor]]:
    """Slice a full logical stream for this rank, without a gather or full-model copy."""
    plan = canonical_local_plan(model)
    ties = ties_for(model.cfg)
    buffers = dict(model.named_buffers()) if buffers is None else buffers
    seen = set()
    for name, tensor in weights:
        if name in seen:
            raise ShardError(f"[isoexec-sync] duplicate full logical tensor: {name}")
        seen.add(name)
        if not emits_under_ties(name, ties):
            raise ShardError(f"[isoexec-sync] tied alias is not a sync owner: {name}")
        if name in plan:
            spec = plan[name]
            expected_dtype = torch_dtype(spec.dtype)
            if tensor.dtype != expected_dtype:
                raise ShardError(f"[isoexec-sync] {name}: full dtype {tensor.dtype} != {expected_dtype}")
            if tuple(tensor.shape) != spec.full_shape:
                raise ShardError(
                    f"[isoexec-sync] {name}: full shape {tuple(tensor.shape)} != {spec.full_shape}"
                )
            if spec.ep_local:
                yield name, spec.slice(tensor) if spec.sharded else tensor
        elif name in buffers and is_synced_buffer(name, declared=DECLARED_SYNCED_BUFFERS):
            yield name, tensor
        else:
            raise ShardError(f"[isoexec-sync] unknown full logical tensor: {name}")


def load_weights(model, weights: Iterable[tuple[str, torch.Tensor]], *, strict: bool = True) -> set[str]:
    """Copy local-shape, matching-dtype tensors into a sharded model and return loaded names.
    Strict mode rejects missing held parameters and tied aliases.
    """
    plan = getattr(model, "shard_plan", None)
    if plan is None:
        raise ShardError("load_weights needs a model that went through shard()")
    params = canonical_parameters(model)
    buffers = {n: b for n, b in model.named_buffers() if b is not None}
    ties = ties_for(model.cfg)
    loaded: set[str] = set()
    with torch.no_grad():
        for name, t in weights:
            if name in loaded:
                raise ShardError(f"[isoexec-sync] duplicate logical tensor: {name}")
            if tie_owner(name, ties) not in (None, name):
                raise ShardError(f"{name} is a declared tied alias; only the owner {tie_owner(name, ties)!r} is synced")
            dest = params.get(name, buffers.get(name))
            if dest is None:
                raise KeyError(f"[isoexec-sync] name not in the target model: {name}")
            if tuple(dest.shape) != tuple(t.shape):
                raise ShardError(f"[isoexec-sync] {name}: local {tuple(dest.shape)} != received {tuple(t.shape)}")
            if dest.dtype != t.dtype:
                raise ShardError(
                    f"[isoexec-sync] {name}: held {dest.dtype} != received {t.dtype} (byte-preserving sync)"
                )
            dest.copy_(t)
            loaded.add(name)
    held = {n for n, s in canonical_local_plan(model).items() if s.ep_local}
    missing = sorted(held - loaded)
    if strict and missing:
        raise ShardError(f"[isoexec-sync] {len(missing)} held parameters not synced, e.g. {missing[:3]}")
    return loaded


__all__ = [
    "DECLARED_SYNCED_BUFFERS",
    "is_synced_buffer",
    "tie_owner",
    "emits_under_ties",
    "CrossEPGather",
    "gather_expert_stack",
    "gather_full",
    "plan_facts_of",
    "destination_plan",
    "extract_weights",
    "resharded_metadata",
    "local_weights",
    "load_weights",
    "canonical_parameters",
    "canonical_local_plan",
]
