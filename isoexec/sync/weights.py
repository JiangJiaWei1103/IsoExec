"""Reshard logical weights using tensor declarations and the resolved placement."""

from __future__ import annotations

from typing import Callable, Iterable, Iterator

import torch

from ..common.vocabulary import TORCH_DTYPES as TORCH_DTYPE_NAMES
from ..common.vocabulary import ties_for, torch_dtype
from ..runtimes.parallel import (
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
from ..schema import Axis, ModelConfig, PlacementSpec
from .native_weight_sync import (
    _gather_tp_to_full,
    emits_under_ties,
    is_synced_buffer,
    tie_owner,
)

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
        return _gather_tp_to_full(local, spec.dim, spec.stride, group)  # the shipped Megatron-convention math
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
        self.params = dict(model.named_parameters())  # HELD experts only (shard_meta unregisters the rest)
        self.plan = model.shard_plan
        # Count global experts from the shared logical plan, including experts not held locally.
        self.group_size: dict[tuple[str, str], int] = {}
        for n in self.plan:
            g = _expert_group(n)
            if g is not None:
                self.group_size[(g[0], g[1])] = self.group_size.get((g[0], g[1]), 0) + 1
        self._cache: dict[tuple[str, str], torch.Tensor] = {}
        self._sliced: set[tuple[str, str]] = set()  # groups whose cached stack IS the dst shard
        self._cached_ns: str | None = None  # `full()`'s layer-change eviction; see there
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
            self._peer_dst_ranks = [int(r) for r in peers]

    # ---- the two entry points -------------------------------------------------------------

    def full(self, ns: str, role: str, expert_id: int) -> torch.Tensor:
        """Return a full logical expert for random-access checks, retaining the current layer's stacks."""
        key = (ns, role)
        if self._cached_ns != ns:
            self._cache.clear()  # one layer's groups at a time; the previous layer is done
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
            return row  # already this destination's shard, and a contiguous row of the stack
        # Clone unsharded rows so consumer buffers do not retain an entire expert stack.
        return dst.slice(row).contiguous() if dst.sharded else row.clone()

    # ---- cache ----------------------------------------------------------------------------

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

    # ---- transports -----------------------------------------------------------------------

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
            return None  # replicated or ragged destination: the whole expert is what is wanted
        return d0.dim, ranges

    def _exchange(self, ns: str, role: str) -> torch.Tensor:
        import torch.distributed as dist

        held, shape, per, lo = self._held(ns, role)
        plan = self._dst_ranges(ns, role, lo, shape)
        if plan is None:
            local = torch.stack(held)
            out = torch.empty((self.ep * per, *shape), dtype=local.dtype, device=local.device)
            dist.all_gather_into_tensor(out, local.contiguous(), group=self.group)
            self.collectives += 1
            self.gathered_bytes += out.numel() * out.element_size()
            self.exchanged_bytes += (out.numel() - local.numel()) * out.element_size()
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
    """The WHOLE model's :class:`~isoexec.runtimes.parallel.PlanFacts`, from either model tier.

    This is the sender's ONE tier question, and it is asked in the shape the two host ports settled
    on: a frozen record of the facts a consumer needs, one adapter per tier, and nothing else
    anywhere asking which tier it is on. ``runtimes/megatron/host.StageSurface`` and
    ``runtimes/engine_surface.EngineSurface`` are records of the CALLS their hosts make on the model;
    a weight sender makes none -- it reads tensors and plans shapes -- so what it needs is the plan
    facts alone, and those already have a record beside the arithmetic that folds them.

    The RECEIVER does not come through here. It reads ``shard_plan`` and ``ties_for(model.cfg)``,
    and both tiers answer those already -- the plan is an attribute of any sharded model, and
    ``tied_head`` is a field of a ``ModelConfig`` and of a model folder's family config alike. Its
    one tier question is which pipeline stage the OTHER stages are, and it asks that of
    ``runtimes/parallel.decoder_row_namespaces``, which reads this same ``plan_facts`` record.
    """
    facts = getattr(model, "plan_facts", None)
    if facts is not None:
        return facts  # the component tier: recorded by shard_component, off the whole meta tree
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
            p = parameter_provider(name) if parameter_provider is not None else params.get(name)
            group = _expert_group(name) if ep_gather is not None else None
            if group is not None:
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
                pending.append((name, t))  # identical layout on every rank: no collective, no copy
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
    plan = model.shard_plan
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
    """Copy ``(logical name, tensor)`` pairs into a SHARDED model in place (shapes must be this rank's
    local shapes; dtypes must match -- byte-preserving). Returns the loaded names; ``strict`` refuses
    a stream that leaves a held parameter unloaded or ships a tied alias."""
    plan = getattr(model, "shard_plan", None)
    if plan is None:
        raise ShardError("load_weights needs a model that went through shard()")
    params = dict(model.named_parameters())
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
    held = {n for n, s in plan.items() if s.ep_local and emits_under_ties(n, ties)}
    missing = sorted(held - loaded)
    if strict and missing:
        raise ShardError(f"[isoexec-sync] {len(missing)} held parameters not synced, e.g. {missing[:3]}")
    return loaded


__all__ = [
    "DECLARED_SYNCED_BUFFERS",
    "CrossEPGather",
    "gather_full",
    "plan_facts_of",
    "destination_plan",
    "extract_weights",
    "resharded_metadata",
    "local_weights",
    "load_weights",
]
