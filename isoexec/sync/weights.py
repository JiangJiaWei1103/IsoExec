"""Weight sync for the unified model, driven by the declarations ``shard()`` attached (04 section 6).

``extract_weights`` yields ``(logical FQN, tensor)`` resharded from THIS rank's shard to one destination
rank's shard at another ``PlacementSpec`` -- the ``ShardAxis`` (via the ``LocalSpec`` plan) decides the
gather/split, ``TieDecl`` decides who emits (only the declared owner; aliases are never shipped), and
the declared synced buffers ride along in their native dtype. ``load_weights`` copies such a stream
into a sharded model in place. Byte-preserving: no dtype changes anywhere on the path; a destination
that would need a cast refuses.

The gather math is the shipped Megatron-convention code (``native_weight_sync._gather_tp_to_full``)
whenever the tensor is a plain strided split; unit-replicated (A16) and segmented (GDN ``conv_w``)
tensors go through ``parallel.assemble_full`` on the all-gathered shards. Nothing here reads
``torch.distributed`` globals: the group is the Placement's handle.
"""

from __future__ import annotations

from typing import Callable, Iterable, Iterator

import torch

from ..common.vocabulary import TORCH_DTYPES as TORCH_DTYPE_NAMES
from ..common.vocabulary import sub_tensor_table, ties_for, torch_dtype
from ..runtimes.parallel import (
    LocalSpec,
    ShardError,
    assemble_full,
    expert_parallel,
    expert_range,
    placement_from_spec,
    ranges_extent,
    shard_plan,
    slice_ranges,
    units_replicate,
)
from ..schema import Axis, PlacementSpec
from .native_weight_sync import (
    _gather_tp_to_full,
    emits_under_ties,
    is_synced_buffer,
    tie_owner,
)

# Declared-syncable buffers of the unified model (exact logical names or dotted suffixes). The router
# expert bias is the only v1 member (SIGMOID_NOAUX routing; Qwen3.5 declares none).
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
    """Every expert of a ``(layer, role)`` group, moved over the EP group in ONE collective.

    Why it is needed: at trainer EP>1 a rank holds only its contiguous expert range ``[lo, hi)`` (the
    rest are not registered at all), while an **EP=1 destination -- which is what the production vLLM
    engine is, TP=8/EP=1 -- needs every expert**. Without this, ``extract_weights`` refused with
    "source EP>1 (expert not held here) is not resharded in v1".

    Why one collective per ``(layer, role)`` and not one per tensor: the experts of a group all have
    the same shape and dtype and are partitioned contiguously and EVENLY over the EP group
    (``expert_range``), so one collective over this rank's flattened held block lands expert
    ``i*per + j`` at row ``i*per + j`` of the output -- exactly the global expert id. That is
    ``ep`` times fewer launches than a per-tensor broadcast for the identical bytes (35B-A3B: 120
    collectives instead of 30,720).

    TWO TRANSPORTS, same output indexing:

    * ``all_to_all_single`` (used whenever a destination plan is supplied and the destination shards
      the expert): each rank first SLICES its held experts to each EP peer's destination shard and
      exchanges only those. A rank then receives exactly the bytes it will ship.
    * ``all_gather_into_tensor`` (no destination plan, or a replicated destination): the whole
      expert from every rank.

    The all-gather is what this class did unconditionally, and at the production shape it moved 8x
    the bytes the transport ships: the destination is TP=8, so 7/8 of every gathered expert was
    sliced away one line later (measured 512 MiB per (layer, role) group, 120 groups = 60 GiB per
    rank per sync, on the incumbent EP group the recipe pins to one NCCL channel, to deliver 7.5
    GiB). Slicing before the exchange is pure index selection plus a copy, so the bytes that arrive
    are bit-identical to the bytes the all-gather path would have selected out of the full expert.

    Ordering: every rank of the EP group MUST enter the same groups in the same order, and must make
    the SAME transport choice. It does -- the caller walks the PLAN, which carries a row for every
    logical tensor on every rank and is therefore rank-independent (``named_parameters()`` is NOT,
    since M4 unregisters non-held experts), the trigger is the first expert tensor of a group in that
    order, and the transport choice is computed from
    ``full_shape``/``dim``/``tp``/``stride`` plus every peer's destination rank, all of which are
    rank-independent (the peers' destination ranks are exchanged once, at construction).

    Byte-preserving: an all-gather is a copy, and an all-to-all of slices is a copy of a slice.
    Held experts are served out of the same buffer as non-held ones so the two paths cannot drift.

    Only ETP=1 sources are admitted, which is the only expert grid ``shard()`` allows at EP>1: the
    owner therefore holds the WHOLE logical expert tensor and no second (ETP) gather is needed."""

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
        # (layer ns, role) -> how many experts the LOGICAL model has there. Counted off the PLAN,
        # which carries a row for every expert on every rank whether or not it is held, so it is the
        # global count and it is the same number on every rank.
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

            # WHICH destination shard each EP peer wants is a per-rank fact (`grank % engine_tp`),
            # and the all-to-all needs it to lay out the send buffer. One tiny object collective,
            # once per sync, entered by every rank of the EP group (this constructor runs on all of
            # them or on none -- `extract_weights` decides analytically).
            peers: list[object] = [None] * self.ep
            dist.all_gather_object(peers, int(dst_rank), group=self.group)
            self._peer_dst_ranks = [int(r) for r in peers]

    # ---- the two entry points -------------------------------------------------------------

    def full(self, ns: str, role: str, expert_id: int) -> torch.Tensor:
        """The FULL logical expert -- RANDOM ACCESS, for checks and gates.

        Any expert of any group, in any order, any number of times. Only the LAYER-change eviction
        applies here: an expert of a group already served must never trigger a second collective,
        because a caller that revisits one (the smoke's `full(ns, role, 0)` after walking its own
        held range) is not walking the same schedule on every rank, and a re-gather on the one rank
        that happened to have retired the group is a hang. Only defined when no destination plan was
        supplied -- the full expert is not what a destination-sliced exchange moved."""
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
        """The tensor to SHIP for ``expert_id`` at destination spec ``dst``, ready to hand on.

        The SWEEP entry point: every rank calls this for every expert of every group exactly once,
        in `named_parameters()` order, which is what makes retiring a group on its last expert a
        rank-independent eviction point. Do not mix it with a caller that revisits experts."""
        key = (ns, role)
        row = self._stacked(key)[expert_id]
        sliced = key in self._sliced
        self._retire(key, expert_id)
        if not dst.ep_local:
            return None  # Participate and retire in lockstep; an unowned expert has no slice ranges.
        if sliced:
            return row  # already this destination's shard, and a contiguous row of the stack
        # `.clone()` when the destination is not sharded: `row` is a row of the (layer, role) stack,
        # so yielding it would keep the whole stack alive inside the consumer's bucket long after
        # the cache dropped it. `dst.slice(...).contiguous()` already copies.
        return dst.slice(row).contiguous() if dst.sharded else row.clone()

    # ---- cache ----------------------------------------------------------------------------

    def _stacked(self, key: tuple[str, str]) -> torch.Tensor:
        stack = self._cache.get(key)
        if stack is None:
            stack = self._cache[key] = self._exchange(*key)
        return stack

    def _retire(self, key: tuple[str, str], expert_id: int) -> None:
        """Drop a group's stack the moment its LAST expert has been served (`emit` only).

        Was: evict on a change of layer namespace, which kept the finished layer's stacks alive
        across the first group of the next layer (four stacks resident, 2 GiB at the 35B shape,
        which is what forced the ~14 GB grad buffer to be parked on the host for the step-1 sync)
        and left the last layer's three resident for the lifetime of the object. In a sweep every
        rank walks every expert of every group in PLAN order -- all ``group_size`` of them, held or
        not -- so "the last expert of this group" is `group_size - 1` on every rank: a
        rank-independent eviction point that cannot desynchronize the collective schedule, and one
        that cannot free a stack a later expert of the same group still reads. `full()` deliberately
        does NOT use it -- see there."""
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
        """Each EP peer's destination ranges for one expert of this group, or None to all-gather.

        Rank-independent by construction: ``ranges_for`` reads only ``full_shape``/``dim``/``tp``/
        ``stride``/``units``/``segments``, which every rank's destination plan agrees on, and the
        peer ranks were exchanged at construction.

        Two destinations fall back to the all-gather. One that does not shard the tensor at all
        (``dim is None``, or a ``units`` count that puts the WHOLE tensor on every rank)
        wants the full expert, so there is nothing to cut. One that shards it UNEVENLY across the
        peers is refused because ``all_to_all_single`` needs equal splits. A destination that gives
        each peer a whole unit of a partly replicated tensor (``units`` between 1 and the
        destination TP) is still a strict, equal subset and does take the all-to-all -- the same
        bytes simply go to more than one peer."""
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

        # SLICE TO EACH DESTINATION, THEN EXCHANGE. `send` is destination-major: block j holds this
        # rank's `per` held experts already cut down to EP peer j's destination shard, which is
        # exactly what `all_to_all_single` sends to rank j. The output is source-major, so row
        # `i*per + k` is global expert `i*per + k` -- the same indexing the all-gather produced,
        # with the destination slice already applied.
        dim, ranges = plan
        sub = list(shape)
        sub[dim] = ranges_extent(ranges[0])
        block = per * int(torch.Size(sub).numel())
        send = torch.empty(self.ep * block, dtype=held[0].dtype, device=held[0].device)
        for j, rr in enumerate(ranges):
            view = send[j * block : (j + 1) * block].view(per, *sub)
            # One stack per destination straight into the send buffer: the held block is read once
            # per destination and never materialized whole, so the extra full-block `torch.stack`
            # the all-gather path needs does not happen here.
            torch.stack([slice_ranges(h, dim, rr, ndim=len(shape)) for h in held], out=view)
        out = torch.empty_like(send)
        dist.all_to_all_single(out, send, group=self.group)
        self.collectives += 1
        self.a2a_groups += 1
        self.gathered_bytes += out.numel() * out.element_size()
        self.exchanged_bytes += (out.numel() - block) * out.element_size()
        self._sliced.add((ns, role))
        return out.view(self.ep * per, *sub)


def destination_plan(model, dst: PlacementSpec, *, dst_rank: int, dst_ep_rank: int = 0) -> dict[str, LocalSpec]:
    """The destination rank's plan (pure: no groups; ``shard_plan`` on a handle-less Placement).

    Every axis is spelled: the destination's ``side`` and ``etp`` ride on the ``PlacementSpec``
    (they decide the below-units policy and the expert split, so a default would silently reshard),
    PP and CP are 1 because a plan is per-rank layout and neither changes a local shape."""
    return shard_plan(
        model.cfg,
        placement_from_spec(
            dst,
            tp=Axis(dst.tp, dst_rank, None),
            ep=Axis(dst.ep, dst_ep_rank, None),
            dp=Axis(dst.dp, 0, None),
            pp=Axis(1, 0, None),
            etp=Axis(dst.etp, dst_rank if dst.etp > 1 else 0, None),
            cp=Axis(1, 0, None),
        ),
    )


def _gather_and_slice(
    name: str, tensor: torch.Tensor, source: LocalSpec, destination: LocalSpec, group,
    full_provider: FullProvider | None,
) -> torch.Tensor | None:
    # Keep the full allocation out of extract_weights' suspended generator frame. A consumer
    # that recuts a full stream can then release it before yielding its compact destination shard.
    # The gather is a COLLECTIVE every TP peer enters, so it runs even for an expert this destination
    # does not own (an EP destination); only the slice is skipped -- an unowned expert has no ranges.
    full = full_provider(name, tensor, source) if full_provider is not None else gather_full(tensor, source, group)
    if tuple(full.shape) != source.full_shape:
        raise ShardError(f"{name}: gathered {tuple(full.shape)} != logical {source.full_shape}")
    if not destination.ep_local:
        return None
    return destination.slice(full).contiguous()


def _sync_groups(plan, destination_ep):
    """At EP destinations, complete one expert role's collectives before yielding its owned bytes.

    A consumer may enter IPC collectives between yields. Filtering the global expert walk inline
    lets one owner enter IPC while another is still gathering experts. Each role instead yields the
    same number of local experts on every destination; only one role's local tensors are retained.
    Metadata uses this same order so pipeline stages advertise the stream they actually emit.
    """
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
    """Yield ``(logical name, tensor)`` for destination rank ``dst_rank`` at ``dst_placement_spec``.

    Runs on every rank of the source TP group when any tensor needs a gather (collective). Tied
    tensors are emitted once, by their declared owner. ``full_provider`` replaces the collective
    gather (single-process hosts and tests hand in the full tensor themselves).
    A storage host may resolve each live parameter after unsharding its owning group
    through ``parameter_provider``; the provider owns that borrowed storage lifetime.
    """
    plan = getattr(model, "shard_plan", None)
    placement = getattr(model, "placement", None)
    if plan is None or placement is None:
        raise ShardError("extract_weights needs a model that went through shard()")
    cfg = model.cfg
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
    # A destination EP rank may need remote experts while another needs only its own. Agree before
    # constructing CrossEPGather: a rank-local decision would strand peers in its collectives.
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
    # Iterate the PLAN, not ``named_parameters()``. Since M4 the experts this rank does not own are
    # not registered at all (``shard_meta._prune_unheld_experts``), so ``named_parameters()`` is a
    # RANK-DEPENDENT sequence -- and every collective below is decided per name, in order, by every
    # rank of the group. The plan carries a row for every logical tensor of this stage on every rank,
    # in the declared table's order, which is the rank-independent walk the schedule needs.
    params = None if parameter_provider is not None else dict(model.named_parameters())
    for names in _sync_groups(plan, dst_placement_spec.ep):
        pending = []
        for name in names:
            if not emits_under_ties(name, ties_for(cfg)):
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
            # For an unsharded destination the "shard" IS the gathered full tensor. A loop local would
            # keep it alive across the yields below, and the pipeline re-cut relies on the owner being
            # able to release a full tensor as soon as it has been cut (test_pp_gather_cpu: retained full).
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
    dst_plan = destination_plan(model, dst_placement_spec, dst_rank=dst_rank, dst_ep_rank=dst_ep_rank)
    plan = getattr(model, "shard_plan", None)
    if plan is None:
        raise ShardError("resharded_metadata needs a model that went through shard()")
    # The declared table, not ``named_parameters()``: this must describe what ``extract_weights``
    # SENDS, and that includes experts this rank does not hold but gathers for the destination --
    # which are no longer registered parameters. The dtype comes off the declaration for the same
    # reason (there is no local tensor to read it from), and it is the same dtype the parameter
    # holds: ``Stack`` allocates every parameter at ``torch_dtype(LogicalTensor.dtype)``.
    table = sub_tensor_table(model.cfg)
    for names in _sync_groups(plan, dst_placement_spec.ep):
        for name in names:
            if not emits_under_ties(name, ties_for(model.cfg)) or not dst_plan[name].ep_local:
                continue
            yield name, TORCH_DTYPE_NAMES[table[name].dtype], list(dst_plan[name].local_shape)
    for name, b in model.named_buffers():
        if b is not None and is_synced_buffer(name, declared=DECLARED_SYNCED_BUFFERS):
            yield name, str(b.dtype).split(".")[-1], list(b.shape)


def local_weights(
    model, weights: Iterable[tuple[str, torch.Tensor]], *, buffers=None
) -> Iterator[tuple[str, torch.Tensor]]:
    """Slice a full logical stream for this rank, without a gather or full-model copy.

    Full tensors must use the canonical logical vocabulary. Only declared unheld experts are
    filtered; unknown names, tied aliases, duplicate entries and wrong full shapes refuse.
    Multi-range shards may allocate the compact local shard, as specified by LocalSpec.slice.
    """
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
    "destination_plan",
    "extract_weights",
    "resharded_metadata",
    "load_weights",
]
