"""Canonical V2 weight views over declared ownership and existing shard math."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import torch

from isoexec.model.v2.ownership import PlacementEmissionPlan
from isoexec.model.v2.weights import _destinations
from isoexec.runtimes.parallel import LocalSpec, expert_range
from isoexec.schema import Placement, ShardError, torch_dtype
from isoexec.sync.weights import FullProvider, gather_full
from isoexec.sync.transfer_plan import TransferPlan, tensor_transfer_plan

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

    from isoexec.model.v2.prepare import PreparedStage


class WeightLoadHandler(Protocol):
    def __call__(self, weights: Iterable[tuple[str, torch.Tensor]], *, strict: bool, layout: str) -> int: ...


def require_same_emission_plans(
    plans: tuple[PlacementEmissionPlan, ...], group: ProcessGroup | None = None
) -> None:
    """Require every rank in a process group to hold the same ordered plans."""
    dist = torch.distributed
    if not dist.is_initialized():
        return
    world_size = dist.get_world_size(group)
    if world_size == 1:
        return
    plans_by_rank: list[object] = [None] * world_size
    dist.all_gather_object(plans_by_rank, plans, group=group)
    expected = plans_by_rank[0]
    differing = [rank for rank, remote in enumerate(plans_by_rank) if remote != expected]
    if differing:
        raise ShardError(
            "V2 weight export requires identical ordered emission_plans across process-group ranks; "
            f"ranks {differing} differ from rank 0"
        )


@dataclass
class CanonicalTransfer:
    """Borrow live local tensors; retain no complete source model or checkpoint.

    Receiver writes belong to its synchronization owner. Metadata projection is
    analytic; opening a stream requires complete storage and source readiness.
    """

    prepared: PreparedStage
    load_handler: WeightLoadHandler | None = None
    ready_handler: Callable[[], None] | None = None

    @property
    def placement(self) -> Placement:
        return self.prepared.placement

    @property
    def ownership(self) -> tuple[PlacementEmissionPlan, ...]:
        return self.prepared.module.plan.emission_plans

    def live_tensors(self) -> dict[str, torch.Tensor]:
        """All held canonical destinations, including non-emitting tied aliases."""
        return _destinations(self.prepared.module, self.prepared.specs, self.prepared.bindings)

    def source_specs(self) -> Mapping[str, LocalSpec]:
        """Global source geometry includes experts held by another EP rank."""
        return self.prepared.preparation.sharding.plan(self.placement)

    def destination_specs(self, dst: Placement) -> Mapping[str, LocalSpec]:
        return self.prepared.preparation.sharding.plan(dst)

    def _stage_emission_plans(
        self, synced_buffers: Iterable[str] | None
    ) -> tuple[PlacementEmissionPlan, ...]:
        buffers = self.prepared.preparation.metadata.inventory.buffers
        selected = set(buffers) if synced_buffers is None else set(synced_buffers)
        unknown = selected - set(buffers)
        if unknown:
            raise ShardError(f"V2 sync requires declared canonical buffer names, got {sorted(unknown)}")
        return tuple(
            plan
            for plan in self.ownership
            if plan.emitter_stage == self.placement.pp.rank
            and (plan.kind == "parameter" or plan.canonical_name in selected)
        )

    def whole_model_metadata(self) -> Iterator[tuple[str, str, list[int]]]:
        """Describe full tensors yielded by pipeline_gathered_weights() without reading their values."""
        specs = self.source_specs()
        # pipeline_gathered_weights() yields every tensor whose emitter_stage is 0
        # before any tensor whose emitter_stage is 1, and so on. vLLM requires
        # metadata() to use that same order. Python's stable sort keeps the existing
        # self.ownership order for plans that have the same emitter_stage.
        plans = sorted(self.ownership, key=lambda plan: plan.emitter_stage)
        for plan in plans:
            spec = specs[plan.canonical_name]
            yield (
                plan.canonical_name,
                str(torch_dtype(spec.dtype)).removeprefix("torch."),
                list(spec.full_shape),
            )

    def weight_metadata(self, *, dst: Placement, synced_buffers: Iterable[str] | None = None
                        ) -> Iterator[tuple[str, str, list[int]]]:
        specs = self.destination_specs(dst)
        for plan in self._stage_emission_plans(synced_buffers):
            spec = specs[plan.canonical_name]
            if spec.ep_local:
                yield plan.canonical_name, str(torch_dtype(spec.dtype)).removeprefix("torch."), list(spec.local_shape)

    def _require_ready(self) -> None:
        self.prepared.storage_snapshot()
        if any(len(record.consumer_stages) > 1 for record in self.ownership) and getattr(
            self.prepared, "synchronization", None
        ) is None:
            raise ShardError("V2 cross-stage weight export requires installed Phase 6 replica synchronization")
        if self.ready_handler is not None:
            self.ready_handler()

    def _source_group(self, spec: LocalSpec):
        return self.placement.etp.group if spec.expert_id is not None else self.placement.tp.group

    def _matching_ranks(self, dst: Placement, source: Mapping[str, LocalSpec],
                        plans: tuple[PlacementEmissionPlan, ...], *, supplied_full: bool) -> dict[bool, bool]:
        import torch.distributed as dist

        if supplied_full:
            # The provider owns reconstruction; neither matched local reuse nor
            # native TP/ETP matching agreement participates in this route.
            return {False: False, True: False}
        result = {}
        for expert, axis, target in ((False, self.placement.tp, dst.tp), (True, self.placement.etp, dst.etp)):
            needed = any(source[plan.canonical_name].sharded
                         and (source[plan.canonical_name].expert_id is not None) == expert for plan in plans)
            match = axis.size == target.size and axis.rank == target.rank
            if needed and axis.size > 1 and dist.is_initialized():
                group = cast(dist.ProcessGroup | None, axis.group)
                if (group is None or dist.get_world_size(group) != axis.size
                        or dist.get_rank(group) != axis.rank):
                    raise ShardError("V2 weight export source TP/ETP process group differs from placement")
                peers: list[object] = [None] * axis.size
                dist.all_gather_object(peers, match, group=group)
                match = all(peers)
            result[expert] = match
        return result

    def _expert_full(self, name: str, spec: LocalSpec, live: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Exchange one expert by declared identity; all EP peers participate."""
        import torch.distributed as dist

        axis = self.placement.ep
        group = cast(dist.ProcessGroup | None, axis.group)
        facts = self.prepared.preparation.sharding.tensor_metadata.get(name)
        if facts is None or facts.expert_id is None or facts.num_experts is None:
            raise ShardError(f"{name}: expert synchronization requires declared expert identity/count")
        if (group is None or not dist.is_initialized() or dist.get_world_size(group) != axis.size
                or dist.get_rank(group) != axis.rank):
            raise ShardError(f"{name}: source EP process group differs from placement")
        owner = next(rank for rank in range(axis.size)
                     if expert_range(facts.num_experts, axis.size, rank)[0] <= facts.expert_id
                     < expert_range(facts.num_experts, axis.size, rank)[1])
        if axis.rank == owner:
            if name not in live:
                raise ShardError(f"{name}: declared source EP owner holds no canonical tensor")
            value = gather_full(live[name].detach(), spec, self._source_group(spec)).contiguous()
        else:
            device = next(iter(live.values()), None)
            if device is None:
                raise ShardError(f"{name}: empty source stage needs an explicit materialized device")
            value = torch.empty(spec.full_shape, dtype=torch_dtype(spec.dtype), device=device.device)
        dist.broadcast(value, src=dist.get_process_group_ranks(group)[owner], group=group)
        return value

    def stream_weights(self, *, dst: Placement, synced_buffers: Iterable[str] | None = None,
                       full_provider: FullProvider | None = None) -> Iterator[tuple[str, torch.Tensor]]:
        self._require_ready()
        live, source, target = self.live_tensors(), self.source_specs(), self.destination_specs(dst)
        plans = self._stage_emission_plans(synced_buffers)
        matched = self._matching_ranks(dst, source, plans, supplied_full=full_provider is not None)
        plan = tensor_transfer_plan(plans, source, target, self.placement, dst, matched)
        for entry in plan.tensors:
            name = entry.canonical_name
            src, dest = entry.source, entry.destination
            if entry.action == 'gather_expert_axis':
                full = self._expert_full(name, src, live)
                if dest.ep_local:
                    yield name, dest.slice(full).clone(memory_format=torch.contiguous_format)
                del full
                continue
            if name not in live:
                raise ShardError(f"{name}: canonical emitting stage holds no source tensor")
            tensor = live[name].detach()
            if entry.action == 'slice_local':
                if dest.ep_local:
                    yield name, dest.slice(tensor).contiguous()
                continue
            if entry.action == 'reuse_local':
                if dest.ep_local:
                    yield name, tensor
                continue
            full = (full_provider(name, tensor, src) if full_provider is not None
                    else gather_full(tensor, src, self._source_group(src)))
            if tuple(full.shape) != src.full_shape or full.dtype != torch_dtype(src.dtype):
                raise ShardError(f"{name}: gathered source shape/dtype differs from its declared logical tensor")
            if dest.ep_local:
                yield name, dest.slice(full).clone(memory_format=torch.contiguous_format)
            del full

    def transfer_plan(self, *, dst: Placement) -> TransferPlan:
        """Analytic projection; execution separately validates live source groups."""
        source, target = self.source_specs(), self.destination_specs(dst)
        matched = {False: self.placement.tp.size == dst.tp.size and self.placement.tp.rank == dst.tp.rank,
                   True: self.placement.etp.size == dst.etp.size and self.placement.etp.rank == dst.etp.rank}
        return tensor_transfer_plan(self._stage_emission_plans(None), source, target,
                                    self.placement, dst, matched)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], *, strict: bool = True,
                     layout: str = "local") -> int:
        if layout not in ("local", "full"):
            raise ShardError(f"V2 canonical weights need local or full layout, got {layout!r}")
        if self.load_handler is None:
            raise ShardError("V2 canonical weight loading requires the synchronization owner's update transaction")
        return self.load_handler(weights, strict=strict, layout=layout)


__all__ = ["CanonicalTransfer", "WeightLoadHandler", "require_same_emission_plans"]
