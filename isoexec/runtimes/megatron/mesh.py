"""Expert-grid admission from global tensor ownership, before local materialization."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from isoexec.schema import Axis, Placement, ShardError

if TYPE_CHECKING:
    from isoexec.nn.inspect import Inventory


def has_expert_tensors(inventory: Inventory) -> bool:
    """Held expert declarations remain relevant even in unexecuted subtrees."""
    return any(tensor.shard.kind == "expert"
               for table in (inventory.tensors, inventory.buffers) for tensor in table.values())


def validate_expert_mesh(inventory: Inventory, *, tp: int, ep: int, etp: int) -> None:
    """Keep the qualified expert coupling; dense trees have no expert reduction owner.

    At EP=1 the internal Placement aliases ETP to dense TP. Native Megatron may
    independently create singleton expert-TP groups for a dense model, whose
    parameters all use the dense data-parallel groups.
    """
    if not has_expert_tensors(inventory):
        if ep != 1:
            raise ShardError("expert parallelism (ep>1) needs declared expert tensors; this model has none")
        allowed = (1, tp)
    else:
        allowed = (tp if ep == 1 else 1,)
    if etp not in allowed:
        raise ShardError(f"expert_tensor_parallel_size={etp} must be one of {allowed} "
                         f"for expert_model_parallel_size={ep} and the model's declared tensor ownership")


def validate_native_groups(inventory: Inventory, placement: Placement, groups: Any) -> None:
    """Check live group sizes, ranks and membership before a native host executes."""
    if groups is None:  # Offline construction and standalone, non-DDP hosts.
        return
    import torch.distributed as dist

    if not dist.is_initialized():
        raise ShardError("Native process-group validation requires initialized distributed state")
    world = placement.tp.size * placement.pp.size * placement.dp.size * placement.cp.size
    if dist.get_world_size() != world:
        raise ShardError(f"Native world size {dist.get_world_size()} differs from TP*PP*DP*CP={world}")

    def check(name: str, axis: Axis) -> None:
        group = getattr(groups, name, None)
        if group is None:
            raise ShardError(f"Native {name} group is missing")
        if dist.get_world_size(group) != axis.size or dist.get_rank(group) != axis.rank:
            raise ShardError(f"Native {name} group size/rank differs from the authored placement")
        if axis.group is None:
            if axis.size != 1:
                raise ShardError(f"Authored {name} placement has no group at degree {axis.size}")
        elif dist.get_process_group_ranks(group) != dist.get_process_group_ranks(cast(Any, axis.group)):
            raise ShardError(f"Native {name} group membership/order differs from the authored placement")

    for name in ("tp", "pp", "dp", "cp", "ep"):
        check(name, getattr(placement, name))
    if has_expert_tensors(inventory):
        check("expt_tp", placement.etp)


__all__ = ["has_expert_tensors", "validate_expert_mesh", "validate_native_groups"]
