"""Expert-grid admission from global tensor ownership, before local materialization."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isoexec.schema import ShardError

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


__all__ = ["has_expert_tensors", "validate_expert_mesh"]
