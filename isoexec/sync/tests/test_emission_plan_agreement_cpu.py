"""Real Gloo agreement for the ordered plans used by weight export."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
from torch.multiprocessing.spawn import spawn

from isoexec.model.v2.ownership import CanonicalTensorOwnership, PlacementEmissionPlan
from isoexec.schema import ShardError
from isoexec.sync.v2 import require_same_emission_plans


def _plan(name: str) -> PlacementEmissionPlan:
    tensor = CanonicalTensorOwnership(name, "parameter", name)
    return PlacementEmissionPlan(tensor, (0,), 0, name, "first_consumer", ((0, (name,)),))


def _agreement_worker(rank: int, rendezvous: str) -> None:
    torch.distributed.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20)
    )
    try:
        plans = (_plan("first.weight"), _plan("second.weight"))
        require_same_emission_plans(plans)

        if rank == 1:
            plans = tuple(reversed(plans))
        with pytest.raises(ShardError, match="identical ordered emission_plans"):
            require_same_emission_plans(plans)
    finally:
        torch.distributed.destroy_process_group()


def test_emission_plan_order_agrees_across_trainer_ranks(tmp_path: Path) -> None:
    spawn(_agreement_worker, args=((tmp_path / "emission-plan-agreement").as_uri(),), nprocs=2, join=True)
