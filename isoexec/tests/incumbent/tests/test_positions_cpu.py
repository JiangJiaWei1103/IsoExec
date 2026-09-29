"""The public signature works without hidden packed-sequence arguments."""

import inspect

import pytest
import torch

from isoexec.tests.incumbent.stack import (
    Stack,
    positions_fn,
    positions_for_packed,
)


def test_public_signature_and_single_sequence():
    assert tuple(inspect.signature(Stack.positions_fn).parameters) == ("self", "token_ids", "grid_thw")
    ids = torch.tensor([9, 1, 5], dtype=torch.int64, device="cpu")
    assert positions_fn(ids).tolist() == [0, 1, 2]
    assert ids.tolist() == [9, 1, 5]


def test_rectangular_and_ragged_batches_restart_positions_per_sequence():
    ids = torch.zeros((2, 3), dtype=torch.int64, device="cpu")
    assert positions_fn(ids).tolist() == [0, 1, 2, 0, 1, 2]
    flat = ids.flatten()
    cu = torch.tensor([0, 1, 4, 6], dtype=torch.int32, device="cpu")
    assert positions_for_packed(positions_fn, flat, cu).tolist() == [0, 0, 1, 2, 0, 1]


def test_inconsistent_packed_boundaries_refuse():
    ids = torch.zeros((4,), dtype=torch.int64, device="cpu")
    for values in ([1, 4], [0, 3], [0, 3, 2, 4]):
        cu = torch.tensor(values, dtype=torch.int32, device="cpu")
        with pytest.raises(ValueError, match="cu_seqlens"):
            positions_for_packed(positions_fn, ids, cu)


def test_visual_grid_refuses_by_its_public_field_name():
    ids = torch.zeros((4,), dtype=torch.int64, device="cpu")
    grid = torch.tensor([[1, 2, 2]], dtype=torch.int64, device="cpu")
    with pytest.raises(ValueError, match="grid_thw"):
        positions_fn(ids, grid)
