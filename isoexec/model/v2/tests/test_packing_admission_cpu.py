"""Native admission finishes lazy packing without stealing host-owned storage."""

from pathlib import Path

import pytest
import torch

import isoexec.nn as inn
from isoexec.model.v2.tests.test_prepare_cpu import _fixture, _materialize, _run
from isoexec.model.v2.tests.test_scoped_refresh_cpu import _Owner
from isoexec.ops.mm import packed_proj as projections
from isoexec.ops.moe.moe_sm90 import packed_experts as experts
from isoexec.ops.moe.moe_sm90 import param_storage
from isoexec.schema import ShardError
from isoexec.storage import prepare_packed_storage, release_packing_to_storage_owner


def test_preparation_stabilizes_first_forward_and_retires_foreign_packing(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ISOEXEC_MOE_PACKED_EXPERTS", "1")
    mixer = inn.Attention(hidden=16, heads=4, kv_heads=2, head_dim=4, rope_theta=10000)
    _, preparation, stages, checkpoint, _ = _fixture(tmp_path, ((0, 2),), mixer=mixer)
    (prepared,) = _materialize(stages, preparation, checkpoint)
    other = _Owner()
    projections.attach(other)
    experts.attach(other)
    try:
        epoch = param_storage.SYNC_EPOCH
        before = prepared.storage_snapshot()
        prepare_packed_storage(prepared.module)
        with pytest.raises(ShardError, match="tensor storage or OP bindings changed"):
            prepared.require_storage_snapshot(before)
        current = prepared.storage_snapshot()
        assert not list(other.buffers())
        _run((prepared,))
        prepared.require_storage_snapshot(current)
        assert param_storage.SYNC_EPOCH == epoch

        prepare_packed_storage(other)
        assert other.projection.operand() is not None and other.mixture.operands() is not None
        prepared.require_storage_snapshot(current)

        # Revalidation occurs after DDP takes storage. Retire our unused packed
        # buffers without cloning/rebinding the host's newly owned parameters.
        projection_bucket = torch.full((4, 3), 9.0)
        expert_bucket = torch.full((4, 3), 8.0)
        other.projection.q.data = projection_bucket[:2]
        gate = other.mixture.held_experts()[0].gate
        gate.data = expert_bucket[:2]
        pointers = (other.projection.q.data_ptr(), gate.data_ptr())
        prepare_packed_storage(other)
        assert other.projection.operand() is None and other.mixture.operands() is None
        assert pointers == (other.projection.q.data_ptr(), gate.data_ptr())
        assert not list(other.buffers())
        assert torch.equal(other.projection.q, projection_bucket[:2]) and torch.equal(gate, expert_bucket[:2])
        prepared.require_storage_snapshot(current)
        assert param_storage.SYNC_EPOCH == epoch

        # Releasing another owner's aliases cannot revoke this owner's storage.
        release_packing_to_storage_owner(other)
        prepared.require_storage_snapshot(current)
        expected = _run((prepared,))
        release_packing_to_storage_owner(prepared.module)
        assert torch.equal(_run((prepared,)), expected)
        with pytest.raises(ShardError, match="tensor storage or OP bindings changed"):
            prepared.require_storage_snapshot(current)
        assert param_storage.SYNC_EPOCH == epoch
    finally:
        for owner in (prepared.module, other):
            release_packing_to_storage_owner(owner)
