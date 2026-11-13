"""Observe capture selection without introducing allocation or collectives there."""

import sys
from types import SimpleNamespace

import pytest
import torch

from isoexec.ops.collectives import byte_gather as B


@pytest.fixture
def state(monkeypatch):
    for name in ("_ADMIT", "_ADMIT_REASONS", "_POOLS", "_CAPTURE_PATHS", "_FIRST_CAPTURE_SKIP"):
        monkeypatch.setattr(B, name, {})
    monkeypatch.setattr(B, "_CAPTURED", [])
    monkeypatch.setattr(B, "_POOL_EVENTS", [])
    monkeypatch.setattr(B, "_DECLINED", set())
    monkeypatch.setattr(B, "_COUNTS", {key:0 for key in B._COUNTS})
    monkeypatch.setattr(B, "_eligible", lambda *args: True)
    metadata = SimpleNamespace(world=4, rank=0, reference=object())
    return metadata


@pytest.mark.parametrize("admitted,reason", [
    (False,"group_not_eagerly_admitted"), (True,"pool_capacity_not_eagerly_prepared"),
])
def test_capture_records_missing_preparation_without_vote_or_allocation(monkeypatch, state, admitted, reason):
    x = torch.empty(3, 7, dtype=torch.bfloat16)
    monkeypatch.setattr(B, "_capturing", lambda x: True)
    def forbidden(*args, **kwargs):
        raise AssertionError("capture must not allocate, rendezvous, vote or synchronize")
    ar = SimpleNamespace(_group_metadata=lambda group:state, _agree=forbidden, _SymOutPool=forbidden)
    monkeypatch.setattr(B, "_ar", lambda:ar)
    monkeypatch.setattr(torch.cuda, "mem_get_info", forbidden)
    if admitted:
        B._ADMIT[(state.reference, x.device)] = True
    with B.observe_capture() as observed:
        assert B.try_gather(x, 4, object(), out_dtype=torch.float32) is None
    paths = list(observed["capture_paths"].values())
    assert len(paths) == 1
    assert paths[0]["transport"] == "nccl" and paths[0]["reason"] == reason
    assert paths[0]["capture_python_calls"] == 1 and paths[0]["device"] == "cpu"
    assert B.transport_counts()["capture_skips"] == 1


def test_existing_eager_preparation_is_reused_and_separated_from_capture_counts(monkeypatch, state):
    capture = [False]
    allocations, votes = [], []
    x = torch.empty(3, 7, dtype=torch.bfloat16)
    B._ADMIT[(state.reference, x.device)] = True
    monkeypatch.setattr(B, "_capturing", lambda x:capture[0])
    class Pool:
        def __init__(self, cap, device, group, dtype):
            assert not capture[0]
            allocations.append(cap)
            self.cap = cap
            self.out = torch.empty(cap, device=device, dtype=dtype)
            self.h_out = SimpleNamespace(get_buffer=lambda rank, shape, dtype:self.out.view(shape), barrier=lambda:None)
    def agree(okay, *args):
        assert not capture[0]
        votes.append(okay)
        return okay
    ar = SimpleNamespace(_group_metadata=lambda group:state, _agree=agree, _SymOutPool=Pool)
    monkeypatch.setattr(B, "_ar", lambda:ar)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device:(1<<30, 2<<30))
    kernel = SimpleNamespace(gather=lambda x, peers, world, lo, hi, owner, dtype:
                              torch.empty(x.shape[0], x.shape[1]*(hi-lo), dtype=dtype))
    monkeypatch.setitem(sys.modules, "isoexec.ops.collectives._byte_gather_kernel", kernel)
    group = object()
    with B.observe_capture() as observed:
        B.try_gather(x, 4, group, out_dtype=torch.float32)
        capture[0] = True
        B.try_gather(x, 4, group, out_dtype=torch.float32)
        B.try_gather(x, 4, group, out_dtype=torch.float32)
    assert len(allocations) == len(votes) == 1
    assert len(observed["eager_pool_preparations"]) == 1
    paths = list(observed["capture_paths"].values())
    assert len(paths) == 1 and paths[0]["capture_python_calls"] == 2
    assert paths[0]["transport"] == "p2p" and paths[0]["reason"] == "eager_pool_ready"
    assert B.transport_counts()["p2p_columns"] == 3
    assert B.transport_counts()["capture_skips"] == 0


def test_disabled_capture_is_visible_and_cannot_be_mistaken_for_p2p(monkeypatch, state):
    monkeypatch.setattr(B, "_eligible", lambda *args:False)
    monkeypatch.setattr(B, "_ENABLED", False)
    monkeypatch.setattr(B, "_capturing", lambda x:True)
    with B.observe_capture() as observed:
        assert B.try_gather(torch.empty(2, 5), 4, object()) is None
    path = next(iter(observed["capture_paths"].values()))
    assert path["transport"] == "nccl" and path["reason"] == "disabled"
    counts = B.transport_counts()
    counts["capture_paths"][0]["shape"][0] = 999
    assert B.transport_counts()["capture_paths"][0]["shape"] == [2,5]
