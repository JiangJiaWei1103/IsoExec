"""The native CUDA-graph initializer owns warmup; this wrapper only observes it."""

import json
from types import SimpleNamespace

import pytest
import torch

from isoexec.ops.collectives import byte_gather as B
from isoexec.runtimes.sglang._byte_gather import observe_cuda_graphs
from isoexec.runtimes.sglang.model import SglangModel


def _model():
    model = SglangModel.__new__(SglangModel)
    torch.nn.Module.__init__(model)
    model._tp_group = SimpleNamespace(size=lambda:4)
    model._embedding_name = "embed"
    model.head = torch.nn.Linear(1,1)
    return model


def test_initializer_is_called_once_and_records_only_this_capture(monkeypatch, capsys):
    monkeypatch.setattr(B, "_CAPTURE_PATHS", {})
    calls = []
    result = object()
    group = object()
    def initialize(runner, flag, *, extra):
        calls.append((flag,extra))
        runner.decode_cuda_graph_capture_bs = [1,4]
        x = torch.empty(4,8)
        B._record_capture(x, 4, group, owner=torch.zeros(4,dtype=torch.int64), out_dtype=x.dtype,
                          transport="p2p", reason="eager_pool_ready")
        B._record_capture(x, 4, group, owner=None, out_dtype=torch.float32,
                          transport="nccl", reason="pool_capacity_not_eagerly_prepared")
        return result
    runner = SimpleNamespace(model=_model())
    assert observe_cuda_graphs(initialize)(runner, False, extra="unchanged") is result
    assert calls == [(False,"unchanged")]
    report = runner._isoexec_byte_gather_capture
    assert report["expected_modes"] == ["owners","columns"]
    assert report["captured_modes"] == ["columns","owners"]
    assert report["all_expected_modes_observed"]
    assert report["captured_p2p_python_calls"] == report["captured_nccl_python_calls"] == 1
    assert not report["counts_are_cuda_graph_replays"]
    assert B._OBSERVATION.get() is None
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert json.loads(last.removeprefix("[ISOEXEC-SGLANG] byte gather ")) == report


def test_other_models_keep_the_original_initializer(monkeypatch, capsys):
    def forbidden():
        raise AssertionError("non-IsoExec model was observed")
    monkeypatch.setattr(B, "observe_capture", forbidden)
    runner = SimpleNamespace(model=torch.nn.Linear(1,1))
    assert observe_cuda_graphs(lambda actual:actual)(runner) is runner
    assert capsys.readouterr().out == ""
    assert not hasattr(runner, "_isoexec_byte_gather_capture")


def test_failed_capture_preserves_the_original_error_and_emits_status(capsys):
    runner = SimpleNamespace(model=_model())
    def initialize(actual):
        raise ValueError("original capture failure")
    with pytest.raises(ValueError, match="original capture failure"):
        observe_cuda_graphs(initialize)(runner)
    assert runner._isoexec_byte_gather_capture["error_type"] == "ValueError"
    assert not runner._isoexec_byte_gather_capture["all_expected_modes_observed"]
    assert B._OBSERVATION.get() is None
    assert "decode_cuda_graph_initialization" in capsys.readouterr().out
