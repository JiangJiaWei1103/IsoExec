"""The rewritten graph keeps the existing SM90 sum and norm words, including graph replay."""

import json

import pytest
import torch

from isoexec.core.bindings import BoundOp
from isoexec.runtimes.sglang._residual_norm import fuse_add_rms_norm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _same(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _time(fn):
    for _ in range(2):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(32):
        graph.replay()
    end.record()
    end.synchronize()
    del output, graph
    return start.elapsed_time(end) * 1000 / 32


@pytest.mark.parametrize("width", [2048, 5120])
@pytest.mark.parametrize("rows", [0, 1, 176, 219, 400, 493, 512])
@pytest.mark.parametrize("zero_centered", [False, True])
def test_graph_outputs_and_replay(monkeypatch, width, rows, zero_centered):
    from isoexec.ops.norms.norms_sm90.integration import rms
    from isoexec.runtimes.sglang.tests.test_residual_norm_cpu import _body

    body, _ = _body(width, device="cuda")
    for node in body.graph.nodes:
        if isinstance(node.meta.get("val"), torch.Tensor):
            node.meta["val"] = torch.empty(rows, width, device="meta", dtype=torch.bfloat16)
    body.norm.slots.norm = BoundOp("norms.rms.pre_attn", "sm90_rms_v1", 1,
                                  "ops.norms.norms_sm90", {}, rms(zero_centered))
    generator = torch.Generator(device="cuda").manual_seed(51)
    x, residual = (torch.randint(-32768, 32768, (rows, width), device="cuda", dtype=torch.int16,
                                 generator=generator).view(torch.bfloat16) for _ in range(2))
    with torch.no_grad():
        expected = body(x, residual)
        if rows in (1, 219, 400) and zero_centered:
            timing_x, timing_residual = torch.randn_like(x), torch.randn_like(residual)
            before = _time(lambda: body(timing_x, timing_residual))
        monkeypatch.setenv("ISOEXEC_SGLANG_FUSE_ADD_RMS", "1")
        assert fuse_add_rms_norm(body) == 1
        got = body(x, residual)
        for a, b in zip(got, expected):
            _same(a, b)
        retained = tuple(t.clone() for t in got)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = body(x, residual)
        for _ in range(3):
            x.normal_(); residual.normal_()
            graph.replay()
            h = x + residual
            _same(captured[0], body.norm.slots.norm(h, body.norm.weight, body.norm.eps))
            _same(captured[1], h)
        for a, b in zip(got, retained):
            _same(a, b)
        if rows in (1, 219, 400) and zero_centered:
            print(json.dumps({"case": "add_rms_norm", "M": rows, "N": width,
                              "before_us": before,
                              "after_us": _time(lambda: body(timing_x, timing_residual)),
                              "bitwise": "passed"}), flush=True)
