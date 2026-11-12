"""Identical GEMM/EP kernels and live pointers through memoized launch, eager and captured."""

import gc
import json
import statistics
import time
import weakref

import pytest
import torch

from isoexec.ops.collectives.pik_bootstrap import ensure_pik
from isoexec.ops.mm import mm_batch_invariant as V
from isoexec.ops.mm import mm_tiles as T

ensure_pik()
from pik import fastlaunch as F  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("m,k,n,dtype", [(1, 2048, 256, torch.float32), (512, 5120, 4120, torch.bfloat16),
                                         (600, 2048, 3088, torch.bfloat16), (1023, 128, 137, torch.bfloat16)])
def test_live_operands_and_graph_replay(monkeypatch, m, k, n, dtype):
    monkeypatch.setattr(F, "_ENABLED", True)
    g = torch.Generator(device="cuda").manual_seed(1301)
    cfg = T._STOCK_CFG[dtype]
    with torch.no_grad():
        x = torch.randn(m, k, device="cuda", dtype=dtype, generator=g)
        w = torch.randn(n, k, device="cuda", dtype=dtype, generator=g)
        for _ in range(3):
            T._run_tiled(x, w.t(), cfg)
        count = F.fastlaunch_counts()["served"]
        x2, w2 = x.clone(), w.clone()
        got = T._run_tiled(x2, w2.t(), cfg)
        ref = V.matmul_persistent(x2, w2.t())
        assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
        assert F.fastlaunch_counts()["served"] > count
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = T._run_tiled(x, w.t(), cfg)
            for scale in (0.05, 2**-70):
                x.copy_(torch.randn(m, k, device="cuda", dtype=dtype, generator=g) * scale)
                graph.replay()
                expected = V.matmul_persistent(x, w.t())
                assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
        torch.cuda.current_stream().wait_stream(stream)
        del got, ref, x2, w2, out, expected, graph
        xref, wref = weakref.ref(x), weakref.ref(w)
        del x, w
        gc.collect()
        assert xref() is None and wref() is None, "launch memo retained admitting operands"


def test_host_submission_latency(monkeypatch):
    monkeypatch.setattr(F, "_ENABLED", True)
    with torch.no_grad():
        for k, n in ((128, 128), (5120, 4120)):
            x = torch.randn(512, k, device="cuda", dtype=torch.bfloat16)
            w = torch.randn(n, k, device="cuda", dtype=x.dtype)
            cfg = T._STOCK_CFG[x.dtype]
            calls = {"stock": lambda x=x, w=w: V.matmul_persistent(x, w.t()),
                     "memo": lambda x=x, w=w, cfg=cfg: T._run_tiled(x, w.t(), cfg)}
            samples = {}
            for name, fn in calls.items():
                for _ in range(3):
                    fn()
                times = []
                for _ in range(10):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for _ in range(20):
                        result = fn()
                    times.append((time.perf_counter() - start) * 1e6 / 20)
                    del result
                samples[name] = statistics.median(times)
            print(json.dumps({"case": "host submission, same stock GEMM", "M": 512, "K": k, "N": n,
                              "host_us_per_call": samples}), flush=True)


def test_repeated_operand_then_distinct_operands_keep_stock_bits(monkeypatch):
    monkeypatch.setattr(F, "_ENABLED", True)
    before = F.fastlaunch_counts()["rejected"]
    with torch.no_grad():
        x = torch.randn(91, 91, device="cuda", dtype=torch.bfloat16)
        cfg = T._STOCK_CFG[x.dtype]
        for rhs in (x, x.clone()):
            got = T._run_tiled(x, rhs, cfg)
            expected = V.matmul_persistent(x, rhs)
            assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))
    assert F.fastlaunch_counts()["rejected"] > before


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_launch_memo_separates_cuda_devices(monkeypatch):
    monkeypatch.setattr(F, "_ENABLED", True)
    before = F.fastlaunch_counts()["admitted"]
    with torch.no_grad():
        for device in (0, 1):
            with torch.cuda.device(device):
                x = torch.randn(73, 128, device="cuda", dtype=torch.bfloat16)
                w = torch.randn(149, 128, device="cuda", dtype=x.dtype)
                cfg = T._STOCK_CFG[x.dtype]
                T._run_tiled(x, w.t(), cfg)
                got = T._run_tiled(x, w.t(), cfg)
                expected = V.matmul_persistent(x, w.t())
                assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))
    assert F.fastlaunch_counts()["admitted"] >= before + 2


def test_unseen_m_reuses_triton_specialization_and_rebinds_grid(monkeypatch):
    from triton.runtime.jit import JITFunction
    monkeypatch.setattr(F,'_ENABLED',True)
    cfg=T._STOCK_CFG[torch.bfloat16]
    w=torch.randn(157,128,device='cuda',dtype=torch.bfloat16)
    with torch.no_grad():
        for m in (1,512,513):
            x=torch.randn(m,128,device='cuda',dtype=w.dtype)
            T._run_tiled(x,w.t(),cfg)
        before=F.fastlaunch_counts()['admitted']
        def no_compile(*args,**kwargs):
            raise AssertionError('new M within a warmed specialization caused compilation')
        monkeypatch.setattr(JITFunction,'_do_compile',no_compile)
        for m in (2,7,16,31,32,64,127,128,176,257,400,511,528,529,600,1023):
            x=torch.randn(m,128,device='cuda',dtype=w.dtype)
            got=T._run_tiled(x,w.t(),cfg)
            ref=V.matmul_persistent(x,w.t())
            assert torch.equal(got.view(torch.uint8),ref.view(torch.uint8))
        assert F.fastlaunch_counts()['admitted']==before
