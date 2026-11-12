"""Bounded decode fusion: preserve the fixed tree, graph replay, and large-grid fallback."""

import datetime
import json
import os
import socket
import statistics

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _same(a, b):
    word = torch.int32 if a.dtype == torch.float32 else torch.int16
    assert torch.equal(a.view(word), b.view(word))


def _time(graph):
    for _ in range(3):
        graph.replay()
    samples = []
    for _ in range(10):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 10)
    value = torch.tensor(statistics.median(samples), device="cuda")
    dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return value.item()


def _worker(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev,
                            timeout=datetime.timedelta(seconds=90))
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    import pik.allreduce as ar

    group = dist.group.WORLD
    assert ar.p2p_available(group), "P2P must engage; fallback is not a fusion test"
    cases = [(176, 5120, torch.float32, None), (400, 2048, torch.float32, None),
             (176, 5120, torch.float32, torch.bfloat16), (16, 5120, torch.bfloat16, None),
             (1024, 5120, torch.float32, None)]
    for m, n, dtype, root in cases:
        g = torch.Generator(device=dev).manual_seed(1190 + rank)
        partial = (torch.randn(m, n, device=dev, generator=g) * 0.1).to(dtype)
        graphs, outputs, times = [], [], {}
        before_calls = ar.fused_counts()["calls"]
        before_rejected = ar.fused_counts()["rejected"]
        for fused in (False, True):
            ar.set_fused_enabled(fused)
            ar._FUSED_GROUP.clear()  # Every rank changes phase together; settle a fresh vote.
            for _ in range(3):
                ar._tree_all_reduce_p2p(partial, group, None, root)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = ar._tree_all_reduce_p2p(partial, group, None, root)
            graphs.append(graph)
            outputs.append(output)
            times["fused" if fused else "before"] = _time(graph)
        for step in range(3):
            partial.copy_((torch.randn(m, n, device=dev, generator=g) * (2.0**(-70) if step == 1 else 10)).to(dtype))
            if step == 1:
                edge = ([0, -(2**31), 1, -(2**31) + 1, 0x00800000, -0x7f800000]
                        if dtype == torch.float32 else [0, -32768, 1, -32767, 128, -32640])
                word = torch.int32 if dtype == torch.float32 else torch.int16
                partial.view(word).flatten()[:len(edge)] = torch.tensor(edge, device=dev, dtype=word).roll(rank)
            graphs[0].replay()
            reference = outputs[0].clone()
            graphs[1].replay()
            _same(outputs[1], reference)
        count = partial.numel()
        if ar._p2p_shot(count, partial.element_size(), world):
            count //= world
        oversized = (count + 1023) // 1024 > 2 * torch.cuda.get_device_properties(dev).multi_processor_count
        if oversized:
            # The oversized grid must never attempt the in-kernel barrier.
            assert ar.fused_counts()["rejected"] > before_rejected
            assert ar.fused_counts()["calls"] == before_calls
        else:
            assert ar.fused_counts()["calls"] > before_calls
        if rank == 0:
            print(json.dumps({"case": "PIK decode", "M": m, "N": n, "wire": str(dtype),
                              "root": str(root), "median_us": times}), flush=True)
        del graphs, outputs, graph, output, reference
        torch.cuda.synchronize()
    ar._FLAGS.clear()
    ar._FLAG_KEEP.clear()
    ar._SYM.clear()
    ar._SYM_IN.clear()
    ar._SYM_OUT.clear()
    ar._CAPTURED_POOLS.clear()
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires multiple SM90 GPUs")
def test_decode_fusion_bits_graph_and_prefill_fallback():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    world = int(os.environ.get("ISOEXEC_TEST_EP_WORLD", "2"))
    mp.spawn(_worker, args=(world, port), nprocs=world, join=True)
