"""Bounded barrier fusion under mutable odd-call graphs and changing token counts.

precompile_sm90 runs without CUDA; check_group shares an existing four-rank
worker with the other validation checks.
"""

import datetime
import json
import os
import socket
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

triton = pytest.importorskip("triton")
import triton.language as tl


@triton.jit(do_not_specialize=["N"])
def _pattern(P, EPOCH, N: tl.int32, RANK: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    step = tl.load(EPOCH)
    value = step.to(tl.float32) * 16.0 + RANK + (i % 17).to(tl.float32) * 0.125
    tl.store(P + i, value, i < N)


@triton.jit(do_not_specialize=["N"])
def _snapshot(P, EPOCH, HISTORY, N: tl.int32, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    step = tl.load(EPOCH).to(tl.int64) - 1
    value = tl.load(P + i, i < N, other=0)
    tl.store(HISTORY + step * N + i, value, i < N)


def precompile_sm90(*, persistent=False):
    """Compile the production aligned-pointer variants before allocating GPUs."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from isoexec.ops.collectives.pik import codegen as CG

    records = []

    def compile_kernel(fn, constants, pointers, scalar_alignment=()):
        signature = {name: ("constexpr" if name in constants else pointers.get(name, "i32"))
                     for name in fn.arg_names}
        attrs = {(i,): ([['tt.divisibility', 16]] if name in pointers or name in scalar_alignment else [])
                 for i, name in enumerate(fn.arg_names) if name not in constants}
        kernel = triton.compile(ASTSource(fn, signature, constants, attrs),
                                target=GPUTarget("cuda", 90, 32), options={"num_warps": 4})
        records.append({"kernel": fn.__name__, "constants": constants, "hash": kernel.hash})

    for push in (False, True):
        for bf16_root in (False, True):
            output = "*bf16" if bf16_root else "*fp32"
            pointers = {f"in{i}": "*fp32" for i in range(4)}
            pointers |= {f"out{i}": output for i in range(4 if push else 1)}
            pointers |= {f"fl{i}": "*i32" for i in range(4)}
            pointers |= {"self_fl": "*i32", "ep_ptr": "*i32"}
            for vec in (1, 4):
                factory = CG.persistent_fused_p2p_allreduce_kernel if persistent else CG.fused_p2p_allreduce_kernel
                fn = factory(4, push, False, bf16_root, vec)
                compile_kernel(fn, {"BLOCK": 2048, "WORLD": 4}, pointers,
                               () if persistent else ("my_slot0", "my_slot1", "wbase1", "NB"))
            # The unchanged reference and its vec=4 admission comparison.
            for vec in (1, 4):
                ref = CG.p2p_allreduce_kernel(4, push, False, bf16_root, vec=vec)
                ptrs = {name: kind for name, kind in pointers.items()
                        if name.startswith(("in", "out"))}
                for base_aligned in ((False, True) if push else (True,)):
                    for count_aligned in (False, True):
                        aligned = (("base",) if base_aligned else ()) + (("n",) if count_aligned else ())
                        compile_kernel(ref, {"BLOCK": 1024}, ptrs, aligned)
    fn = CG.tree_reduce_kernel(4)
    for aligned in ((), ("N", "stride_pl")):
        compile_kernel(fn, {"BLOCK": 1024}, {"p_ptr": "*fp32", "o_ptr": "*fp32"}, aligned)
    for rank in range(4):
        compile_kernel(_pattern, {"RANK": rank, "BLOCK": 1024}, {"P": "*fp32", "EPOCH": "*i32"})
    compile_kernel(_snapshot, {"BLOCK": 1024}, {"P": "*bf16", "EPOCH": "*i32", "HISTORY": "*bf16"})
    return records


def _same(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


def _time(graph, group):
    for _ in range(2):
        graph.replay()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(8):
        graph.replay()
    end.record()
    end.synchronize()
    value = torch.tensor(begin.elapsed_time(end) * 1000 / 8, device="cuda")
    dist.all_reduce(value, op=dist.ReduceOp.MAX, group=group)
    return value.item()


@torch.no_grad()
def check_group(rank, world, group, *, short=False, persistent=False):
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    import pik.allreduce as ar

    assert world == 4, "the production decode geometry needs a four-rank check"
    ar.set_root_cast_enabled(True)
    ar.set_fused_persistent_enabled(persistent)
    ar._PERSISTENT_GROUP.clear()
    ar.set_fused_enabled(False)
    ar._FUSED_GROUP.clear()
    steps = 8
    timings = []
    # The two real widths, recovered request capacities, and the EOS tail.
    cases = ((1, 5120), (219, 5120), (1, 2048), (493, 2048)) if short and persistent else (
            ((1, 5120), (220, 5120), (1, 2048), (493, 2048)) if short else (
             (1, 5120), (2, 5120), (176, 5120), (219, 5120), (220, 5120),
             (1, 2048), (2, 2048), (400, 2048), (493, 2048)))
    for rows, width in cases:
        n = rows * width
        partial = torch.randn(n, device="cuda", dtype=torch.float32) * 0.1
        ar.set_fused_enabled(False)
        ar._FUSED_GROUP.clear()
        for _ in range(2):
            ar.tree_all_reduce_rounded(partial, group)
        before = torch.cuda.CUDAGraph()
        with torch.cuda.graph(before):
            old = ar.tree_all_reduce_rounded(partial, group)
        before.replay()
        torch.cuda.synchronize()  # capture records the computation; initialize its output before comparing
        ar.set_fused_enabled(True)
        ar._FUSED_GROUP.clear()
        persistent_before = ar.fused_counts()["persistent_calls"]
        for _ in range(2):
            eager = ar.tree_all_reduce_rounded(partial, group)
        _same(eager, old)
        epoch = torch.zeros((), device="cuda", dtype=torch.int32)
        history = torch.empty((steps, n), device="cuda", dtype=torch.bfloat16)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            epoch.add_(1)
            _pattern[(triton.cdiv(n, 1024),)](partial, epoch, n, rank, 1024, num_warps=4)
            actual = ar.tree_all_reduce_rounded(partial, group)
            _snapshot[(triton.cdiv(n, 1024),)](actual, epoch, history, n, 1024, num_warps=4)
        for step in range(steps):
            if rank == step % world:
                time.sleep(0.0001)
            graph.replay()
            if step == 3:
                # An eager call between odd graph replays changes Python's
                # staging phase. It must not break the captured fixed phase.
                ar.tree_all_reduce_rounded(partial, group)
        torch.cuda.synchronize()
        offsets = (torch.arange(n, device="cuda", dtype=torch.int32) % 17).float() * .125
        for step in range(1, steps + 1):
            leaves = [offsets + (step * 16 + r) for r in range(world)]
            while len(leaves) > 1:
                leaves = [leaves[j] + leaves[j+1] for j in range(0, len(leaves), 2)]
            _same(history[step-1], leaves[0].bfloat16())
        # Independent owned output survives later calls to the same pools.
        retained = eager.clone()
        # Re-time the old graph after the mutable-input proof, so both plans
        # consume exactly the same current partial words.
        before_us = _time(before, group)
        after = torch.cuda.CUDAGraph()
        with torch.cuda.graph(after):
            timed = ar.tree_all_reduce_rounded(partial, group)
        fused_us = _time(after, group)
        _same(eager, retained)
        assert ar.fused_counts()["calls"] > 0
        row = {"M": rows, "N": width, "before_us": before_us, "fused_us": fused_us}
        if persistent:
            assert ar.fused_counts()["persistent_calls"] > persistent_before
            assert ar.fused_counts()["persistent_admitted"] > 0
            row["persistent_us"] = fused_us
            ar.set_fused_persistent_enabled(False)
            ar._PERSISTENT_GROUP.clear()
            for _ in range(2):
                ar.tree_all_reduce_rounded(partial, group)
            atomic = torch.cuda.CUDAGraph()
            with torch.cuda.graph(atomic):
                atomic_out = ar.tree_all_reduce_rounded(partial, group)
            row["atomic_us"] = _time(atomic, group)
            _same(atomic_out, timed)
            ar.set_fused_persistent_enabled(True)
            ar._PERSISTENT_GROUP.clear()
            del atomic, atomic_out
        timings.append(row)
        del before, old, graph, actual, after, timed, history, epoch, partial, eager, retained
        torch.cuda.synchronize()
    # NaNs, infinities, signed zeros and FP32 subnormals. Counts 1025/1039
    # exercise runtime tail classes 1/15 without a new compiled size variant.
    from pik import ar_branch as branch
    saved_force = branch._FORCE[0]
    try:
        for push in (False, True):
            branch._FORCE[0] = int(push)
            # A subnormal that survives the complete sum and root round. A
            # mixed NaN row or opposite-sign cancellation cannot prove this.
            partial = torch.zeros(4096, device="cuda", dtype=torch.float32)
            partial.view(torch.int32)[:2] = torch.tensor([0x00010000, -(2**31)],
                                                         device="cuda", dtype=torch.int32)
            expected = torch.zeros_like(partial)
            expected.view(torch.int32)[:2] = torch.tensor([0x00040000, -(2**31)],
                                                          device="cuda", dtype=torch.int32)
            fp32 = ar.tree_all_reduce(partial, group, root_dtype=torch.float32).clone()
            bf16 = ar.tree_all_reduce_rounded(partial, group)
            _same(fp32, expected)
            _same(bf16, expected.bfloat16())
            assert fp32.view(torch.int32)[0].item() == 0x00040000
            assert bf16.view(torch.int16)[0].item() == 4  # nonzero BF16 subnormal
            assert fp32.view(torch.int32)[1].item() == -(2**31)
            assert bf16.view(torch.int16)[1].item() == -32768
            for count in ((1025, 1039, 2049, 4111, 73729, 73743) if persistent else
                          (1025, 1039, 2049, 4111)):
                n = count * world if push else count
                partial = torch.randn(n, device="cuda")
                words = torch.tensor([0, -(2**31), 1, -(2**31)+1, 0x7f800000, -0x800000,
                                      0x7fc01234, -1], device="cuda", dtype=torch.int32).roll(rank)
                partial.view(torch.int32)[:words.numel()] = words
                expected = ar._tree_all_reduce_nccl(partial, group, None, torch.bfloat16)
                _same(ar.tree_all_reduce_rounded(partial, group), expected)
    finally:
        branch._FORCE[0] = saved_force
    admitted = ar.fused_counts()["admitted"]
    original_agree = ar._agree
    def no_admission(*args, **kwargs):
        raise AssertionError("new token count repeated a host synchronization")
    ar._agree = no_admission
    try:
        for n in (8192, 16384, 32768):
            ar.tree_all_reduce_rounded(torch.zeros(n, device="cuda"), group)
    finally:
        ar._agree = original_agree
    assert ar.fused_counts()["admitted"] == admitted
    assert ar.fused_counts()["rejected"] == 0, ar.fused_counts()
    assert ar.transport_counts()["p2p_fallbacks"] == 0, ar.transport_counts()
    if persistent:
        assert ar.fused_counts()["persistent_calls"] > 0 and ar.fused_counts()["persistent_admitted"] > 0
    if rank == 0:
        print("BOUNDED_FUSED=" + json.dumps({"world": world, "bitwise": "passed",
              "mutable_odd_graphs": True, "eager_graph_alternation": True,
              "persistent": persistent, "timings": timings, "counts": ar.fused_counts()}), flush=True)


def _worker(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=60))
    check_group(rank, world, dist.group.WORLD)
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="four SM90 GPUs required")
def test_bounded_fused_graphs_and_admission_classes():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(4, port), nprocs=4, join=True)
