"""Raw-word and odd-call graph checks of the qualified four-rank byte gathers.

check_group can run inside another multi-rank validation worker to share startup.
"""

import datetime
import json
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def precompile_sm90():
    """Populate the exact aligned-pointer Triton variants without a CUDA context."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from isoexec.ops.collectives import _byte_gather_kernel as K

    variants = []
    for width, word, widen, lo, hi in ((65536, 'i16', True, 0, 4), (62080, 'i16', True, 0, 4),
                                      (62080, 'i16', False, 0, 4), (62080, 'i32', False, 0, 4),
                                      (137, 'i16', False, 1, 3), (137, 'i32', False, 1, 3)):
        constants = {'N':width, 'WORLD':4, 'LO':lo, 'HI':hi, 'WIDEN':widen, 'BLOCK':1024}
        pointers = {f'P{i}':f'*{word}' for i in range(8)} | {'OUT':'*i32' if widen else f'*{word}'}
        variants.append((K._columns, constants, pointers))
    for width, word, owner in ((137,'i16','i64'), (137,'i32','i64'), (2048,'i16','i64'),
                               (137,'i16','i32'), (137,'i32','i32'), (2048,'i16','i32')):
        constants = {'H':width, 'WORLD':4, 'BLOCK':1024}
        pointers = {f'P{i}':f'*{word}' for i in range(8)} | {'OUT':f'*{word}', 'OWNER':f'*{owner}'}
        variants.append((K._owners, constants, pointers))
    compiled = []
    for fn, constants, pointers in variants:
        signature = {name:('constexpr' if name in constants else 'i32' if name == 'ROWS' else pointers[name])
                     for name in fn.arg_names}
        attrs = {(i,):([['tt.divisibility',16]] if name in pointers else [])
                 for i,name in enumerate(fn.arg_names) if name not in constants}
        kernel = triton.compile(ASTSource(fn, signature, constants, attrs),
                                target=GPUTarget('cuda',90,32), options={'num_warps':4})
        compiled.append({'kernel':fn.__name__, 'constants':constants, 'hash':kernel.hash})
    return compiled


def _same(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _reference(x, group, *, owner=None, select=None, out_dtype=None):
    world = dist.get_world_size(group)
    if owner is None:
        parts = [torch.empty_like(x) for _ in range(world)]
        dist.all_gather(parts, x.contiguous(), group=group)
        lo, hi = (0, world) if select is None else select
        out = torch.cat(parts[lo:hi], dim=-1)
    else:
        flat = x.new_empty(world*x.shape[0], x.shape[1])
        dist.all_gather_into_tensor(flat, x.contiguous(), group=group)
        out = flat.view(world, *x.shape)[owner, torch.arange(x.shape[0], device=x.device)]
    return out if out_dtype is None else out.to(out_dtype)


def _words(rows, width, rank, dtype):
    word_dtype = torch.int16 if dtype in (torch.bfloat16, torch.float16) else torch.int32
    words = (torch.arange(rows*width, device='cuda', dtype=torch.int32)*40503 + rank*8191).to(word_dtype)
    special = ([0, -32768, 1, 0x7f80, -128, 0x7fc1, 0x7f81, -1] if word_dtype == torch.int16 else
               [0, -(2**31), 1, 0x7f800000, -0x800000, 0x7fc01234, 0x7f800001, -1])
    words[:8] = torch.tensor(special, device='cuda', dtype=word_dtype)
    return words.view(dtype).reshape(rows, width)


def _time(graph, group):
    for _ in range(3):
        graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(8):
        graph.replay()
    end.record()
    end.synchronize()
    value = torch.tensor(start.elapsed_time(end)*1000/8, device='cuda')
    dist.all_reduce(value, op=dist.ReduceOp.MAX, group=group)
    return value.item()


@torch.no_grad()
def check_group(rank, world, group):
    from isoexec.ops.collectives import byte_gather as B

    assert world == 4, 'the production optimization is qualified for TP4 only'
    B._ENABLED = True
    B._WIDEN_ENABLED = True
    # Every BF16 image appears once on every rank, including signaling NaNs.
    pattern = (torch.arange(65536, device='cuda', dtype=torch.int32) + rank*8191).to(torch.int16)
    x = pattern.view(torch.bfloat16).reshape(1, -1)
    expected = _reference(x, group, out_dtype=torch.float32)
    got = B.try_gather(x, world, group, out_dtype=torch.float32)
    assert got is not None, 'eager warmup must admit the P2P path'
    _same(got, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = B.try_gather(x, world, group, out_dtype=torch.float32)
    for shift in (1, 2, 31):
        x.view(torch.int16).copy_((pattern + shift).reshape_as(x))
        for _ in range(3):
            graph.replay()
            _same(graph_out, _reference(x, group, out_dtype=torch.float32))
    retained = graph_out.clone()
    # Different rank slots and negative slot indices use the exact old byte selection.
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        local = _words(7, 137, rank, dtype)
        owner = torch.tensor([0, 1, 2, 3, -1, 0, 2], device='cuda')
        for select, owners in (((1, 3), None), (None, owner), (None, owner.int())):
            result = B.try_gather(local, world, group, select=select, owner=owners)
            assert result is not None
            _same(result, _reference(local, group, select=select, owner=owners))
    # Exact production widths. Each graph contains ONE call, exercising the
    # trailing barrier rather than relying on an even Python buffering phase.
    timing = {}
    for label, rows, width, output_dtype in (('embedding_B1', 1, 2048, torch.bfloat16),
                                            ('vocabulary_B1', 1, 62080, torch.float32),
                                            ('embedding_B400', 400, 2048, torch.bfloat16),
                                            ('vocabulary_B400', 400, 62080, torch.float32)):
        local = _words(rows, width, rank, torch.bfloat16)
        owner = torch.arange(rows, device='cuda') % world if label.startswith('embedding') else None
        wanted = _reference(local, group, owner=owner, out_dtype=output_dtype)
        actual = B.try_gather(local, world, group, owner=owner, out_dtype=output_dtype)
        assert actual is not None
        _same(actual, wanted)
        graphs, outputs = [], []
        for mode in ('nccl', 'p2p'):
            for _ in range(2):
                if mode == 'nccl':
                    _reference(local, group, owner=owner, out_dtype=output_dtype)
                else:
                    B.try_gather(local, world, group, owner=owner, out_dtype=output_dtype)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                output = (_reference(local, group, owner=owner, out_dtype=output_dtype) if mode == 'nccl' else
                          B.try_gather(local, world, group, owner=owner, out_dtype=output_dtype))
            assert output is not None
            graphs.append(g)
            outputs.append(output)
        for shift in (3, 7):
            local.view(torch.int16).add_(shift)
            for _ in range(3):
                graphs[0].replay()
                graphs[1].replay()
                _same(outputs[0], outputs[1])
        timing[label] = {mode: _time(g, group) for mode, g in zip(('nccl_us', 'p2p_us'), graphs)}
        del outputs, graphs, wanted, actual, output, g
    _same(graph_out, retained)  # later eager gathers cannot overwrite this graph's owned output
    graph.replay()  # the old captured pool must survive later growth
    _same(graph_out, _reference(x, group, out_dtype=torch.float32))
    assert B.transport_counts()['p2p_columns'] and B.transport_counts()['p2p_owners']
    if rank == 0:
        print('BYTE_GATHER='+json.dumps({'world':world,'all_bf16_images':65536,'bitwise':'passed',
              'odd_call_graph_replay':'passed','captured_pool_growth':'passed',
              'timing_mean_us_max_rank':timing,'transport':B.transport_counts()}), flush=True)
    return timing


def _worker(rank, world, port):
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', rank=rank, world_size=world, timeout=datetime.timedelta(seconds=90))
    check_group(rank, world, dist.group.WORLD)
    torch.cuda.synchronize()
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason='four SM90 devices required')
def test_byte_gathers_words_cast_ownership_and_graph_replays():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(4, port), nprocs=4, join=True)
