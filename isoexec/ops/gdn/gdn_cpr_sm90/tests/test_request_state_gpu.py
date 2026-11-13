"""Request-owned open rows preserve full-record bits, boundary reuse and graph replay."""
from __future__ import annotations

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.gdn.gdn_cpr_sm90 import ops as G
from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import (
    DEV,
    SM90,
    decode_stream,
    fresh,
    ids,
    make,
    prefill,
    rows,
    state_equal,
)

pytestmark = SM90


def request_state(nslots=12, hv=4, request_rows=5):
    mapping = torch.zeros(nslots, dtype=torch.int32, device=DEV)
    mapping[1:request_rows] = torch.arange(1, request_rows, dtype=torch.int32, device=DEV)
    st = G.CprState.allocate_by_request(nslots, hv, request_rows, mapping, DEV)
    st.work.fill_(0xFF)  # absent open rows must never become operands
    return st


@pytest.mark.parametrize("mode", ["two_pass", "fused", "prepared"])
@pytest.mark.parametrize("split", [1, 2, 4, 8])
def test_request_state_matches_full_records(mode, split):
    lanes = [130, 95, 64, 0]
    d = make(lanes, 2, 4, seed=701)
    full, st = fresh(12, 4), request_state()
    with G._prefill_mode(mode):
        for pool in (full, st):
            selection = torch.tensor([*range(37), *range(130, 150), *range(225, 256)], device=DEV)
            out = prefill(d, selection, cu=[0, 37, 57, 88, 88], state=pool, slot_in=ids([1, 2, 3, 4]))
            if pool is full:
                want = out.clone()
            else:
                assert bitwise_equal(out, want)
        assert state_equal(st, full, [1, 2, 3, 4])
        for pool in (full, st):
            selection = torch.tensor([*range(37, 57), *range(150, 167), *range(256, 277)], device=DEV)
            out = prefill(d, selection, cu=[0, 20, 37, 58, 58], state=pool, slot_in=ids([1, 2, 3, 4]))
            if pool is full:
                want = out.clone()
            else:
                assert bitwise_equal(out, want)
        want = decode_stream(d, lanes, full, start=[57, 37, 52, 0], plan=split)
        got = decode_stream(d, lanes, st, start=[57, 37, 52, 0], plan=split)
    assert bitwise_equal(got, want)
    assert state_equal(st, full, [1, 2, 3, 4])
    assert st.data.numel() + st.work.numel() < full.data.numel() * 0.6


@pytest.mark.parametrize("mode", ["two_pass", "fused", "prepared"])
def test_boundary_snapshot_needs_no_request_work(mode):
    d = make([145], 2, 4, seed=702)
    full, st = fresh(12, 4), request_state()
    with G._prefill_mode(mode):
        for pool in (full, st):
            # Slot 11 has no request row. A tracked boundary must write only S/pos.
            out = prefill(d, slice(0, 64), cu=[0, 64], state=pool, slot_in=ids([-1]), slot_out=ids([11]))
            if pool is full:
                want = out.clone()
            else:
                assert bitwise_equal(out, want)
            # Empty prefill moves the cached boundary into an active slot.
            prefill(d, slice(0, 0), cu=[0, 0], state=pool, slot_in=ids([11]), slot_out=ids([1]))
        st.work.fill_(0xFF)  # old request's open rows have been reused
        for pool in (full, st):
            out = prefill(d, slice(64, 101), cu=[0, 37], state=pool, slot_in=ids([1]))
            if pool is full:
                want = out.clone()
            else:
                assert bitwise_equal(out, want)
        want = decode_stream(d, [145], full, start=[101], plan=lambda t: (1, 2, 4, 8)[t % 4])
        got = decode_stream(d, [145], st, start=[101], plan=lambda t: (1, 2, 4, 8)[t % 4])
    assert bitwise_equal(got, want) and state_equal(st, full, [1])
    assert bitwise_equal(st.S[11], full.S[11])


def test_cuda_graph_replay_changes_request_rows_and_skips_padding():
    d = make([66, 66], 2, 4, seed=703)
    full, st = fresh(12, 4), request_state(request_rows=4)
    ix = torch.tensor([0, 66, 0], device=DEV)
    inputs = [x.contiguous() for x in rows(d, ix)]
    slot = ids([1, 2, -1])
    request = ids([1, 2, 0])

    def run(pool):
        if pool.work is not None:
            pool.work_indices.scatter_(0, slot.clamp_min(0).long(), request)
        return G.decode(*inputs, d["A_log"], d["dt_bias"], pool, slot)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run(st)
    torch.cuda.current_stream().wait_stream(stream)
    st.reset(ids([1, 2]))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run(st)
    st.reset(ids([1, 2]))
    for t in range(66):
        for dst, src in zip(inputs, rows(d, torch.tensor([t, 66 + t, 0], device=DEV)), strict=True):
            dst.copy_(src)
        want = run(full)
        graph.replay()
        assert bitwise_equal(out[:2], want[:2])
    assert state_equal(st, full, [1, 2])
    # Complete both requests; their scratch rows now belong to different slots.
    st.data[3:5] = st.data[1:3]
    full.data[3:5] = full.data[1:3]
    st.work[3].copy_(st.work[1])
    st.work[1].copy_(st.work[2])
    slot.copy_(ids([3, 4, -1]))
    request.copy_(ids([3, 1, 0]))
    want = run(full)
    graph.replay()
    assert bitwise_equal(out[:2], want[:2])
    assert state_equal(st, full, [3, 4])


def test_split_fp32_bits_and_decode_rounding_cover_every_upper_half():
    # Every sign/exponent/upper-mantissa pattern, including subnormals, Inf,
    # NaN, both tie parities and carries into the exponent. No numeric comparison.
    upper = torch.arange(65536, device=DEV, dtype=torch.int32)
    low = torch.tensor([0, 0x7fff, 0x8000, 0x8001, 0xffff], device=DEV, dtype=torch.int32)
    bits = ((upper[None, :] << 16) | low[:, None]).reshape(20, 1, 128, 128)
    mapping = torch.zeros(21, device=DEV, dtype=torch.int32)
    state = G.CprState.allocate_by_request(21, 1, 1, mapping, DEV)
    state.load_initial(ids(range(1, 21)), bits.view(torch.float32))
    assert bitwise_equal(state.S[1:], bits.view(torch.float32))
    actual, direct = G.extension().state_sh(state.data)
    assert bitwise_equal(actual, direct)


@pytest.mark.parametrize("split", [1, 2, 4, 8])
def test_decode_moves_open_rows_and_rounding_bits(split):
    d = make([100], 2, 4, seed=704)
    full, st = fresh(12, 4), request_state()
    for pool in (full, st):
        prefill(d, slice(0, 37), cu=[0, 37], state=pool, slot_in=ids([1]))
        out = G.decode(*rows(d, slice(37, 38)), d["A_log"], d["dt_bias"], pool,
                       ids([1]), slot_out=ids([2]), split=split)
        if pool is full:
            want = out.clone()
        else:
            assert bitwise_equal(out, want)
    assert state_equal(st, full, [2])
    want = decode_stream(d, [100], full, start=[38], slot_of=[2], plan=split)
    got = decode_stream(d, [100], st, start=[38], slot_of=[2], plan=split)
    assert bitwise_equal(got, want) and state_equal(st, full, [2])


@pytest.mark.parametrize("mode", ["two_pass", "fused", "prepared"])
def test_tracked_extend_from_an_unaligned_active_prefix(monkeypatch, mode):
    from types import SimpleNamespace

    from isoexec.ops.gdn.gdn_cpr_sm90.engine_state import CprSm90GDN
    from isoexec.runtimes.sglang._binding import GDNStateLayer
    from isoexec.runtimes.sglang._inputs import prefill_plan

    monkeypatch.setenv("ISOEXEC_GDN_KERNEL", "cpr")
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_KERNELS", "1")
    monkeypatch.setenv("ISOEXEC_GDN_CPR_SLEEP", "0")
    monkeypatch.delenv("ISOEXEC_GDN_CPR_APC", raising=False)
    d = make([163], 2, 4, seed=705)
    weight = torch.zeros(1024, 4, dtype=torch.bfloat16, device=DEV)
    weight[:, -1] = 1
    mapping = torch.zeros(12, dtype=torch.int32, device=DEV)
    mapping[1] = 1
    pool = CprSm90GDN(capacity=11, chunk_size=64, request_rows=2, work_indices=mapping,
        conv_weight=weight, conv_bias=None, A_log=d["A_log"], dt_bias=d["dt_bias"],
        num_k_heads=2, head_k_dim=128, num_v_heads=4, head_v_dim=128, activation=None,
        dtype=torch.bfloat16, device=DEV)
    x = torch.cat([d[n].flatten(1) for n in ("q", "k", "v")], dim=-1)
    own, track = ids([1]), ids([11])  # cached slot 11 has no request work
    with G._prefill_mode(mode):
        expected = prefill(d)
        pool.prefill_rows(x[:63], d["a"][:63], d["b"][:63], ids([0, 63]), [0, 63],
                          conv_rows=own, has=torch.tensor([False], device=DEV),
                          slot_in=ids([-1]), slot_out=own)
        # Native's prefix-relative cut would be 63+64=127. Track at 64 instead:
        # one token closes the chunk, then the tail spans 99 tokens.
        state = SimpleNamespace(gdn_rows=own, prefill_plan=prefill_plan((100,), (63,), (1,), own, track))
        actual = GDNStateLayer._prefill(pool, state, x[63:], d["a"][63:], d["b"][63:])
    assert bitwise_equal(actual, expected[63:])
    assert bool((pool.records.pos[11] == 64).all())
    assert bool((pool.records.pos[1] == 163).all())


@pytest.mark.parametrize('mode',['two_pass','fused','prepared'])
def test_empty_inplace_prefill_keeps_encoded_state_bytes(mode):
    st=request_state()
    torch.manual_seed(917)
    initial=torch.randn(1,4,128,128,device=DEV)*0.001
    st.load_initial(ids([1]),initial)
    before=st.data.clone()
    work_before=st.work.clone()
    d=make([0],2,4,seed=918)
    with G._prefill_mode(mode):
        prefill(d,slice(0,0),cu=[0,0],state=st,slot_in=ids([1]),slot_out=ids([1]))
    assert torch.equal(st.data,before)
    assert torch.equal(st.work,work_before)
