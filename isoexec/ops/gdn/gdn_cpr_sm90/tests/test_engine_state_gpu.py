"""The engine state machine (``engine_state.CprSm90GDN``, ``build_state_pool``): a prompt prefilled in two
chunks through the pool and then decoded token by token equals one stateless prefill over the same tokens,
bitwise -- outputs and the record the pool is left with. The conv is the identity (width-4 weight
[0, 0, 0, 1], no activation) so the claim is about this family's core and pool, not the conv pair.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.gdn.gdn_cpr_sm90 import build_state_pool, ops, refuse_incompatible_flags
from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import SM90, state_equal

pytestmark = SM90
DEV, D, HK, HV = "cuda", 128, 2, 4


@pytest.fixture(autouse=True)
def _engine_env(monkeypatch):
    monkeypatch.setenv("ISOEXEC_GDN_KERNEL", "cpr")
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_KERNELS", "1")
    monkeypatch.setenv("ISOEXEC_GDN_CHUNKED_PREFILL", "1")
    monkeypatch.delenv("ISOEXEC_GDN_NATIVE_STATE", raising=False)
    monkeypatch.delenv("ISOEXEC_GDN_CPR_APC", raising=False)
    monkeypatch.delenv("ISOEXEC_GDN_CPR_SLEEP", raising=False)


def _pool(capacity, A_log, dt_bias, *, weight=None, activation=None, **kwargs):
    dim = 2 * HK * D + HV * D
    w = weight
    if w is None:
        w = torch.zeros(dim, 4, device=DEV, dtype=torch.bfloat16)
        w[:, 3] = 1.0   # identity conv: y = x exactly
    return build_state_pool(max_num_seqs=capacity, chunk_size=64, conv_weight=w, conv_bias=None, A_log=A_log,
                            dt_bias=dt_bias, num_k_heads=HK, head_k_dim=D, num_v_heads=HV, head_v_dim=D,
                            activation=activation, dtype=torch.bfloat16, device=DEV, **kwargs)


def test_refuses_incompatible_flags(monkeypatch):
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_STATE", "1")
    with pytest.raises(RuntimeError, match="gdn_cpr_sm90"):
        refuse_incompatible_flags()


def test_chunked_prefill_then_decode_through_the_pool_equals_one_prefill():
    g = torch.Generator(device=DEV).manual_seed(3)
    lens, split, n_decode = [130, 45], [37, 20], 5
    T = sum(lens)
    r = lambda *s: torch.randn(*s, generator=g, device=DEV).to(torch.bfloat16)
    q, k, v, a, b = r(T, HK, D), r(T, HK, D), r(T, HV, D), r(T, HV), r(T, HV)
    A_log = torch.log(torch.empty(HV, device=DEV).uniform_(1, 16, generator=g))
    dt_bias = torch.randn(HV, device=DEV, generator=g) * 0.5
    cu = torch.tensor([0, lens[0], T], device=DEV, dtype=torch.int32)
    ref_state = ops.CprState.allocate(3, HV, DEV)
    want = ops.prefill(q, k, v, a, b, A_log, dt_bias, cu, state=ref_state,
                       slot_in=torch.tensor([1, 2], device=DEV, dtype=torch.int32))

    pool = _pool(4, A_log, dt_bias)
    x = torch.cat([q.reshape(T, -1), k.reshape(T, -1), v.reshape(T, -1)], dim=-1).contiguous()
    slots_cpu = [3, 1]
    slots = torch.tensor(slots_cpu, device=DEV, dtype=torch.int32)
    got = torch.empty_like(want)
    starts, taken = [0, lens[0]], [0, 0]
    for call in range(2):   # two prefill calls, the second resuming from the pool
        spans = []
        for i in range(2):
            lo = starts[i] + taken[i]
            hi = starts[i] + (split[i] if call == 0 else lens[i] - n_decode)
            spans.append((lo, hi))
            taken[i] = hi - starts[i]
        qsl = [0]
        for lo, hi in spans:
            qsl.append(qsl[-1] + hi - lo)
        idx = torch.cat([torch.arange(lo, hi) for lo, hi in spans]).to(DEV)
        o = pool.prefill(slots, slots_cpu, x[idx], a[idx], b[idx], qsl,
                         has_initial_state=[call == 1] * 2)
        got[idx] = o
    for step in range(n_decode):   # then one token at a time
        idx = torch.tensor([starts[i] + lens[i] - n_decode + step for i in range(2)], device=DEV)
        got[idx] = pool.decode(slots, x[idx].clone(), a[idx], b[idx])
    torch.cuda.synchronize()
    assert bitwise_equal(got, want)
    rows = [pool._slot2row[s] for s in slots_cpu]
    mine = ops.CprState(pool.ssm_state[torch.tensor(rows, device=DEV)].contiguous())
    ref = ops.CprState(ref_state.data[1:3].contiguous())
    assert state_equal(mine, ref, [0, 1])


@pytest.mark.parametrize("by_request", [False, True])
def test_pool_column_views_match_materialized_split_during_graph_replay(by_request, monkeypatch):
    """The pool's view path preserves output/state bits across chunk boundaries and padding."""
    from types import MethodType

    from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import ids, make
    from isoexec.ops.gdn.shared.gdn_recurrent_state import RecurrentGDN

    # The inherited flag-off path is the materialized comparison. This family's
    # aligned views need no split kernel, including when that kernel is disabled.
    monkeypatch.setenv("ISOEXEC_GDN_FUSED_SPLIT", "0")
    d = make([131, 131], HK, HV, seed=309)
    generator = torch.Generator(device=DEV).manual_seed(310)
    weight = (torch.randn((2 * HK + HV) * D, 4, device=DEV, generator=generator) * 0.25).bfloat16()

    def pool():
        request = {}
        if by_request:
            request = {"request_rows": 3, "work_indices": ids([0, 1, 2, 0, 0])}
        return _pool(4, d["A_log"], d["dt_bias"], weight=weight, activation="silu", **request)

    viewed, materialized = pool(), pool()
    materialized._split_qkv_raw = MethodType(RecurrentGDN._split_qkv_raw, materialized)
    packed = torch.cat([d["q"].flatten(1), d["k"].flatten(1), d["v"].flatten(1)], dim=1)
    gate_source = torch.cat([d["a"], d["b"]], dim=1)
    a, b = gate_source[:, :HV], gate_source[:, HV:]
    assert not a.is_contiguous() and not b.is_contiguous()

    slot = ids([1, 2, 0])  # row 0 is graph padding
    x = packed.new_zeros(3, packed.shape[1])
    gates = a.new_zeros(3, 2 * HV)
    aa, bb = gates[:, :HV], gates[:, HV:]
    from isoexec.ops.gdn.shared import gdn_fused_split

    def no_split_kernel(*args, **kwargs):
        raise AssertionError("the SM90 core must consume these aligned column views directly")

    with monkeypatch.context() as check:
        check.setenv("ISOEXEC_GDN_FUSED_SPLIT", "1")
        check.setattr(gdn_fused_split, "fused_split_qkvab", no_split_kernel)
        split = viewed._split_qkv_raw(x, aa, bb)
        assert all(t.untyped_storage().data_ptr() == x.untyped_storage().data_ptr() for t in split[:3])
        assert split[3] is aa and split[4] is bb
    split_views = viewed._split_qkv_raw

    def checked_views(self, y, a=None, b=None):
        result = split_views(y, a, b)
        assert all(t.untyped_storage().data_ptr() == y.untyped_storage().data_ptr() for t in result[:3])
        if a is not None:
            assert result[3] is a and result[4] is b
        return result

    viewed._split_qkv_raw = MethodType(checked_views, viewed)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            viewed.decode_rows(slot, x, aa, bb)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = viewed.decode_rows(slot, x, aa, bb)

    # Fresh prefill replaces state touched by warmup/capture. Position 63 then
    # crosses a boundary on the first replay and again after another 64 tokens.
    select = torch.cat([torch.arange(63), torch.arange(131, 194)]).to(DEV)
    cu, rows = ids([0, 63, 126]), ids([1, 2])
    for owner in (viewed, materialized):
        got = owner.prefill_rows(packed[select], a[select], b[select], cu, [0, 63, 126],
                                 conv_rows=rows, has=torch.zeros(2, device=DEV, dtype=torch.bool),
                                 slot_in=ids([-1, -1]), slot_out=rows)
        if owner is viewed:
            want = got.clone()
        else:
            assert bitwise_equal(got, want)
    active_rows = [1, 2]
    for step in range(68):
        if step == 65:
            # Both sequences are now at absolute position 128. Move their
            # boundary snapshots and conv windows, then reuse request work rows
            # in the opposite order. The same captured graph reads new slot IDs.
            for owner in (viewed, materialized):
                owner.records.data[3:5].copy_(owner.records.data[1:3])
                owner.conv_state[3:5].copy_(owner.conv_state[1:3])
                if owner.records.work is not None:
                    owner.records.work_indices[3:5].copy_(ids([2, 1]))
            slot.copy_(ids([3, 4, 0]))
            active_rows = [3, 4]
        select = torch.tensor([63 + step, 194 + step], device=DEV)
        x[:2].copy_(packed[select])
        aa[:2].copy_(a[select])
        bb[:2].copy_(b[select])
        want = materialized.decode_rows(slot, x.clone(), aa, bb)
        graph.replay()
        assert bitwise_equal(output[:2], want[:2])
    assert state_equal(viewed.records, materialized.records, active_rows)
    assert bitwise_equal(viewed.conv_state[3:5], materialized.conv_state[3:5])
