"""The engine BINDING of the sm90 GDN family, at the production TP geometry.

``test_sm90_gpu.py`` proves the identity inside one process and one head count: decode == prefill ==
trainer forward, for every execution plan, split point and batch composition. What it does not touch
is the two-host binding path -- the trainer's ``gdn.core`` callable
(``runtimes/eager/host.gdn_core_native_cpr`` on the arch that selects this family) against the engine's state
machine (``ops/gdn/gdn_sm90/gdn_sm90_state.Sm90GDN``), at DIFFERENT tensor-parallel degrees. That is this file.

Production geometry (Qwen3.5-35B-A3B: ``linear_num_key_heads`` 16, ``linear_num_value_heads`` 32,
both head dims 128, conv width 4):

* trainer TP4 -> ``hk = 4``, ``hv = 8`` per rank -- ONE call, the whole packed batch, zero initial state
* engine TP8 -> ``hk = 2``, ``hv = 4`` per rank -- so TWO engine ranks cover one trainer rank's heads,
  each through the state pool: a prefill, then a continuation chunk, then token-at-a-time decode

and the claim is that the concatenation of the two engine ranks' per-token outputs, and the fp32 state
they leave in the pool, are BITWISE the trainer rank's.

**The conv is deliberately the identity here** (width-4 weight ``[0, 0, 0, 1]`` with no activation, so
``y = 1.0 * x[t]`` exactly, on both the varlen and the single-token form). That is what isolates the
wiring under test: the engine's prefill conv (``causal_conv1d_fn``) and its decode conv
(``causal_conv1d_update``) are NOT bitwise each other in general -- that pair is a separate claim of
the ``gdn.cpr`` twin class, proved by ``ops/gdn/gdn_sm90/tests``' conv battery -- and letting it into these
assertions would turn a GDN-core equality into a conv equality. So this file proves the GDN core and
the state pool across the two hosts and the two TP degrees, and proves nothing about the conv.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.ops._testing import bitwise_equal

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="the sm90 GDN family is sm_90a only",
)

DEV = "cuda"
D = 128
HK_TRAINER, HV_TRAINER = 4, 8  # TP4 per-rank
HK_ENGINE, HV_ENGINE = 2, 4  # TP8 per-rank
RANKS = HV_TRAINER // HV_ENGINE
C = 64  # the model's GDN.chunk_size; this family's arithmetic never reads it


@pytest.fixture(autouse=True)
def _sm90_env(monkeypatch):
    """The arch and flag combination the engine binding admits (see ``refuse_incompatible_flags``)."""
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    monkeypatch.setenv("ISOEXEC_GDN_KERNEL", "cpr")
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_KERNELS", "1")
    monkeypatch.setenv("ISOEXEC_GDN_CHUNKED_PREFILL", "1")
    monkeypatch.delenv("ISOEXEC_GDN_NATIVE_STATE", raising=False)
    monkeypatch.delenv("ISOEXEC_GDN_CPR_APC", raising=False)
    monkeypatch.delenv("ISOEXEC_GDN_CPR_SLEEP", raising=False)


def _inputs(lens, seed=0, param_dtype=torch.bfloat16):
    """Post-conv trainer-rank tensors: q/k ``[T, 4, 128]``, v ``[T, 8, 128]``, a/b ``[T, 8]``, params ``[8]``.

    ``param_dtype`` is bf16 by default because that is what ``common/vocabulary`` declares ``A_log`` and
    ``dt_bias`` to be, and the kernels read both dtypes natively (a cast would allocate under capture).
    """
    g = torch.Generator(device=DEV).manual_seed(seed)
    T = sum(lens)
    r = lambda *s: torch.randn(*s, generator=g, device=DEV, dtype=torch.float32).to(torch.bfloat16)  # noqa: E731
    q, k = r(T, HK_TRAINER, D), r(T, HK_TRAINER, D)
    v = r(T, HV_TRAINER, D)
    a, b = r(T, HV_TRAINER), r(T, HV_TRAINER)
    A_log = (torch.randn(HV_TRAINER, generator=g, device=DEV, dtype=torch.float32) * 0.5).to(param_dtype)
    dt_bias = torch.randn(HV_TRAINER, generator=g, device=DEV, dtype=torch.float32).to(param_dtype)
    cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32, device=DEV)
    return q, k, v, a, b, A_log, dt_bias, cu


def _slice(d, rank):
    """Rank ``rank``'s head slice of a trainer-rank batch -- exactly what shard() hands a TP8 worker."""
    q, k, v, a, b, A_log, dt_bias, cu = d
    hk = slice(rank * HK_ENGINE, (rank + 1) * HK_ENGINE)
    hv = slice(rank * HV_ENGINE, (rank + 1) * HV_ENGINE)
    return (
        q[:, hk].contiguous(),
        k[:, hk].contiguous(),
        v[:, hv].contiguous(),
        a[:, hv].contiguous(),
        b[:, hv].contiguous(),
        A_log[hv].contiguous(),
        dt_bias[hv].contiguous(),
        cu,
    )


def _packed_x(q, k, v):
    """The pre-conv ``[T, D]`` the engine state machine takes: q|k|v as adjacent columns."""
    T = q.shape[0]
    return torch.cat([q.reshape(T, -1), k.reshape(T, -1), v.reshape(T, -1)], dim=-1).contiguous()


def _identity_conv_weight(dim):
    """Width-4 causal weight whose output is the current token, exactly: 0*x + 0*x + 0*x + 1*x."""
    w = torch.zeros(dim, 4, device=DEV, dtype=torch.bfloat16)
    w[:, 3] = 1.0
    return w


def _engine_pool(capacity, dim):
    from isoexec.ops.gdn.gdn_sm90.gdn_sm90_state import build_sm90_gdn

    return build_sm90_gdn(
        max_num_seqs=capacity,
        chunk_size=C,
        conv_weight=_identity_conv_weight(dim),
        conv_bias=None,
        A_log=torch.zeros(HV_ENGINE, device=DEV, dtype=torch.float32),
        dt_bias=torch.zeros(HV_ENGINE, device=DEV, dtype=torch.float32),
        num_k_heads=HK_ENGINE,
        head_k_dim=D,
        num_v_heads=HV_ENGINE,
        head_v_dim=D,
        activation=None,
        dtype=torch.bfloat16,
        device=DEV,
    )


def _trainer_forward(d):
    """The trainer's bound ``gdn.core`` callable, unmodified: one packed varlen call, no initial state."""
    from isoexec.runtimes.eager.host import gdn_core_native_cpr

    from isoexec.ops import _dispatch

    q, k, v, a, b, A_log, dt_bias, cu = d
    assert _dispatch.selected("gdn") == "gdn.gdn_sm90"
    return gdn_core_native_cpr(q, k, v, a, b, A_log, dt_bias, cu, C)


def _trainer_state(d):
    """The same forward with an explicit pool, so the fp32 end-of-sequence state is readable."""
    from isoexec.ops.gdn.gdn_sm90 import prefill

    q, k, v, a, b, A_log, dt_bias, cu = d
    n = cu.numel() - 1
    pool = torch.zeros(n + 1, HV_TRAINER, D, D, device=DEV, dtype=torch.float32)
    slots = torch.arange(1, n + 1, dtype=torch.int32, device=DEV)
    lens = (cu[1:] - cu[:-1]).tolist()
    o = prefill(q, k, v, a, b, A_log, dt_bias, cu, state=pool, slot_in=slots, slot_out=slots, max_seqlen=max(lens))
    return o, pool


# ======================================================================================================
# the claim
# ======================================================================================================


@pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float32])
def test_engine_tp8_prefill_equals_trainer_tp4_bitwise(param_dtype):
    """Two TP8 engine ranks' pooled prefill == one TP4 trainer call, per token AND in the fp32 state."""
    lens = [96, 33, 1, 64]
    d = _inputs(lens, seed=1, param_dtype=param_dtype)
    o_trainer = _trainer_forward(d)
    _o2, pool_trainer = _trainer_state(d)
    # The trainer's two spellings of its own forward must agree first, or the rest proves nothing.
    assert bitwise_equal(o_trainer, _o2)

    slots_cpu = [7, 3, 11, 5]
    qsl = [0, *torch.tensor(lens).cumsum(0).tolist()]
    for rank in range(RANKS):
        dq, dk, dv, da, db, dA, ddt, cu = _slice(d, rank)
        pool = _engine_pool(len(slots_cpu), 2 * HK_ENGINE * D + HV_ENGINE * D)
        pool.A_log, pool.dt_bias = dA, ddt
        slots = torch.tensor(slots_cpu, dtype=torch.int32, device=DEV)
        o = pool.prefill(slots, slots_cpu, _packed_x(dq, dk, dv), da, db, qsl, prefill_query_start_loc=cu)
        hv = slice(rank * HV_ENGINE, (rank + 1) * HV_ENGINE)
        assert bitwise_equal(o, o_trainer[:, hv]), f"rank {rank} prefill output"
        rows = [pool._slot2row[s] for s in slots_cpu]
        got = pool.ssm_state[torch.tensor(rows, device=DEV)]
        want = pool_trainer[1 : len(slots_cpu) + 1, hv]
        assert bitwise_equal(got, want), f"rank {rank} end-of-sequence state"


def test_engine_chunked_prefill_then_decode_equals_trainer_bitwise():
    """prefill(prefix) -> prefill(continuation) -> per-token decode, all through the pool, == one
    trainer call over the same tokens.

    This is the path the engine actually runs: the scheduler splits a prompt, then generates. There is
    no boundary resync anywhere in it -- the running state is already the exact per-token state -- and
    the split points are deliberately NOT multiples of the model's chunk size.
    """
    lens = [130, 45]
    split = [37, 20]  # first prefill chunk per sequence; neither is a multiple of C
    n_decode = 5
    d = _inputs(lens, seed=2)
    o_trainer = _trainer_forward(d)
    _o2, pool_trainer = _trainer_state(d)

    slots_cpu = [4, 9]
    for rank in range(RANKS):
        dq, dk, dv, da, db, dA, ddt, _cu = _slice(d, rank)
        x = _packed_x(dq, dk, dv)
        pool = _engine_pool(len(slots_cpu), x.shape[1])
        pool.A_log, pool.dt_bias = dA, ddt
        slots = torch.tensor(slots_cpu, dtype=torch.int32, device=DEV)
        hv = slice(rank * HV_ENGINE, (rank + 1) * HV_ENGINE)
        starts = [0, lens[0]]
        out = torch.zeros_like(o_trainer[:, hv])

        # Two prefill calls: the second one resumes from the carried state (ISOEXEC_GDN_CHUNKED_PREFILL).
        taken = [0, 0]
        for call, is_cont in enumerate((False, True)):
            spans = []
            for i in range(len(lens)):
                lo = starts[i] + taken[i]
                hi = starts[i] + (split[i] if call == 0 else lens[i] - n_decode)
                spans.append((lo, hi))
                taken[i] = hi - starts[i]
            qsl = [0]
            for lo, hi in spans:
                qsl.append(qsl[-1] + (hi - lo))
            xs = torch.cat([x[lo:hi] for lo, hi in spans], dim=0)
            as_ = torch.cat([da[lo:hi] for lo, hi in spans], dim=0)
            bs = torch.cat([db[lo:hi] for lo, hi in spans], dim=0)
            cu = torch.tensor(qsl, dtype=torch.int32, device=DEV)
            o = pool.prefill(
                slots,
                slots_cpu,
                xs,
                as_,
                bs,
                qsl,
                has_initial_state=[is_cont] * len(lens),
                prefill_query_start_loc=cu,
            )
            for i, (lo, hi) in enumerate(spans):
                out[lo:hi] = o[qsl[i] : qsl[i + 1]]

        # Then decode, one token per sequence per step.
        for step in range(n_decode):
            t = [starts[i] + lens[i] - n_decode + step for i in range(len(lens))]
            idx = torch.tensor(t, device=DEV)
            o = pool.decode(slots, x[idx].clone(), da[idx].contiguous(), db[idx].contiguous())
            for i, ti in enumerate(t):
                out[ti] = o[i]

        assert bitwise_equal(out, o_trainer[:, hv]), f"rank {rank} chunked-prefill + decode output"
        rows = [pool._slot2row[s] for s in slots_cpu]
        got = pool.ssm_state[torch.tensor(rows, device=DEV)]
        assert bitwise_equal(got, pool_trainer[1 : len(slots_cpu) + 1, hv]), f"rank {rank} final state"


def test_decode_padding_lanes_are_inert_and_capture_bitwise():
    """A CUDA-graph replay lane that carries no live request must change nothing.

    vLLM pads a captured decode batch with slot ids that are not live blocks; the slot map folds them
    onto row 0, and this state machine then folds row 0 onto the family's NULL slot (-1), which reads
    and writes nothing. The replay must be bitwise the eager step, padding included.
    """
    lens = [24, 24]
    d = _inputs(lens, seed=3)
    dq, dk, dv, da, db, dA, ddt = _slice(d, 0)[:7]
    x = _packed_x(dq, dk, dv)
    slots_cpu = [2, 6]
    qsl = [0, lens[0], lens[0] + lens[1]]
    cu = torch.tensor(qsl, dtype=torch.int32, device=DEV)

    def fresh():
        p = _engine_pool(4, x.shape[1])
        p.A_log, p.dt_bias = dA, ddt
        s = torch.tensor(slots_cpu, dtype=torch.int32, device=DEV)
        p.prefill(s, slots_cpu, x[: sum(lens)], da, db, qsl, prefill_query_start_loc=cu)
        return p

    # PAD_SLOT_ID-style lanes: -1 (vLLM's negative sentinel) and an id no request holds.
    padded = torch.tensor([*slots_cpu, -1, 4093], dtype=torch.int32, device=DEV)
    live = torch.tensor(slots_cpu, dtype=torch.int32, device=DEV)
    tok = [lens[0] - 1, sum(lens) - 1, 0, 0]

    def step(pool, slots, n):
        idx = torch.tensor(tok[:n], device=DEV)
        return pool.decode(slots, x[idx].clone(), da[idx].contiguous(), db[idx].contiguous())

    p_pad, p_live = fresh(), fresh()
    o_pad = step(p_pad, padded, 4)
    o_live = step(p_live, live, 2)
    assert bitwise_equal(o_pad[:2], o_live), "a padded lane changed a real lane's output"
    rows = torch.tensor([p_live._slot2row[s] for s in slots_cpu], device=DEV)
    assert bitwise_equal(p_pad.ssm_state[rows], p_live.ssm_state[rows]), "a padded lane changed real state"

    # Capture and replay the padded step; bits must not move.
    p_graph = fresh()
    idx = torch.tensor(tok, device=DEV)
    xs = x[idx].clone()
    a_s, b_s = da[idx].contiguous(), db[idx].contiguous()
    holder = {}
    torch.cuda.synchronize()
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(3):
            p_warm = fresh()
            p_warm.decode(padded, xs.clone(), a_s, b_s)
    torch.cuda.current_stream().wait_stream(warm)
    torch.cuda.synchronize()
    p_graph = fresh()
    state0 = p_graph.ssm_state.clone()
    graph = torch.cuda.CUDAGraph()
    xin = xs.clone()
    with torch.cuda.graph(graph):
        holder["o"] = p_graph.decode(padded, xin, a_s, b_s)
    # The capture itself ran the step; reset the pool and replay it.
    p_graph.ssm_state.copy_(state0)
    xin.copy_(xs)
    graph.replay()
    torch.cuda.synchronize()
    assert bitwise_equal(holder["o"][:2], o_live), "CUDA-graph replay moved the decode output"
    assert bitwise_equal(p_graph.ssm_state[rows], p_live.ssm_state[rows]), "CUDA-graph replay moved the state"


def test_the_pool_has_no_cpr_side_state():
    """The ownership change is the point, so it is asserted rather than described.

    A boundary resync driver that found these attributes would happily run against them.
    """
    from isoexec.ops.gdn.gdn_sm90.gdn_cpr_state import layer_batched_resync

    pool = _engine_pool(2, 2 * HK_ENGINE * D + HV_ENGINE * D)
    for gone in ("entry_state", "k_buf", "v_buf", "g_buf", "b_buf", "pos", "_entry_pos", "_apc_pending"):
        assert not hasattr(pool, gone), f"{gone} survived the ownership change"
    assert pool.needs_boundary_resync is False
    # The shared cpr driver hands every GDN layer to this function once per step.
    assert layer_batched_resync([pool], [(1, C)]) == 0
    assert pool.host_resync([(1, C)]) == 0
    # The pool layout IS vLLM's: fp32 (rows, hv, V, K), which the kernels index directly.
    assert pool.ssm_state.dtype is torch.float32
    assert tuple(pool.ssm_state.shape) == (3, HV_ENGINE, D, D)


def test_the_shared_lifecycle_driver_surface_works_on_this_pool():
    """Every call the pre-forward driver makes on a GDN layer, on a pool that is not a CprGDN.

    The driver (``runtimes/vllm/gdn_engine_patch.install_cpr_lazy_driver``) is shared: it iterates
    ``CPR_LAYERS`` and calls these by name. A missing one is an AttributeError in the middle of a
    scheduler step, so the surface is asserted rather than assumed.
    """
    lens = [16, 16]
    d = _inputs(lens, seed=4)
    dq, dk, dv, da, db, dA, ddt, _cu = _slice(d, 0)
    x = _packed_x(dq, dk, dv)
    slots_cpu = [12, 13]
    qsl = [0, lens[0], sum(lens)]
    pool = _engine_pool(4, x.shape[1])
    pool.A_log, pool.dt_bias = dA, ddt
    s = torch.tensor(slots_cpu, dtype=torch.int32, device=DEV)
    pool.prefill(s, slots_cpu, x, da, db, qsl, prefill_query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=DEV))

    pool.note_slot_positions([(12, 16)])
    assert pool._driver_managed is True
    pool.note_slot_positions(None)
    row = pool._slot2row[12]
    pool.rebind_slot(12, 21)  # mamba ALIGN rotates a live request's block id between chunks
    assert pool._slot2row[21] == row and 12 not in pool._slot2row
    assert pool.require_row(21) == row
    assert pool.release_slot(21) == row
    assert pool.release_slot(21) is None
    from isoexec.ops.gdn.gdn_sm90.gdn_recurrent_state import flush_slot_maps

    assert flush_slot_maps([pool]) >= 0


def test_the_sleep_wake_reset_leaves_the_pool_as_freshly_built():
    """``ISOEXEC_GDN_CPR_SLEEP`` reset path, against a pool with no cpr side state.

    The real arena needs vLLM's CuMemAllocator, so the ARENA is stood in for here; what is under test
    is ``gdn_cpr_sleep._reset_layer``, which used to read cpr-only attributes (``pos``, ``_entry_pos``,
    ``_apc_pending``) unconditionally. A wake that raised there would abort the worker between a train
    step and the next rollout.
    """
    from isoexec.ops.gdn.gdn_sm90.gdn_cpr_sleep import _reset_layer

    lens = [16]
    d = _inputs(lens, seed=5)
    dq, dk, dv, da, db, dA, ddt, _cu = _slice(d, 0)
    x = _packed_x(dq, dk, dv)
    pool = _engine_pool(4, x.shape[1])
    pool.A_log, pool.dt_bias = dA, ddt
    qsl = [0, lens[0]]
    s = torch.tensor([5], dtype=torch.int32, device=DEV)
    pool.prefill(s, [5], x, da, db, qsl, prefill_query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=DEV))
    assert pool._slot2row and pool.ssm_state.abs().sum() > 0

    # Sleep: the pages are about to be unmapped, so nothing may be written to them.
    _reset_layer(pool, zero_arena=False)
    assert pool._slot2row == {} and pool._row2slot == {} and not pool._slot_pending
    assert pool._free == list(range(1, pool.ssm_state.shape[0]))
    assert pool._free_set == set(pool._free)
    assert pool._driver_managed is False
    assert int(pool.slot2row.sum()) == 0 and int(pool.last_used.sum()) == 0 and int(pool._clock) == 0
    assert pool._null32.item() == -1, "the NULL slot constant must not be reset with the state"

    # Wake: the remapped pages carry undefined contents, so the arena is zeroed.
    pool._flat_arena = pool.ssm_state.view(torch.uint8).reshape(-1)
    _reset_layer(pool, zero_arena=True)
    assert int(pool.ssm_state.abs().sum()) == 0
