"""The static-decode tile bound: ``ceil(R/cap) + min(R, E)``.

WHAT THIS GATES. The staged-tile path sizes its padded buffer from a bound that must hold for ANY
routing and must depend only on host-known quantities (R and E), because a bound read off the actual
counts would sync and take the decode path out of CUDA-graph reach. The shipped bound was
``ceil(R/cap) + E``, whose ``+E`` term assumed every expert can cost a partial tile. It cannot: only
an expert that actually RECEIVED a row does, and at most ``min(R, E)`` experts can have received one.

At decode that difference is the whole cost of the stage. R is ``batch * top_k``; at the 35B shape
(E=256, top_k=8) a single-sequence decode step has R=8 and the old bound asked for **257** tiles
where **9** hold every row -- a [257,128,H] buffer zeroed, GEMM'd and fp32-upcast at full padded
width, 4112x padding at batch 1.

Correctness rests on two things, and both are tested here rather than argued:

  * THE BOUND ITSELF, :func:`test_bound_holds_for_every_routing`: the tile grid is indexed by
    ``tile_cu[tok_expert] + off // cap``, so an under-count is an out-of-bounds write, not a slow
    path. Checked over randomized compositions and over the adversarial family (one row per expert)
    that maximises the partial-tile count.
  * BITWISE EQUIVALENCE, :func:`test_static_matches_dynamic_at_decode_shapes`: tiles past the used
    range are all-zero and are never gathered back, so dropping them changes the PADDING AMOUNT
    only -- the invariance the batch-invariant bmm supplies and the whole tiled design already rests
    on. The dynamic branch computes the exact tile count with a sync; the static branch takes the
    bound. They must agree byte for byte at R < E, which is the regime the new bound changed and
    which the E=4 cases in ``test_batched_experts_branches_cpu.py`` never reach.

Run: uv run --isolated --extra dev python -m pytest \
       isoexec/ops/moe/moe_sm90/tests/test_tile_bound_cpu.py -q
"""

import random
import types

import pytest

torch = pytest.importorskip("torch")

from isoexec.ops.moe.moe_sm90 import (  # noqa: E402
    moe_batched_experts as M,
)


def _used(counts, cap):
    """What the tile grid actually consumes: ``sum_e ceil(count_e / cap)``."""
    return sum(-(-int(c) // cap) for c in counts)


def _bound(R, E, cap):
    return -(-R // cap) + min(R, E)


@pytest.mark.parametrize("cap", [128, 256, 1024])
def test_bound_holds_for_every_routing(cap):
    """Randomized compositions of R over E: the bound is never exceeded."""
    rng = random.Random(20260904)
    for _ in range(20000):
        E = rng.choice([2, 3, 8, 16, 64, 256, 1024])
        R = rng.choice([1, 2, 7, 8, 64, 128, 129, 256, 1000, 4096, 28672])
        cuts = sorted(rng.randrange(R + 1) for _ in range(min(E - 1, 12)))
        counts, prev = [], 0
        for c in cuts:
            counts.append(c - prev)
            prev = c
        counts.append(R - prev)
        counts += [0] * (E - len(counts))
        rng.shuffle(counts)
        assert sum(counts) == R
        assert _used(counts, cap) <= _bound(R, E, cap), (E, R, cap, counts[:8])


@pytest.mark.parametrize("cap", [128, 1024])
def test_bound_holds_for_the_worst_case_routing(cap):
    """One row per expert maximises the partial-tile count; that is the family the ``+E`` guarded."""
    for E in (2, 8, 256, 1024):
        for R in (1, max(1, E // 2), E, E + 1, 2 * E, 37 * E):
            counts = [1] * min(R, E)
            counts[0] += R - sum(counts)
            counts += [0] * (E - len(counts))
            assert sum(counts) == R
            assert _used(counts, cap) <= _bound(R, E, cap), (E, R, cap)


def test_bound_is_the_shipped_expression():
    """The static branch computes THIS bound, and the eager host transcribes the same one.

    The host is a transcription of ``_batched_experts_forward``'s static-decode branch; the two
    drifting apart is how a decode path and its reference stop being the same function.
    """
    import inspect

    from isoexec.runtimes.eager import host

    assert "n_tiles = -(-T // cap) + min(T, E)" in inspect.getsource(M._batched_experts_forward)
    assert "n_tiles = -(-R // cap) + min(R, E)" in inspect.getsource(host.expert_mlp_batched)
    E, R, cap = 256, 8, 128  # the 35B decode step: one sequence, top_k=8
    assert _bound(R, E, cap) == 9
    assert -(-R // cap) + E == 257, "the old bound, kept here so the delta is visible in the test"


def test_bound_never_exceeds_the_old_one_and_is_tighter_at_decode():
    for E in (8, 256, 1024):
        for R in (1, 8, 64, 128, 4096, 28672):
            assert _bound(R, E, 128) <= -(-R // 128) + E
    assert _bound(8, 256, 128) == 9 and -(-8 // 128) + 256 == 257


# ---------------------------------------------------------------------------------------------------
# bitwise: the static (bounded) grid vs the dynamic (exact) grid, at R < E
# ---------------------------------------------------------------------------------------------------


def _module(e_local, h=16, f=8, seed=0):
    torch.manual_seed(seed)
    cfg = types.SimpleNamespace(
        fp8=False,
        bias_activation_fusion=False,
        gated_linear_unit=True,
        add_bias_linear=False,
        activation_func=torch.nn.functional.silu,
        activation_func_clamp_value=None,
        glu_linear_offset=0.0,
    )
    experts = [
        types.SimpleNamespace(
            linear_fc1=torch.nn.Linear(h, 2 * f, bias=False), linear_fc2=torch.nn.Linear(f, h, bias=False)
        )
        for _ in range(e_local)
    ]
    return types.SimpleNamespace(config=cfg, num_local_experts=e_local, local_experts=experts)


def _run(mod, counts, h, static_decode, flat_stage, monkeypatch):
    monkeypatch.setattr(M, "_STATIC_DECODE", static_decode, raising=True)
    monkeypatch.setattr(M, "_FLAT_STAGE", flat_stage, raising=True)
    monkeypatch.setenv("ISOEXEC_MOE_WEIGHT_CACHE", "0")
    t = int(counts.sum())
    torch.manual_seed(123)
    x = torch.randn(t, h, requires_grad=True)
    probs = torch.rand(t)
    out, bias = M._batched_experts_forward(mod, x, counts, probs)
    assert bias is None
    out.sum().backward()
    return out.detach().clone(), x.grad.clone()


# E >> R: the decode regime the new bound changed. (E=64, R in {1..40}) with only a handful of
# experts routed is exactly `+E` = 65 tiles vs `+min(R,E)` = R+1.
_DECODE_CASES = [
    pytest.param(64, [1] + [0] * 63, id="E64-R1-one-expert"),
    pytest.param(64, [1] * 8 + [0] * 56, id="E64-R8-eight-experts-one-row"),
    pytest.param(64, [0] * 30 + [3] + [0] * 20 + [5] + [0] * 12, id="E64-R8-two-experts-scattered"),
    pytest.param(64, [0] * 63 + [40], id="E64-R40-last-expert-only"),
    pytest.param(16, [2, 0, 0, 1, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 1], id="E16-R7-sparse"),
]


@pytest.mark.parametrize("e_local,per_expert", _DECODE_CASES)
@pytest.mark.parametrize("flat_stage", [False, True], ids=["FLAT_STAGE-off", "FLAT_STAGE-on"])
def test_static_matches_dynamic_at_decode_shapes(monkeypatch, e_local, per_expert, flat_stage):
    """The bounded grid and the exact grid must agree byte for byte, forward and backward."""
    counts = torch.tensor(per_expert, dtype=torch.long)
    R = int(counts.sum())
    assert R < e_local or R <= 40, "these cases exist to exercise R < E"
    with monkeypatch.context() as mp:
        ref = _run(_module(e_local), counts, 16, False, flat_stage, mp)  # exact tile count
    with monkeypatch.context() as mp:
        got = _run(_module(e_local), counts, 16, True, flat_stage, mp)  # the bound
    assert torch.equal(got[0], ref[0]), "forward differs between the bounded and the exact tile grid"
    assert torch.equal(got[1], ref[1]), "input grad differs between the bounded and the exact tile grid"
