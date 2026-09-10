"""L0 (CPU): the COUNTING arithmetic of the FSDP2 host's own ``clip_grad_norm_``.

The clip coefficient is a function of one number, and that number is a sum over parameters that live
on different meshes. Getting the counting wrong does not raise: it inflates the norm, which scales
every gradient down by a factor nobody sees. The three classes and the ranks that count them:

* ``spec.sharded`` (col / row / expert at ETP>1) -- every rank holds DISTINCT bytes: counted on all;
* an FSDP2-IGNORED dense parameter (this host's fp32 routers) -- replicated over BOTH meshes:
  counted once, on ``(dp_rank, tp_rank) == (0, 0)``;
* everything else (a DTensor replicated over TP, sharded over DP -- the norm gammas) -- counted on
  ``tp_rank == 0``, where the DP all-reduce then sums its shards.

This runs the arithmetic over a fake 2x2 mesh with no torch.distributed at all: the sums are done
per (dp, tp) coordinate in Python and compared against the single-process reference, which is the
whole model's gradient norm. A mis-count shows up as a ratio, and the ratio names the bug (``tp`` for
a TP-replicated DTensor counted everywhere, ``dp*tp`` for a dense one).
"""

from __future__ import annotations

import math

import torch


class _Spec:
    def __init__(self, sharded: bool) -> None:
        self.sharded = sharded


def _counts(name: str, spec: _Spec, replicated: set, dp_rank: int, tp_rank: int) -> bool:
    """The rule under test, transcribed from ``FSDP2UnifiedModel.clip_grad_norm_``."""
    if spec.sharded:
        return True
    if name in replicated:
        return dp_rank == 0 and tp_rank == 0
    return tp_rank == 0


def test_the_counting_rule_reproduces_the_single_process_norm():
    dp, tp = 2, 2
    g = torch.Generator().manual_seed(7)

    # name -> (spec, is FSDP2-ignored dense, the FULL gradient, its per-(dp,tp) local shard)
    model: dict[str, tuple] = {}

    # 1. a TP-SHARDED parameter: distinct bytes on every (dp, tp) coordinate. FSDP2 chunks it over
    #    dp as well, so the local piece is one of dp*tp disjoint blocks.
    full = torch.randn(dp * tp * 4, generator=g)
    model["lm.layers.0.mixer.q"] = (
        _Spec(True),
        False,
        full,
        {(d, t): full[(d * tp + t) * 4 : (d * tp + t) * 4 + 4] for d in range(dp) for t in range(tp)},
    )

    # 2. a DTensor REPLICATED over TP, sharded over DP: the same bytes on both tp ranks.
    full2 = torch.randn(dp * 3, generator=g)
    model["lm.layers.0.pre_attn_norm.weight"] = (
        _Spec(False),
        False,
        full2,
        {(d, t): full2[d * 3 : d * 3 + 3] for d in range(dp) for t in range(tp)},
    )

    # 3. an FSDP2-IGNORED dense parameter: the same bytes on all four coordinates.
    full3 = torch.randn(5, generator=g)
    model["lm.layers.0.mlp.router.weight"] = (
        _Spec(False),
        True,
        full3,
        {(d, t): full3 for d in range(dp) for t in range(tp)},
    )

    replicated = {n for n, (_s, rep, _f, _l) in model.items() if rep}
    reference = math.sqrt(sum(float(f.double().pow(2).sum()) for _n, (_s, _r, f, _l) in model.items()))

    # per-rank partial, then the two all-reduces the host issues (DP then TP): a plain sum here,
    # because both collectives are SUMs over the same scalar on every rank.
    per_rank = {}
    for d in range(dp):
        for t in range(tp):
            sq = 0.0
            for name, (spec, _rep, _f, loc) in model.items():
                if _counts(name, spec, replicated, d, t):
                    sq += float(loc[(d, t)].double().pow(2).sum())
            per_rank[(d, t)] = sq
    # the DP all-reduce sums over d; the TP all-reduce sums over t; every rank ends with the same
    total = sum(per_rank.values())
    assert math.isclose(math.sqrt(total), reference, rel_tol=1e-12), (math.sqrt(total), reference)

    # and the mis-counts the rule exists to prevent are visible as exact factors
    naive_all = sum(
        float(loc[(d, t)].double().pow(2).sum())
        for _n, (_s, _r, _f, loc) in model.items()
        for d in range(dp)
        for t in range(tp)
    )
    assert naive_all > total, "counting every parameter on every rank must over-count"
    dense_sq = float(full3.double().pow(2).sum())
    gamma_sq = float(full2.double().pow(2).sum())
    # dense counted dp*tp times instead of once; the TP-replicated DTensor tp times instead of once
    assert math.isclose(naive_all - total, (dp * tp - 1) * dense_sq + (tp - 1) * gamma_sq, rel_tol=1e-9)


def test_a_zero_grad_parameter_contributes_nothing_and_is_still_clipped():
    """A parameter with ``grad is None`` is skipped entirely; a zero grad contributes 0 and is
    scaled like any other (the coefficient is one scalar for the whole model)."""
    total = torch.tensor(4.0)
    coef = torch.clamp(torch.as_tensor(1.0) / (total + 1e-6), max=1.0)
    z = torch.zeros(3)
    z.mul_(coef)
    assert torch.equal(z, torch.zeros(3))
    g = torch.full((3,), 2.0)
    g.mul_(coef)
    assert torch.allclose(g, torch.full((3,), 2.0 / 4.0), atol=1e-6)
    # below the threshold the clip is the identity, not a scale-up
    assert float(torch.clamp(torch.as_tensor(1.0) / (torch.tensor(0.25) + 1e-6), max=1.0)) == 1.0
