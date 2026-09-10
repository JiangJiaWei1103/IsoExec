"""L0 (CPU): the DECLINE path of the engine's `moe.expert_mlp` binding.

The fused engine binding attests `fused` whether or not its predicate admitted the shape, because
the declined path runs the twin the manifest calls it `bitwise_equal_to`. That makes the decline
path both load-bearing and unreachable in production -- no GPU gate exercises it, and a defect
there turns a bit-neutral fallback into a dead engine at exactly the moment something else has
already gone wrong.

Everything the predicate looks at is host-side and shape-only, so the whole branch is decidable on
the CPU with no vLLM, no Triton and no kernels: the decline is taken before any of them are reached.

WHAT THIS PINS, and why each has been wrong at least once:

* the fallback is called with `n_leaves` only when it TAKES one. `runtimes.eager.host.
  expert_mlp_batched` does; `common/reference.ref_expert_mlp` -- the A19 oracle's binding, and the
  base of the table `reference_table()` builds -- does not.
* the census moves on a decline. `served > 0` is the only evidence the fused kernels ran, so a
  decline that did not increment `declined` would leave the two indistinguishable.
* the decline REASONS are bounded strings. `_ENGINE_DECLINED` is a per-process set kept so each
  reason logs once; a reason interpolating a token count would grow one entry per decode step.
"""

import pytest
import torch

from isoexec.common.moe.routing import RoutingResult
from isoexec.ops.moe.moe_fused_experts import (
    _engine_fused_declines,
    engine_expert_mlp_fused,
    engine_fused_experts_counts,
)

E, H, I, K, T = 4, 8, 4, 2, 3


def _operands(dtype=torch.bfloat16):
    x = torch.zeros(T, H, dtype=dtype)
    gate_up = torch.zeros(E, 2 * I, H, dtype=dtype)
    down = torch.zeros(E, H, I, dtype=dtype)
    routing = RoutingResult(torch.zeros(T, K, dtype=torch.int32), torch.zeros(T, K), None)
    return x, routing, gate_up, down


@pytest.mark.parametrize("takes_leaves", [True, False])
def test_decline_calls_the_fallback_with_the_signature_it_has(takes_leaves):
    seen = []

    if takes_leaves:

        def fallback(x, routing, gate_up, down, *, n_leaves=8):
            seen.append(n_leaves)
            return "twin"

    else:

        def fallback(x, routing, gate_up, down):  # ref_expert_mlp's signature
            seen.append(None)
            return "twin"

    binding = engine_expert_mlp_fused(fallback, default_leaves=8)
    x, routing, gate_up, down = _operands(torch.float32)  # fp32 -> outside the fc1 epilogue's dtypes
    before = engine_fused_experts_counts()
    assert binding(x, routing, gate_up, down, n_leaves=4) == "twin"
    after = engine_fused_experts_counts()
    assert seen == [4 if takes_leaves else None]
    assert after["declined"] == before["declined"] + 1 and after["served"] == before["served"]


def test_the_predicate_admits_the_production_geometry_and_names_each_refusal():
    x, routing, gate_up, down = _operands()
    # The production geometry passes every DEVICE-INDEPENDENT clause; `is_cuda` is deliberately
    # ordered after them so the rest stay reachable from here.
    assert _engine_fused_declines(x, routing, gate_up, down, 4, E, 2 * I, H, I) == "x is not on CUDA"
    for n_leaves, expect in (
        (3, "n_leaves=3 is not a power of two <= 8"),
        (16, "n_leaves=16 is not a power of two <= 8"),
    ):
        assert _engine_fused_declines(x, routing, gate_up, down, n_leaves, E, 2 * I, H, I) == expect
    # a moe_intermediate shard the leaf tree cannot cut evenly (I=6 with n_leaves=4)
    gu6 = torch.zeros(E, 12, H, dtype=x.dtype)
    dn6 = torch.zeros(E, H, 6, dtype=x.dtype)
    assert "not divisible by n_leaves=4" in _engine_fused_declines(x, routing, gu6, dn6, 4, E, 12, H, 6)
    # a weight geometry that is not [E,2I,H] / [E,H,I]
    assert "expert weight geometry" in _engine_fused_declines(
        x, routing, gate_up, torch.zeros(E, H, I + 1, dtype=x.dtype), 4, E, 2 * I, H, I
    )
    # a mixed-dtype weight set
    assert "weight dtypes" in _engine_fused_declines(x, routing, gate_up.float(), down, 4, E, 2 * I, H, I)


def test_decline_reasons_carry_no_token_count():
    """`_ENGINE_DECLINED` keeps one entry per distinct reason for the life of the process."""
    x, routing, gate_up, down = _operands(torch.float32)
    reasons = set()
    for t in (1, 7, 4096):
        r = RoutingResult(torch.zeros(t, K, dtype=torch.int32), torch.zeros(t, K), None)
        reasons.add(_engine_fused_declines(torch.zeros(t, H), r, gate_up, down, 4, E, 2 * I, H, I))
    assert len(reasons) == 1, f"a decline reason varies with T and would grow unboundedly: {reasons}"
    # and the rank/dtype clause, which used to interpolate the whole indices shape
    bx, _r, bgu, bd = _operands()
    bad = RoutingResult(torch.zeros(9, K, dtype=torch.int32), torch.zeros(9, K, dtype=torch.bfloat16), None)
    reason = _engine_fused_declines(bx, bad, bgu, bd, 4, E, 2 * I, H, I)
    assert "probs.dtype" in reason and "9" not in reason, reason
