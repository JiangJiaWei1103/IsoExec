"""PROOF 2 (L0, CPU): ``nn.MoE`` and the incumbent mixture are BITWISE the same forward.

Both tiers resolve the same plain-torch references -- on a non-accelerator host that is the only
thing either can run -- so what is under test is the COMPOSITION: the order of the five stages, the
fp32 router GEMM and its exact upcast of a bf16 activation, which spec the routing mechanics are
handed, whether the routed probabilities are applied before or after the expert fc2, and what the
combine folds and in which order. A rounding-schedule change hides in exactly those places and in
nothing a shape assertion would catch.

The comparison is on BIT PATTERNS, not ``allclose``. The last case plants a NaN in one packed
sequence and drives every expert's fc2 into bf16 underflow, so the fp32 output carries NaN lanes
and both signed zeros; an equality that could not tell ``-0.0`` from ``+0.0``, or one NaN from
another, would pass that case while agreeing about nothing. The lane counts are asserted and
printed, so the case cannot go quietly vacuous if the scales stop underflowing.

Why signed zero is reachable at all here, and therefore worth policing: the routed terms leave the
expert fc2 as a bf16 GEMM output, and a bf16 round KEEPS THE SIGN of a value that underflows. Two
negative terms then sum to ``-0.0`` in the combine's fp32 accumulator, while one of each sums to
``+0.0``. The combine's fold order is exactly what decides which -- the property ``ops/moe/spec.py``
pins and the EP proof exists to defend -- so a comparison that reads floats would be blind to the
one difference this op's contract is about.
"""

from __future__ import annotations

import itertools

import pytest
import torch

from isoexec.ops.table import OpTable
from isoexec.schema import make_sequence_context

from . import _moe_fixtures as F

#: Two packed sequences of 4 and 5 tokens -- the trainer's packing IS the engine's prefill.
CU_SEQLENS = (0, 4, 9)


def _sequence():
    cu = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    pos = torch.cat([torch.arange(b - a) for a, b in itertools.pairwise(CU_SEQLENS)]).to(torch.int64)
    max_q = max(b - a for a, b in itertools.pairwise(CU_SEQLENS))
    return make_sequence_context(pos, cu, max_q=max_q)


def _run(mlp, *, seed: int, scales=None, weight_scale: float = 1.0, plant_nan: bool = False, x_scale: float = 1.0,
         aux: bool = False):
    """Both modules, same weights, same input, same sequence context -> their two outputs."""
    left, right = F.incumbent(mlp, device="cpu"), F.component(mlp, device="cpu")
    right.apply_placement(F.placement(), site=F.SITE, op_table=OpTable(mode="reference"))
    F.mirror_weights(left, right, seed=seed, scales=scales, default=weight_scale)
    gen = torch.Generator().manual_seed(seed + 1)
    x = (torch.randn(CU_SEQLENS[-1], F.HIDDEN, generator=gen, dtype=torch.float32) * x_scale).to(torch.bfloat16)
    if plant_nan:
        x[5, 3] = float("nan")  # inside the second packed sequence; the first stays finite
    la, ra = ({}, {}) if aux else (None, None)
    with torch.no_grad():
        return left(x, _sequence(), la), right(x, _sequence(), ra), la, ra


CASES = [
    pytest.param(kwargs, id=name)
    for kwargs, name in [
        ({}, "shared_gated"),
        ({"shared_expert_gate": False}, "shared_ungated"),
        ({"shared_intermediate": 0}, "no_shared"),
        ({"routing": "sigmoid_noaux_bias_select", "routed_scale": 2.5}, "sigmoid_bias_shared"),
        ({"routing": "sigmoid_noaux_bias_select", "shared_intermediate": 0}, "sigmoid_bias_no_shared"),
        ({"routing": "sigmoid_noaux_bias_select", "shared_expert_gate": False}, "sigmoid_bias_ungated"),
        ({"top_k": 1}, "top_1"),
        ({"top_k": 8}, "top_k_equals_experts"),
        ({"num_experts": 2, "top_k": 2}, "two_experts"),
    ]
]


@pytest.mark.parametrize("kwargs", CASES)
def test_forward_is_bit_identical_to_the_incumbent(kwargs):
    left, right, _, _ = _run(F.spec(**kwargs), seed=7)
    assert torch.equal(F.bits(left), F.bits(right))


@pytest.mark.parametrize("kwargs", CASES)
def test_the_router_side_output_agrees_by_name_and_by_bits(kwargs):
    """``scores_full`` is the trainer's aux channel, keyed by the layer's own site on both sides."""
    _, _, la, ra = _run(F.spec(**kwargs), seed=11, aux=True)
    assert list(la) == [f"{F.SITE}.router.scores_full"] == list(ra)
    assert torch.equal(F.bits(la[f"{F.SITE}.router.scores_full"]), F.bits(ra[f"{F.SITE}.router.scores_full"]))


def test_the_bit_comparator_sees_what_allclose_cannot():
    """The comparator itself, on the two differences a float equality is blind to."""
    zeros = torch.tensor([0.0, -0.0], dtype=torch.float32)
    assert torch.allclose(zeros[:1], zeros[1:]) and not torch.equal(F.bits(zeros[:1]), F.bits(zeros[1:]))
    nan, same_nan = (torch.tensor([float("nan")], dtype=torch.float32) for _ in range(2))
    assert not (nan == same_nan).item() and torch.equal(F.bits(nan), F.bits(same_nan))


def test_signed_zeros_and_nans_agree_bit_for_bit(capsys):
    """Every expert fc2 underflows bf16 with a NaN planted upstream, so both zero signs appear.

    ``down`` (routed and shared alike) is scaled so the fc2 GEMM's bf16 output lands below the
    smallest subnormal. The round keeps the SIGN, the fp32 combine sums ``k`` of them, and whether
    a lane ends ``-0.0`` or ``+0.0`` is decided by the signs the fold saw -- which is the whole
    reason this comparison reads integers.
    """
    mlp = F.spec()
    left, right, _, _ = _run(
        mlp, seed=3, scales={".down": 1e-35}, weight_scale=1e-2, x_scale=1e-2, plant_nan=True
    )
    lo, ro = F.bits(left), F.bits(right)
    assert torch.equal(lo, ro)
    neg_zero = torch.tensor(-0.0, dtype=torch.float32).view(torch.int32)
    nan_lanes, minus_zero, plus_zero = int(left.isnan().sum()), int((lo == neg_zero).sum()), int((lo == 0).sum())
    with capsys.disabled():
        print(
            f"\n  lanes {left.numel()}: NaN {nan_lanes}, -0.0 {minus_zero}, +0.0 {plus_zero} "
            f"-- all bit-identical between common.MoE and nn.MoE"
        )
    assert nan_lanes > 0 and minus_zero > 0 and plus_zero > 0


def test_the_parity_oracle_is_not_comparing_a_module_against_itself():
    """A guard on the proof: these are two different classes over two different mechanisms."""
    mlp = F.spec()
    left, right = F.incumbent(mlp), F.component(mlp)
    assert type(left) is not type(right)
    assert hasattr(left, "ops") and not hasattr(right, "ops")  # a table on one side, slots on the other
    right.apply_placement(F.placement(), site=F.SITE, op_table=OpTable(mode="reference"))
    assert set(right.slots.resolved()) >= {"route_score", "route_select", "expert_mlp", "combine", "shared_expert"}
    # And the oracle really is the incumbent's own composition, not a second call into the component.
    assert left.forward.__func__ is not right.forward.__func__


def test_the_underflow_case_is_not_vacuous_without_the_scales():
    """A guard on the guard: at the ordinary scales there are no signed-zero lanes to compare."""
    left, _, _, _ = _run(F.spec(), seed=3)
    assert int((F.bits(left) == torch.tensor(-0.0).view(torch.int32)).sum()) == 0
    assert int(left.isnan().sum()) == 0
