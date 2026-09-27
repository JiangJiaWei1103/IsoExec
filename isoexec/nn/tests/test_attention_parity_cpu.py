"""PROOF 2 (L0, CPU): ``nn.Attention`` and the incumbent composition are BITWISE the same forward.

The two modules resolve the same plain-torch references -- on a non-accelerator host that is the
only thing either tier can run -- so what is under test is the COMPOSITION: the op order, which
tensor is cast where, what the q/k norm and the rotation are handed, and what the out projection
reduces. A rounding-schedule change hides in exactly those places and in nothing a shape assertion
would catch.

The comparison is on BIT PATTERNS, not ``allclose``. The last case plants a NaN and drives the out
projection into bf16 underflow, so the output carries NaN lanes and both signed zeros; an equality
that could not tell ``-0.0`` from ``+0.0``, or one NaN from another, would pass that case while
agreeing about nothing. The lane counts are asserted, so the case cannot go quietly vacuous if the
scales stop underflowing.
"""

from __future__ import annotations

import itertools

import pytest
import torch

from isoexec.ops.table import OpTable
from isoexec.schema import make_sequence_context

from . import _fixtures as F

#: Two packed sequences of 4 and 5 tokens -- the trainer's packing IS the engine's prefill.
CU_SEQLENS = (0, 4, 9)


def _sequence(*, mrope: bool):
    cu = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    pos = torch.cat([torch.arange(b - a) for a, b in itertools.pairwise(CU_SEQLENS)]).to(torch.int64)
    if mrope:  # the three MRoPE rows coincide for text; the SELECTION still runs
        pos = pos.repeat(3, 1)
    max_q = max(b - a for a, b in itertools.pairwise(CU_SEQLENS))
    return lambda: make_sequence_context(pos, cu, max_q=max_q)


def _run(row, *, seed: int, scales=None, weight_scale: float = 1.0, plant_nan: bool = False, x_scale: float = 1.0):
    """Both modules, same weights, same input, same seeded context -> their two outputs."""
    left, right = F.incumbent(row, device="cpu"), F.component(row, device="cpu")
    right.apply_placement(F.placement(), site=F.SITE, op_table=OpTable(mode="reference"))
    F.mirror_weights(left, right, seed=seed, scales=scales, default=weight_scale)
    gen = torch.Generator().manual_seed(seed + 1)
    x = (torch.randn(CU_SEQLENS[-1], F.HIDDEN, generator=gen, dtype=torch.float32) * x_scale).to(torch.bfloat16)
    if plant_nan:
        x[5, 3] = float("nan")  # inside the second packed sequence, so causality keeps row 0 finite
    seq = _sequence(mrope=row.mrope_section is not None)
    with torch.no_grad():
        return left(x, seq()), right(x, seq())


CASES = [
    pytest.param(kwargs, id=name)
    for kwargs, name in [
        ({}, "qwen_tiny"),
        ({"qk_norm": None}, "no_qk_norm"),
        ({"out_gate": None}, "no_out_gate"),
        ({"qk_norm": None, "out_gate": None}, "no_qk_norm_no_out_gate"),
        ({"qkv_bias": True}, "qkv_bias_on"),
        ({"qk_norm": None, "qkv_bias": True}, "qkv_bias_on_no_qk_norm"),
        ({"out_gate": None, "qkv_bias": True}, "qkv_bias_on_no_out_gate"),
        ({"out_gate": "swish"}, "swish_gate"),
        ({"mrope": True}, "mrope"),
        ({"heads": 8, "kv_heads": 1}, "mqa_8x1"),
    ]
]


@pytest.mark.parametrize("kwargs", CASES)
def test_forward_is_bit_identical_to_the_incumbent(kwargs):
    left, right = _run(F.spec(**kwargs), seed=7)
    assert torch.equal(F.bits(left), F.bits(right))


def test_the_bit_comparator_sees_what_allclose_cannot():
    """The comparator itself, on the two differences a float equality is blind to."""
    zeros = torch.tensor([0.0, -0.0], dtype=torch.bfloat16)
    assert torch.allclose(zeros[:1], zeros[1:]) and not torch.equal(F.bits(zeros[:1]), F.bits(zeros[1:]))
    nan, same_nan = (torch.tensor([float("nan")], dtype=torch.bfloat16) for _ in range(2))
    assert not (nan == same_nan).item() and torch.equal(F.bits(nan), F.bits(same_nan))


def test_signed_zeros_and_nans_agree_bit_for_bit(capsys):
    """The out projection underflows bf16 (so both signed zeros appear) with a NaN planted upstream.

    ``o`` is scaled so that its fp32 partials land below the smallest bf16 subnormal: the rounding
    keeps the SIGN, which is the whole reason this comparison reads integers.
    """
    left, right = _run(F.spec(), seed=3, scales={"o": 1e-25}, weight_scale=1e-10, x_scale=1e-10, plant_nan=True)
    lo, ro = F.bits(left), F.bits(right)
    assert torch.equal(lo, ro)
    neg_zero = torch.tensor(-0.0, dtype=torch.bfloat16).view(torch.int16)
    nan_lanes, minus_zero, plus_zero = int(left.isnan().sum()), int((lo == neg_zero).sum()), int((lo == 0).sum())
    with capsys.disabled():
        print(
            f"\n  lanes {left.numel()}: NaN {nan_lanes}, -0.0 {minus_zero}, +0.0 {plus_zero} "
            f"-- all bit-identical between common.Attention and nn.Attention"
        )
    assert nan_lanes > 0 and minus_zero > 0 and plus_zero > 0


def test_the_parity_oracle_is_not_comparing_a_module_against_itself():
    """A guard on the proof: these are two different classes over two different mechanisms."""
    row = F.spec()
    left, right = F.incumbent(row), F.component(row)
    assert type(left) is not type(right)
    assert hasattr(left, "ops") and not hasattr(right, "ops")  # a table on one side, slots on the other
    right.apply_placement(F.placement(), site=F.SITE, op_table=OpTable(mode="reference"))
    assert set(right.slots.resolved()) >= {"mm", "core", "qk_rope", "row_parallel"}
