"""PROOF 3 (L0, CPU): ``nn.GDN`` and the incumbent composition are BITWISE the same forward.

The two modules resolve the same plain-torch references -- on a non-accelerator host that is the
only thing either tier can run -- so what is under test is the COMPOSITION: the op order, the ONE
fused in-projection GEMM and how its output is split, which channel range of the convolution becomes
q, k and v, what the core is handed, and what the out projection reduces. A rounding-schedule change
hides in exactly those places and in nothing a shape assertion would catch.

The convolution split is the one worth naming. ``qkv[:, :kd]``, ``[kd : 2kd]``, ``[2kd : 2kd + vd]``
are the q, k and v channel segments, and ``kd != vd`` on every shipped geometry, so a boundary
computed from the wrong head count still reshapes, still runs, and mixes k channels into v.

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

from . import _gdn_fixtures as F

#: Two packed sequences of 4 and 5 tokens -- the trainer's packing IS the engine's prefill, and two
#: of them is what makes the per-request recurrence reset and the conv's per-sequence padding show.
CU_SEQLENS = (0, 4, 9)

#: The signed-zero case runs longer sequences: the lanes it is looking for are the ones where all
#: eight leaves of the row-parallel tree round to a negative zero, which is a 1-in-256 event per
#: lane, so a nine-token forward would find them only by luck.
LONG_CU_SEQLENS = (0, 48, 100)


def _sequence(cu):
    t = torch.tensor(cu, dtype=torch.int32)
    pos = torch.cat([torch.arange(b - a) for a, b in itertools.pairwise(cu)]).to(torch.int64)
    max_q = max(b - a for a, b in itertools.pairwise(cu))
    return lambda: make_sequence_context(pos, t, max_q=max_q)


def _run(spec, *, seed: int, cu=CU_SEQLENS, scales=None, nan_at: int | None = None):
    """Both modules, same weights, same input, same seeded context -> their two outputs."""
    left, right = F.incumbent(spec, device="cpu"), F.component(spec, device="cpu")
    right.apply_placement(F.placement(), site=F.SITE, op_table=OpTable(mode="reference"))
    F.mirror_weights(left, right, seed=seed, scales=scales)
    gen = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(cu[-1], F.HIDDEN, generator=gen, dtype=torch.float32).to(torch.bfloat16)
    if nan_at is not None:
        x[nan_at, 3] = float("nan")  # inside the second packed sequence, so sequence one stays finite
    seq = _sequence(cu)
    with torch.no_grad():
        return left(x, seq()), right(x, seq())


CASES = [
    pytest.param(kwargs, id=name)
    for kwargs, name in [
        ({}, "qwen_tiny_hv_2x_hk"),
        ({"value_heads": 4}, "hv_equals_hk"),
        ({"value_heads": 16}, "hv_4x_hk"),
        ({"key_heads": 1, "value_heads": 4}, "one_key_head"),
        ({"value_head_dim": 64}, "wide_value_head"),
        ({"key_head_dim": 64, "value_head_dim": 32}, "narrow_value_head"),
        ({"conv_kernel": 1}, "conv_kernel_1"),
        ({"conv_kernel": 3}, "odd_conv_kernel"),
        ({"conv_kernel": 8}, "conv_kernel_longer_than_a_sequence"),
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

    ``z`` and ``o`` are scaled together so that the fp32 leaf sums of the row-parallel tree land
    below the smallest bf16 subnormal while still being NONZERO -- a leaf that underflows all the
    way to fp32 zero contributes ``+0.0`` whatever its terms were, and the case would then only ever
    see one of the two zeros. ``z`` is the scale that does it, because the gated out-norm RMS-
    normalizes its other input: the output's magnitude is a function of the gate, not of ``x``.

    The NaN goes in at token 90, inside the second packed sequence. The recurrence carries it to
    every later token of that sequence and to none of the first, which is also a statement that the
    per-request state reset is in the right place.
    """
    left, right = _run(
        F.spec(), seed=3, cu=LONG_CU_SEQLENS, scales={"z": 1e-23, "o": 5e-21}, nan_at=90
    )
    lo, ro = F.bits(left), F.bits(right)
    assert torch.equal(lo, ro)
    neg_zero = torch.tensor(-0.0, dtype=torch.bfloat16).view(torch.int16)
    nan_lanes, minus_zero, plus_zero = int(left.isnan().sum()), int((lo == neg_zero).sum()), int((lo == 0).sum())
    with capsys.disabled():
        print(
            f"\n  lanes {left.numel()}: NaN {nan_lanes}, -0.0 {minus_zero}, +0.0 {plus_zero} "
            f"-- all bit-identical between common.GDN and nn.GDN"
        )
    assert nan_lanes > 0 and minus_zero > 0 and plus_zero > 0
    # The NaN is confined to the sequence it was planted in: rows 0..47 are the first request.
    assert not left[: LONG_CU_SEQLENS[1]].isnan().any()


def test_the_parity_oracle_is_not_comparing_a_module_against_itself():
    """A guard on the proof: these are two different classes over two different mechanisms."""
    spec = F.spec()
    left, right = F.incumbent(spec), F.component(spec)
    assert type(left) is not type(right)
    assert hasattr(left, "ops") and not hasattr(right, "ops")  # a table on one side, slots on the other
    assert hasattr(left, "chunk_size") and not hasattr(right, "chunk_size")  # and a pin on one side only
    right.apply_placement(F.placement(), site=F.SITE, op_table=OpTable(mode="reference"))
    assert set(right.slots.resolved()) == {"mm", "conv", "core", "out_norm", "row_parallel", "tp_copy"}


def test_the_conv_channel_split_is_actually_exercised():
    """A guard on the proof: the conv segments have to be three different widths for it to bite."""
    spec = F.spec()
    gdn = F.component(spec)
    assert gdn.key_dim != gdn.value_dim, "a geometry with kd == vd would not detect a wrong boundary"
    assert tuple(gdn.conv_w.shape) == (2 * gdn.key_dim + gdn.value_dim, 1, spec.conv_kernel)
