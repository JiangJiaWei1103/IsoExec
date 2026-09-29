"""Ordered dense-MLP inventory and bitwise forward parity against the incumbent. Gate/up remain
separate projections and down uses the fixed leaf tree.
"""

from __future__ import annotations

import itertools

import pytest
import torch

from isoexec.nn import inventory
from isoexec.nn.mlp import MLP
from isoexec.ops.table import OpTable
from isoexec.schema import col, dense_vocabulary, make_sequence_context, row

from isoexec.nn.tests import _gdn_fixtures as F

CU_SEQLENS = (0, 4, 9)

#: The signed-zero case wants enough lanes for the 1-in-256 all-negative-leaf event to appear.
LONG_CU_SEQLENS = (0, 48, 100)

WIDTHS = [pytest.param(w, id=f"intermediate_{w}") for w in (8, 128, 512, 1536)]


def _sequence(cu):
    t = torch.tensor(cu, dtype=torch.int32)
    pos = torch.cat([torch.arange(b - a) for a, b in itertools.pairwise(cu)]).to(torch.int64)
    max_q = max(b - a for a, b in itertools.pairwise(cu))
    return lambda: make_sequence_context(pos, t, max_q=max_q)


def _run(spec, *, seed, cu=CU_SEQLENS, scales=None, weight_scale=1.0, x_scale=1.0, nan_at=None):
    left, right = F.mlp_incumbent(spec, device="cpu"), F.mlp_component(spec, device="cpu")
    right.apply_placement(F.placement(), site=F.MLP_SITE, op_table=OpTable(mode="reference"))
    F.mirror_weights(left, right, seed=seed, scales=scales, default=weight_scale)
    gen = torch.Generator().manual_seed(seed + 1)
    x = (torch.randn(cu[-1], F.HIDDEN, generator=gen, dtype=torch.float32) * x_scale).to(torch.bfloat16)
    if nan_at is not None:
        x[nan_at, 3] = float("nan")
    seq = _sequence(cu)
    with torch.no_grad():
        return left(x, seq()), right(x, seq())




@pytest.mark.parametrize("width", WIDTHS)
def test_inventory_equals_the_incumbent_vocabulary(width):
    spec = F.mlp_spec(intermediate=width)
    got = list(inventory(F.mlp_component(spec, device="meta"), prefix=F.MLP_SITE).values())
    want = list(dense_vocabulary(F.NS, spec, F.HIDDEN))
    assert got == want, f"\n got: {got}\nwant: {want}"


def test_the_comparison_is_ordered_and_field_for_field():
    rows = list(inventory(F.mlp_component(F.mlp_spec()), prefix=F.MLP_SITE).values())
    assert [t.name.rsplit(".", 1)[1] for t in rows] == ["gate", "up", "down"]
    by_role = {t.name.rsplit(".", 1)[1]: t for t in rows}
    assert by_role["gate"].shard == col() and by_role["gate"].shard.units is None
    assert by_role["up"].shape == (F.INTERMEDIATE, F.HIDDEN)
    assert by_role["down"].shard == row() and by_role["down"].shape == (F.HIDDEN, F.INTERMEDIATE)
    assert {t.dtype for t in rows} == {"bf16"}


def test_a_dense_mlp_declares_no_state_and_records_its_configuration():
    mlp = F.mlp_component(F.mlp_spec())
    assert mlp.state_specs() == ()
    assert mlp.facts() == {
        "kind": "mlp",
        "hidden": F.HIDDEN,
        "intermediate": F.INTERMEDIATE,
        "activation": "silu_mul",
        "held_dtype": "bf16",
    }


def test_construction_is_global_shaped_on_meta_and_allocates_nothing():
    mlp = F.mlp_component(F.mlp_spec())
    assert {p.device.type for p in mlp.parameters()} == {"meta"}
    assert mlp.site is None and mlp.placement is None


def test_the_constructor_validates_its_own_domain():
    with pytest.raises(ValueError, match="must be >= 1"):
        MLP(hidden=F.HIDDEN, intermediate=0)
    with pytest.raises(ValueError, match="activation must be one of"):
        MLP(hidden=F.HIDDEN, intermediate=8, activation="gelu_mul")




@pytest.mark.parametrize("width", WIDTHS)
def test_forward_is_bit_identical_to_the_incumbent(width):
    left, right = _run(F.mlp_spec(intermediate=width), seed=7)
    assert torch.equal(F.bits(left), F.bits(right))


def test_the_bit_comparator_sees_what_allclose_cannot():
    """The comparator itself, on the two differences a float equality is blind to."""
    zeros = torch.tensor([0.0, -0.0], dtype=torch.bfloat16)
    assert torch.allclose(zeros[:1], zeros[1:]) and not torch.equal(F.bits(zeros[:1]), F.bits(zeros[1:]))
    nan, same_nan = (torch.tensor([float("nan")], dtype=torch.bfloat16) for _ in range(2))
    assert not (nan == same_nan).item() and torch.equal(F.bits(nan), F.bits(same_nan))


def test_signed_zeros_and_nans_agree_bit_for_bit(capsys):
    """Use integer views to compare NaN payloads and signed zeros; assert those lanes are present
    so the case is nonvacuous.
    """
    left, right = _run(
        F.mlp_spec(),
        seed=3,
        cu=LONG_CU_SEQLENS,
        scales={"down": 1e-23},
        weight_scale=1e-6,
        x_scale=1e-5,
        nan_at=90,
    )
    lo, ro = F.bits(left), F.bits(right)
    assert torch.equal(lo, ro)
    neg_zero = torch.tensor(-0.0, dtype=torch.bfloat16).view(torch.int16)
    nan_lanes, minus_zero, plus_zero = int(left.isnan().sum()), int((lo == neg_zero).sum()), int((lo == 0).sum())
    with capsys.disabled():
        print(
            f"\n  lanes {left.numel()}: NaN {nan_lanes}, -0.0 {minus_zero}, +0.0 {plus_zero} "
            f"-- all bit-identical between common.Mlp and nn.MLP"
        )
    assert nan_lanes > 0 and minus_zero > 0 and plus_zero > 0
    assert int(left.isnan().any(dim=1).sum()) == 1  # one token in, one token out


def test_the_parity_oracle_is_not_comparing_a_module_against_itself():
    """A guard on the proof: these are two different classes over two different mechanisms."""
    spec = F.mlp_spec()
    left, right = F.mlp_incumbent(spec), F.mlp_component(spec)
    assert type(left) is not type(right)
    assert hasattr(left, "ops") and not hasattr(right, "ops")  # a table on one side, slots on the other
    right.apply_placement(F.placement(), site=F.MLP_SITE, op_table=OpTable(mode="reference"))
    assert set(right.slots.resolved()) == {"mm", "act", "row_parallel", "tp_copy"}
    # fc2 runs the leaf tree, not mm: the fallback that conflated them is the 41.4% disagreement.
    assert right.slots.resolved()["row_parallel"].op == "collectives.row_parallel"
    assert right.slots.row_parallel is not right.slots.mm
