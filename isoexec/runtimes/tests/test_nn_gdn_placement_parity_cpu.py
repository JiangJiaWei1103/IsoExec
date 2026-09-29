"""Compare component and incumbent GDN placement geometry across degrees and ranks. Unequal head
counts and below-granule cases must agree: trainers refuse incomplete heads, while engines
replicate them.
"""

from __future__ import annotations
from isoexec.ops.table import OpTable as ImplementationTable

import pytest

from isoexec.tests.incumbent import build_unified_model
from isoexec.tests.incumbent.bindings import reference_table
from isoexec.nn.component import PlacementError
from isoexec.nn.tests import _gdn_fixtures as F
from isoexec.runtimes import parallel as P
from isoexec.tests.incumbent import shard as incumbent_shard

#: ``(key_heads, value_heads, tp)``. Rows with ``tp > key_heads`` are the no-gather-seam case;
#: rows with ``value_heads != key_heads`` are every shipped Qwen3.5 linear row.
GEOMETRIES = [
    (4, 8, 1),
    (4, 8, 2),
    (4, 8, 4),
    (4, 8, 8),  # tp > key_heads: keys are below the granule, values are exactly at it
    (4, 4, 4),
    (2, 8, 4),  # tp > key_heads while values still divide
    (2, 8, 8),
    (1, 4, 4),
    (8, 8, 2),
    (8, 16, 8),
    (1, 2, 2),
]


def _spec(hk, hv):
    return F.spec(key_heads=hk, value_heads=hv)


def _incumbent(spec, placement):
    """The sharder's answer: ``_set_local_dims`` on the meta Stack."""
    model = build_unified_model(F.config(spec), reference_table())
    incumbent_shard._set_local_dims(model, placement)
    return model.blocks()[0].mixer


def _component(spec, placement):
    gdn = F.component(spec)
    gdn.apply_placement(placement, site=F.SITE, op_table=ImplementationTable(mode='reference'))
    return gdn


def _below_granule(spec, tp):
    return tp > spec.num_key_heads or tp > spec.num_value_heads


@pytest.mark.parametrize("side", ["trainer", "engine"])
@pytest.mark.parametrize(("hk", "hv", "tp"), GEOMETRIES)
def test_local_head_counts_and_channel_widths_agree(hk, hv, tp, side):
    spec = _spec(hk, hv)
    if side == "trainer" and _below_granule(spec, tp):
        # Not a geometry on this side: ``shard_plan`` refuses the weight plan before the sharder's
        # local-dims pass runs, so there is no incumbent answer to compare. See the refusal test.
        pytest.skip("a trainer below the GDN granule is a refusal, not a geometry")
    for rank in range(tp):
        placement = F.placement(tp, rank, side=side)
        mixer = _incumbent(spec, placement)
        gdn = _component(spec, placement)
        where = f"hk={hk} hv={hv} tp={tp} rank={rank} side={side}"
        assert (gdn.key_heads_local, gdn.value_heads_local) == (mixer.hk, mixer.hv), f"head counts at {where}"
        assert (gdn.key_dim_local, gdn.value_dim_local) == (mixer.key_dim, mixer.value_dim), f"widths at {where}"
        # The widths are the head counts times the per-head dims, on both sides, at every rank.
        assert gdn.key_dim_local == gdn.key_heads_local * F.KEY_HEAD_DIM
        assert gdn.value_dim_local == gdn.value_heads_local * F.VALUE_HEAD_DIM


def test_the_matrix_actually_contains_the_cases_it_exists_for():
    """A guard on the proof: without these rows the file would assert nothing new."""
    assert any(tp > hk for hk, _, tp in GEOMETRIES), "no tp > key_heads row"
    assert any(hv != hk for hk, hv, _ in GEOMETRIES), "no value_heads != key_heads row"
    assert any(tp > hk and tp <= hv for hk, hv, tp in GEOMETRIES), "no row where only the KEYS are below granule"


@pytest.mark.parametrize(("hk", "hv", "tp"), [(4, 8, 8), (2, 8, 4), (2, 8, 8), (1, 4, 4), (1, 2, 2)])
def test_a_trainer_below_the_granule_is_refused_on_both_tiers(hk, hv, tp):
    """GDN has no gather seam, so the plan is refused rather than split -- on both sides of the move.

    ``shard_plan`` is the incumbent's refusal point (via ``below_units_policy``), and it refuses the
    weight plan; the component refuses the same placement before it derives any geometry. Two
    refusals, one reason.
    """
    spec = _spec(hk, hv)
    placement = F.placement(tp, 0, side="trainer")
    with pytest.raises(P.ShardError):
        P.shard_plan(F.config(spec), placement)
    with pytest.raises(PlacementError, match="no gather seam"):
        _component(spec, placement)


@pytest.mark.parametrize(("hk", "hv", "tp"), [(4, 8, 8), (2, 8, 4), (1, 4, 4)])
def test_an_engine_replicates_the_head_the_trainer_may_not_split(hk, hv, tp):
    spec = _spec(hk, hv)
    for rank in range(tp):
        mixer = _incumbent(spec, F.placement(tp, rank, side="engine"))
        gdn = _component(spec, F.placement(tp, rank, side="engine"))
        assert gdn.key_heads_local == mixer.hk == 1
        assert (gdn.value_heads_local, gdn.value_dim_local) == (mixer.hv, mixer.value_dim)


@pytest.mark.parametrize(("hk", "hv", "tp"), [(4, 8, 3), (4, 8, 6), (8, 16, 5)])
def test_both_tiers_refuse_the_same_impossible_degrees(hk, hv, tp):
    """A tp that neither divides the heads nor is a multiple of them has no lowering at all."""
    spec = _spec(hk, hv)
    placement = F.placement(tp, 0, side="engine")
    with pytest.raises(P.ShardError):
        _incumbent(spec, placement)
    with pytest.raises(PlacementError):
        _component(spec, placement)


def test_context_parallelism_is_refused_on_both_tiers_and_the_two_tiers_refuse_DIFFERENTLY():
    """Both tiers reject CP across GDN recurrence and convolution halos. The schema path names a
    row index; component placement names its site.
    """
    spec = _spec(4, 8)
    cfg, placement = F.config(spec), F.placement(1, 0, side="trainer", cp=2)
    with pytest.raises(P.ShardError) as incumbent:
        incumbent_shard._refuse_context_parallel_rows(cfg, placement)
    with pytest.raises(PlacementError) as component:
        _component(spec, placement)
    for message in (str(incumbent.value), str(component.value)):
        assert "context parallelism (cp=2)" in message
        assert "conv halo cross" in message  # the kind's own reason, on both tiers
    # The incumbent judges a CONFIG and can only point at a row; the tier judges the kind it reached.
    assert "dense softmax-attention models only" in str(incumbent.value)
    assert "row 0 is GDN" in str(incumbent.value)
    assert "states no context-parallel form" in str(component.value)
    assert F.SITE in str(component.value)  # the site the walk already has, in place of a row index
    assert "row 0" not in str(component.value)


def test_context_parallelism_is_refused_before_any_geometry_is_derived():
    """A refusal that ran after the narrowing would leave a half-placed component behind."""
    gdn = F.component(_spec(4, 8))
    with pytest.raises(PlacementError, match=r"cp=2"):
        gdn.apply_placement(F.placement(1, 0, side="trainer", cp=2), site=F.SITE, op_table=ImplementationTable(mode='reference'))
    assert (gdn.key_heads_local, gdn.value_heads_local) == (4, 8)  # untouched globals
    assert set(gdn.slots.unfilled()) == set(gdn.SLOTS)


def test_apply_placement_refuses_re_entry():
    """The transform is applied once. A second pass would halve already-derived geometry again."""
    gdn = _component(_spec(4, 8), F.placement(2, 0))
    with pytest.raises(PlacementError, match="already ran"):
        gdn.apply_placement(F.placement(2, 0), site=F.SITE, op_table=ImplementationTable(mode='reference'))
    assert (gdn.key_heads_local, gdn.value_heads_local) == (2, 4)
