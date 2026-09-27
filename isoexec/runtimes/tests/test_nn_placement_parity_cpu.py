"""PROOF 3 (L0, CPU): ``nn.Attention.apply_placement`` derives the geometry the sharder derives.

The component now owns the arithmetic ``runtimes/parallel.py::_set_local_dims`` and
``_install_kv_gather`` perform today, because it is the one thing that knows both halves of the
fact: its own ``kv_heads``, and the side whose below-units policy decides what happens underneath
them. This file pins the two against each other over a matrix that includes the case the move
exists for -- ``tp > kv_heads``, where a TRAINER splits the k/v WEIGHT below the head and
``kv_gather`` puts the head back together, so the local ACTIVATION heads are whole heads even though
the weight shard is a fraction of one.

It lives under ``runtimes/`` rather than ``nn/`` because it is a comparison ACROSS the tier edge and
``nn -> runtimes`` is forbidden (``checks/lint.py``). The side that may import both is this one.
"""

from __future__ import annotations
from isoexec.ops.table import OpTable as ImplementationTable

import pytest

from isoexec.tests.incumbent import build_unified_model
from isoexec.core.bindings import identity
from isoexec.tests.incumbent.bindings import reference_table
from isoexec.nn.component import PlacementError
from isoexec.nn.tests import _fixtures as F
from isoexec.runtimes import parallel as P
from isoexec.tests.incumbent import shard as incumbent_shard

#: (query heads, kv heads, tp). The rows with ``tp > kv_heads`` are the split-below-units case.
GEOMETRIES = [
    (4, 2, 1),
    (4, 2, 2),
    (4, 2, 4),  # tp > kv_heads: the trainer splits the weight below the head
    (4, 4, 4),
    (4, 1, 2),  # multi-query, one kv head shared by every rank
    (4, 1, 4),
    (8, 2, 8),  # four ranks share each kv head
    (8, 8, 1),
]


def _incumbent(row, placement):
    """The sharder's answer: ``_set_local_dims`` + ``_install_kv_gather`` on the meta Stack."""
    model = build_unified_model(F.config(row), reference_table())
    incumbent_shard._set_local_dims(model, placement)
    gathered = incumbent_shard._install_kv_gather(model, placement)
    mixer = model.blocks()[0].mixer
    return mixer, set(gathered)


def _component(row, placement):
    attn = F.component(row)
    attn.apply_placement(placement, site=F.SITE, op_table=ImplementationTable(mode='reference'))
    return attn


@pytest.mark.parametrize("side", ["trainer", "engine"])
@pytest.mark.parametrize(("heads", "kv_heads", "tp"), GEOMETRIES)
def test_local_head_counts_and_the_kv_gather_decision_agree(heads, kv_heads, tp, side):
    row = F.spec(heads=heads, kv_heads=kv_heads)
    for rank in range(tp):
        placement = F.placement(tp, rank, side=side)
        mixer, gathered = _incumbent(row, placement)
        attn = _component(row, placement)

        assert (attn.heads_local, attn.kv_heads_local) == (mixer.num_q_heads, mixer.num_kv_heads), (
            f"heads/kv_heads at tp={tp} rank={rank} side={side}"
        )
        installed = mixer.kv_gather is not identity
        assert installed == (F.NS in gathered)
        seam = attn.slots.resolved()["kv_gather"]
        assert (seam.impl != "none") == installed, f"kv_gather decision at tp={tp} rank={rank} side={side}"
        if installed:
            # Same factory, same arguments: the callable names itself after both.
            assert attn.slots.kv_gather.__name__ == mixer.kv_gather.__name__
            assert dict(seam.inputs) == {"tp": tp, "side": side, "kv_heads": kv_heads}


def test_the_split_below_units_case_is_actually_in_the_matrix():
    """A guard on the proof: without a tp > kv_heads row this file would assert nothing new."""
    assert any(tp > kv for _, kv, tp in GEOMETRIES)
    row = F.spec(heads=4, kv_heads=2)
    attn = _component(row, F.placement(4, 0, side="trainer"))
    # The WEIGHT shard is half a head; the ACTIVATION the core sees is one WHOLE head.
    plan = P.shard_plan(F.config(row), F.placement(4, 0, side="trainer"))
    assert plan[f"{F.SITE}.k"].local_shape == (F.KV_HEADS * F.HEAD_DIM // 4, F.HIDDEN)
    assert attn.kv_heads_local == 1
    assert attn.slots.resolved()["kv_gather"].impl != "none"


def test_an_engine_replicates_the_head_and_installs_no_gather():
    attn = _component(F.spec(heads=4, kv_heads=2), F.placement(4, 3, side="engine"))
    assert attn.kv_heads_local == 1
    assert attn.slots.resolved()["kv_gather"].impl == "none"


@pytest.mark.parametrize(("heads", "kv_heads", "tp"), [(4, 2, 8), (4, 2, 3), (8, 2, 16)])
def test_both_tiers_refuse_the_same_impossible_placements(heads, kv_heads, tp):
    row = F.spec(heads=heads, kv_heads=kv_heads)
    placement = F.placement(tp, 0, side="trainer")
    with pytest.raises(P.ShardError):
        _incumbent(row, placement)
    with pytest.raises(PlacementError):
        _component(row, placement)


def test_apply_placement_refuses_re_entry():
    """The transform is applied ONCE. A second pass would halve already-derived geometry again."""
    attn = _component(F.spec(), F.placement(2, 0))
    with pytest.raises(PlacementError, match="already ran"):
        attn.apply_placement(F.placement(2, 0), site=F.SITE, op_table=ImplementationTable(mode='reference'))
    assert attn.heads_local == F.HEADS // 2
