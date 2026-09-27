"""PROOF 3 (L0, CPU): ``nn.MoE.apply_placement`` derives the expert placement the sharder derives.

The component now owns what ``runtimes/parallel.py::_set_expert_ranges`` and
``_prune_unheld_experts`` do today: which contiguous range of global expert ids this rank owns, and
which expert submodules survive on it. This file pins the two against each other across the expert
grid -- ``ep>1`` (the expert-MODEL split), ``etp>1`` (the expert-TENSOR split) and ``ep=1`` -- and
checks the three things a shape assertion alone would not:

* the same ``ep_range``;
* the same surviving expert set IN THE SAME ORDER, under the same GLOBAL keys. The combine folds a
  token's ``k`` terms in ascending global expert id (``ops/moe/spec.py::COMBINE_ORDER``), and the
  stacked operand's row order is the ``ModuleList``'s, so a survivor set that was re-keyed ``0..n-1``
  would have identical shapes and a different fold;
* the same local shapes, which stay the GENERIC sharder's arithmetic on both sides -- the point is
  that ``shard_plan`` over the component's inventory and over ``moe_vocabulary`` are the same plan,
  tensor for tensor, so moving the declaration into the module changed no storage decision.

It lives under ``runtimes/`` rather than ``nn/`` because it is a comparison ACROSS the tier edge and
``nn -> runtimes`` is forbidden (``checks/lint.py``). The side that may import both is this one.
"""

from __future__ import annotations
from isoexec.ops.table import OpTable as ImplementationTable

import pytest

from isoexec.tests.incumbent import build_unified_model
from isoexec.tests.incumbent.bindings import reference_table
from isoexec.schema import moe_vocabulary
from isoexec.nn import inventory
from isoexec.nn.component import PlacementError
from isoexec.nn.tests import _moe_fixtures as F
from isoexec.runtimes import parallel as P
from isoexec.tests.incumbent import shard as incumbent_shard
from isoexec.tests.incumbent import table as incumbent_table

#: ``(ep, tp)`` over the expert grid. ``Placement`` fixes ``etp`` from the pair: it is ``tp`` at
#: EP=1 and 1 at EP>1, so these rows are the whole two-dimensional space the schema admits.
GRIDS = [(1, 1), (2, 1), (4, 1), (8, 1), (1, 2), (1, 4), (1, 8)]

#: The rows where the expert TENSOR split is on -- the half of the grid that needs a seam.
ETP_GRIDS = [(ep, tp) for ep, tp in GRIDS if ep == 1 and tp > 1]


def _incumbent(mlp, placement):
    """The sharder's answer: the plan, the pruning and the expert range on the meta Stack."""
    cfg = F.config(mlp)
    model = build_unified_model(cfg, reference_table())
    plan = P.shard_plan(cfg, placement)
    held = {n: s for n, s in plan.items() if s.ep_local}
    incumbent_shard._prune_unheld_experts(model, plan)
    P._localize_parameters(model, held)
    incumbent_shard._set_expert_ranges(model, placement)
    return model.blocks()[0].mlp


def _component(mlp, placement):
    """The component's answer, with parameter STORAGE still localized by the generic sharder."""
    moe = F.component(mlp)
    moe.apply_placement(placement, site=F.SITE, op_table=ImplementationTable(mode='reference'))
    plan = P.shard_plan(F.config(mlp), placement, table=dict(inventory(moe, prefix=F.SITE).tensors))
    P._localize_parameters(moe, {n[len(F.SITE) + 1 :]: s for n, s in plan.items()})
    return moe


def _shapes(module) -> dict[str, tuple[int, ...]]:
    return {n: tuple(p.shape) for n, p in module.named_parameters()}


@pytest.mark.parametrize(("ep", "tp"), [(ep, tp) for ep, tp in GRIDS if (ep, tp) not in ETP_GRIDS])
def test_the_expert_range_the_survivors_and_their_shapes_agree(ep, tp):
    """Every rank of the grid, on a mixture with no shared expert (the ETP seam is a separate case)."""
    mlp = F.spec(shared_intermediate=0)
    for ep_rank in range(ep):
        for rank in range(tp):
            placement = F.placement(tp, rank, ep=ep, ep_rank=ep_rank)
            left, right = _incumbent(mlp, placement), _component(mlp, placement)
            assert left.ep_range == right.ep_range, f"ep_range at ep={ep} rank={ep_rank}"
            assert list(left.experts._modules) == list(right.experts._modules)
            assert _shapes(left.experts) == _shapes(right.experts)
            assert _shapes(left.router) == _shapes(right.router)


@pytest.mark.parametrize(("ep", "tp"), GRIDS)
def test_the_shard_plan_is_the_same_over_the_inventory_and_over_the_vocabulary(ep, tp):
    """Local SHAPES stay the generic sharder's arithmetic: same plan from either declaration.

    Run on an UNPLACED component, so the comparison is against the full global vocabulary at every
    degree -- including the ETP rows, where the seam refusal below stops ``apply_placement`` before
    it could localize anything.
    """
    mlp = F.spec()
    cfg = F.config(mlp)
    rows = {t.name: t for t in moe_vocabulary(F.NS, mlp, F.HIDDEN)}
    inv = dict(inventory(F.component(mlp), prefix=F.SITE).tensors)
    for ep_rank in range(ep):
        for rank in range(tp):
            placement = F.placement(tp, rank, ep=ep, ep_rank=ep_rank)
            want = P.shard_plan(cfg, placement, table=rows)
            got = P.shard_plan(cfg, placement, table=inv)
            # The bias row is a buffer on the component, so it has no LocalSpec there; every other
            # row must match field for field, ordered.
            want = {n: s for n, s in want.items() if n in got}
            assert list(want) == list(got) and want == got, f"plan at ep={ep} tp={tp} rank={rank}"


def test_ep_one_holds_every_expert_and_records_no_range():
    """``ep_range is None`` means "all of them" on both sides -- not an empty range, not ``(0, E)``."""
    mlp = F.spec(shared_intermediate=0)
    placement = F.placement()
    left, right = _incumbent(mlp, placement), _component(mlp, placement)
    assert left.ep_range is right.ep_range is None
    assert list(right.experts._modules) == [str(i) for i in range(F.NUM_EXPERTS)]


def test_the_survivors_keep_their_global_ids_in_ascending_order():
    """The fold-order guard: expert 5 is named ``experts.5`` on the rank that owns it, not ``experts.1``."""
    mlp = F.spec(shared_intermediate=0)
    placement = F.placement(ep=4, ep_rank=2)  # 8 experts over 4 ranks -> this rank owns [4, 6)
    right = _component(mlp, placement)
    assert right.ep_range == (4, 6)
    assert list(right.experts._modules) == ["4", "5"]
    assert [n for n, _ in right.named_parameters() if "experts" in n][:3] == [
        "experts.4.gate",
        "experts.4.up",
        "experts.4.down",
    ]
    assert right.held_experts() == [right.experts._modules["4"], right.experts._modules["5"]]


@pytest.mark.parametrize(("ep", "tp"), ETP_GRIDS)
def test_both_tiers_refuse_a_reference_binding_that_exposes_no_expert_seam(ep, tp):
    """At ETP>1 the expert fc2's K is split, so a binding with no ``n_leaves`` seam would silently
    run the TP=1 reduction over a fraction of the contraction. Both tiers refuse, by the same name.

    The incumbent half calls ``make_expert_reduce`` rather than the whole ``sharded_op_table``,
    because the table-wide walk refuses at the stack's ``logprobs.log_softmax`` group seam first --
    a real refusal, but about another op, and this case is about the expert one.
    """
    mlp = F.spec(shared_intermediate=0)
    placement = F.placement(tp, 0, ep=ep)
    table = reference_table()
    with pytest.raises(P.ShardError, match="no keyword-only seam 'n_leaves'"):
        incumbent_table.make_expert_reduce(table["moe.expert_mlp"], P.expert_parallel(placement), int(placement.leaves))
    with pytest.raises(PlacementError, match="no keyword-only seam 'n_leaves'"):
        _component(mlp, placement)


@pytest.mark.parametrize(("ep", "tp"), ETP_GRIDS)
def test_both_tiers_refuse_a_shared_expert_that_cannot_take_its_fc2_tree(ep, tp):
    """The same refusal one stage earlier: with a shared expert present, its fc2 K is split too."""
    mlp = F.spec()
    placement = F.placement(tp, 0, ep=ep)
    table = reference_table()
    seam = {P.SEAM_ROW_PARALLEL: P.make_row_parallel(placement)}
    with pytest.raises(P.ShardError, match="no keyword-only seam 'row_parallel'"):
        incumbent_table._with_seam(table["moe.shared_expert"], "moe.shared_expert", **seam)
    with pytest.raises(PlacementError, match="no keyword-only seam 'row_parallel'"):
        _component(mlp, placement)


def test_apply_placement_refuses_re_entry():
    """The transform is applied ONCE. A second pass would prune an already-pruned expert set."""
    moe = F.component(F.spec(shared_intermediate=0))
    moe.apply_placement(F.placement(ep=2, ep_rank=1), site=F.SITE, op_table=ImplementationTable(mode='reference'))
    with pytest.raises(PlacementError, match="already ran"):
        moe.apply_placement(F.placement(ep=2, ep_rank=1), site=F.SITE, op_table=ImplementationTable(mode='reference'))
    assert list(moe.experts._modules) == ["4", "5", "6", "7"]


@pytest.mark.parametrize("ep", [3, 5, 16])
def test_both_tiers_refuse_an_expert_count_that_does_not_divide_ep(ep):
    mlp = F.spec(shared_intermediate=0)
    placement = F.placement(ep=ep)
    with pytest.raises(P.ShardError, match="do not divide over ep="):
        P.shard_plan(F.config(mlp), placement)
    with pytest.raises(PlacementError, match="do not divide over ep="):
        F.component(mlp).apply_placement(placement, site=F.SITE, op_table=ImplementationTable(mode='reference'))


def test_the_expert_range_function_agrees_with_the_incumbent_at_every_rank():
    """The nn tier restates the range arithmetic because ``nn -> runtimes`` is forbidden and the
    pure shard math does not live in ``schema/``. Pin the two copies together."""
    from isoexec.nn.moe import expert_range

    for ep in (1, 2, 4, 8):
        for ep_rank in range(ep):
            assert expert_range(F.NUM_EXPERTS, ep, ep_rank, site="x") == P.expert_range(F.NUM_EXPERTS, ep, ep_rank)
