"""PROOF (L0, CPU): ``shard_component`` plans, cuts and loads exactly what ``shard`` does.

``runtimes/parallel.py`` now carries the placement transform twice over -- once for a
``common.Stack`` and once for an ``isoexec.nn`` model -- and that is the shape a silent divergence
takes: the two paths agree on every geometry anyone tries by hand and disagree on the one a
production launcher picks. This file pins them against each other at the three places the transform
can differ and nowhere else, because everything they share they share as CODE
(:func:`~isoexec.runtimes.parallel.plan_tensors`, :func:`~isoexec.runtimes.parallel.load_weights`)
rather than as a second statement of the same rule.

WHAT IS COMPARED

1. THE PLAN, row for row, over a TP / EP / side matrix. ``LocalSpec`` is a frozen dataclass that
   carries the local shape, the source ranges, the units, the below-units policy and the expert
   ownership flag, so comparing the objects compares every decision the sharder made about a
   tensor. This is the decisive one: a plan is what says which bytes of a checkpoint are this
   rank's, and one wrong range produces a model that trains.
2. THE PIPELINE CUT. The logical names a stage holds, from either cut, at every stage of a 2- and
   a 3-stage split. A row that kept its position but not its INDEX would rename every tensor under
   it, and the loader would then charge those keys to a stage that does not hold them.
3. THE LOADED BYTES, end to end at tp=1, compared as integers. Both sides read the same HF-keyed
   tensors through their own folder's dialect -- the incumbent's from the ``ModelConfig``, the
   component's from the constructed tree -- so this is where a rename, a packing recipe or a value
   transform that drifted between the two vocabularies would show up.

The arch is pinned to the reference by this folder's ``conftest.py`` (the filename matches its
``NN_REFERENCE_PARITY`` glob): the tiny geometry has no sm90 kernel at width 32, and the subject
here is the SHARDER, which resolves nothing through either arm's kernels.
"""

from __future__ import annotations
from isoexec.ops.table import OpTable as ImplementationTable

import pytest
import torch

from isoexec.tests.incumbent import build_unified_model
from isoexec.schema import sub_tensor_table, torch_dtype
from isoexec.models.qwen3_5_35b_a3b import weights as incumbent_weights
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.models.qwen3_5_35b_a3b.config import import_hf as incumbent_import
from isoexec.models.qwen3_5_35b_a3b import Model
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf
from isoexec.nn import MoE, inventory, is_unexecuted_subtree, resolved_ops, verify_placed
from isoexec.nn import place as nn_place
from isoexec.tests.incumbent.bindings import reference_table
from isoexec.runtimes import parallel as P
from isoexec.schema import Axis, Placement
from isoexec.tests.incumbent import shard as incumbent_shard

#: A handle sentinel. These cases never run a collective; a placement only has to CARRY a group.
GROUP = object()


def placement(*, tp: int = 1, rank: int = 0, ep: int = 1, ep_rank: int = 0, side: str = "trainer") -> Placement:
    """``Placement.__post_init__`` owns the grid rule: at EP=1 the expert-TENSOR axis IS the TP
    axis, at EP>1 it is 1 (the 2-D grid a Placement carries no handle for). Stated by construction
    here so a case can name the two degrees it cares about and nothing else."""
    one = Axis(1, 0, None)
    tp_axis = Axis(tp, rank, GROUP if tp > 1 else None)
    return Placement(
        tp=tp_axis,
        ep=Axis(ep, ep_rank, GROUP if ep > 1 else None),
        dp=one,
        pp=one,
        etp=tp_axis if ep == 1 else one,
        cp=one,
        side=side,
        leaves=8,
    )


@pytest.fixture(scope="module")
def cfg():
    """The incumbent ``ModelConfig`` of the tiny synthetic MoE checkpoint."""
    return incumbent_import(TINY_MOE_HF)


@pytest.fixture(scope="module")
def family_cfg():
    """The SAME checkpoint through the component tier's own importer."""
    return import_hf(TINY_MOE_HF)


def _hf_weights(cfg, *, seed: int) -> dict:
    """An HF-keyed state dict for this checkpoint: every rename target, packed as the recipes pack it."""
    dmap = incumbent_weights.hf_dialect_map(cfg)
    table = sub_tensor_table(cfg)
    gen = torch.Generator().manual_seed(seed)
    recipes = {r.physical: r for r in dmap.recipes}
    out: dict[str, torch.Tensor] = {}
    for name, hf_key in dmap.renames:
        if name not in recipes:
            row = table[name]
            out[hf_key] = (torch.randn(row.shape, generator=gen) * 0.05).to(torch_dtype(row.dtype))
            continue
        recipe = recipes[name]
        parts = [(torch.randn(table[m].shape, generator=gen) * 0.05).to(torch_dtype(table[m].dtype))
                 for m in recipe.members]
        if name.endswith(("gate_up_packed", "down_packed")):
            experts = len(recipe.members) // (2 if name.endswith("gate_up_packed") else 1)
            out[hf_key] = torch.cat(parts, 0).reshape(experts, -1, parts[0].shape[-1])
        elif recipe.interleave == "gqa_grouped":
            groups = next(m.num_q_heads for m, _ in cfg.layers if hasattr(m, "num_q_heads"))
            out[hf_key] = torch.cat(
                [p.reshape(groups, -1, p.shape[-1]) for p in parts], 1
            ).reshape(-1, parts[0].shape[-1])
        else:
            out[hf_key] = torch.cat(parts, 0)
    return out


def bits(t: torch.Tensor) -> torch.Tensor:
    """The integer view of a tensor's bit pattern -- ``allclose`` cannot see a signed zero or a NaN."""
    view = {torch.bfloat16: torch.int16, torch.float16: torch.int16,
            torch.float32: torch.int32, torch.int64: torch.int64}[t.dtype]
    return t.detach().contiguous().view(view)


# ---- 1. the plan --------------------------------------------------------------------------------


PLACEMENTS = [
    ("tp1", dict()),
    ("tp2r0", dict(tp=2, rank=0)),
    ("tp2r1", dict(tp=2, rank=1)),
    ("tp4r3", dict(tp=4, rank=3)),
    ("tp4r0", dict(tp=4, rank=0)),
    ("ep2r0", dict(ep=2, ep_rank=0)),
    ("ep2r1", dict(ep=2, ep_rank=1)),
    ("ep4r2", dict(ep=4, ep_rank=2)),
    ("tp2ep2", dict(tp=2, rank=1, ep=2, ep_rank=1)),
    ("engine_tp4", dict(tp=4, rank=1, side="engine")),
]


@pytest.mark.parametrize("label,kw", PLACEMENTS, ids=[p[0] for p in PLACEMENTS])
def test_the_two_plans_are_the_same_plan(cfg, family_cfg, label, kw):
    """Every ``LocalSpec``, compared as an object: shape, ranges, units, policy, expert ownership."""
    place = placement(**kw)
    incumbent = P.shard_plan(cfg, place)
    component = P.component_shard_plan(Model(family_cfg), place)
    assert set(incumbent) == set(component), (
        f"{label}: planned tensors differ: "
        f"only incumbent {sorted(set(incumbent) - set(component))[:4]}, "
        f"only component {sorted(set(component) - set(incumbent))[:4]}"
    )
    differing = [n for n in incumbent if incumbent[n] != component[n]]
    assert not differing, (
        f"{label}: {len(differing)} tensor(s) planned differently, e.g. "
        + "; ".join(f"{n}: {incumbent[n]} vs {component[n]}" for n in differing[:2])
    )


def test_the_row_facts_the_plan_consults_agree(cfg, family_cfg):
    """The two inputs :func:`plan_tensors` takes, read the two ways, before any arithmetic uses them."""
    model = Model(family_cfg)
    assert P.row_kinds_of(cfg) == P.component_row_kinds(model)
    assert P.expert_counts_of(cfg) == P.component_expert_counts(model)
    assert set(P.component_rows(model)) == set(P.row_kinds_of(cfg))


def test_the_comparison_is_not_vacuous(cfg, family_cfg):
    """A guard on the proof: the matrix really does move shapes, split below units and drop experts."""
    whole = P.shard_plan(cfg, placement())
    split = P.shard_plan(cfg, placement(tp=4, rank=3))
    assert any(whole[n].local_shape != split[n].local_shape for n in whole), "tp=4 changed no local shape"
    assert any(s.policy is not None for s in split.values()), "no tensor was planned below its units at tp=4"
    sharded_experts = P.shard_plan(cfg, placement(ep=4, ep_rank=2))
    not_held = [n for n, s in sharded_experts.items() if not s.ep_local]
    assert not_held, "ep=4 left every expert on this rank"


# ---- 2. the pipeline cut ------------------------------------------------------------------------


@pytest.mark.parametrize("stages", [2, 4])
def test_the_pipeline_cut_keeps_the_same_names(cfg, family_cfg, stages):
    rows = len(Model(family_cfg).lm.layers)
    assert rows % stages == 0, "the tiny checkpoint's rows must divide the stage count for this case"
    per = rows // stages
    for s in range(stages):
        span = P.StageRows(range(s * per, (s + 1) * per), s == 0, s == stages - 1)
        incumbent = build_unified_model(cfg, reference_table())
        incumbent_shard.slice_stage(incumbent, span)
        component = Model(family_cfg)
        P.slice_component_stage(component, span)
        left = {n for n, _ in incumbent.named_parameters()}
        right = set(inventory(component).tensors)
        assert left == right, (
            f"stage {s}/{stages}: only incumbent {sorted(left - right)[:4]}, "
            f"only component {sorted(right - left)[:4]}"
        )
        assert left == P.stage_names(cfg, span), f"stage {s}/{stages}: the cut and stage_names disagree"


# ---- 3. the loaded bytes ------------------------------------------------------------------------


def test_the_two_transforms_load_the_same_bytes(cfg, family_cfg):
    """End to end at tp=1: plan, place, allocate, load -- then every parameter compared as integers."""
    weights = _hf_weights(cfg, seed=4)
    place = placement()

    incumbent = incumbent_shard.shard(build_unified_model(cfg, reference_table()), place, device="cpu", weights=weights)
    component = P.shard_component(Model(family_cfg), place, device="cpu", weights=weights, op_table=ImplementationTable(mode='reference'))

    left, right = dict(incumbent.named_parameters()), dict(component.named_parameters())
    assert set(left) == set(right), f"parameter names differ: {sorted(set(left) ^ set(right))[:8]}"
    assert left, "the tiny checkpoint produced no parameters"
    differing = [n for n in left if not torch.equal(bits(left[n]), bits(right[n]))]
    assert not differing, f"{len(differing)}/{len(left)} parameter(s) loaded differently: {differing[:5]}"

    for key in ("loaded", "ep_filtered", "value_transforms", "dialect", "unloaded_mtp_zero_filled"):
        assert incumbent.shard_report[key] == component.shard_report[key], key
    assert component.shard_report["value_transforms"], "the gated GDN out-norm transform did not run"


def test_both_transforms_attach_the_expert_packing_hook(cfg, family_cfg):
    """``moe.attach`` must take on BOTH paths: the fallback is bit-exact, so a miss is silent."""
    place = placement()
    incumbent = incumbent_shard.shard(build_unified_model(cfg, reference_table()), place, device="cpu", weights=None)
    component = P.shard_component(Model(family_cfg), place, device="cpu", weights=None, op_table=ImplementationTable(mode='reference'))
    layers = incumbent.shard_report["packed_expert_layers"]
    assert layers > 0, "the tiny MoE must have mixture layers for this to test anything"
    assert component.shard_report["packed_expert_layers"] == layers


def test_the_component_transform_runs_once(family_cfg):
    """A second placement would re-derive geometry that was already halved. Refused, not repeated."""
    model = P.shard_component(Model(family_cfg), placement(), device="cpu", weights=None, op_table=ImplementationTable(mode='reference'))
    with pytest.raises(P.ShardError, match="already sharded"):
        P.shard_component(model, placement(), device="cpu", weights=None, op_table=ImplementationTable(mode='reference'))


# ---- 4. the placed tree -------------------------------------------------------------------------
#
# The plan says which tensors are this rank's. The PLACED TREE is which tensors this rank has. At
# EP>1 those are two independent derivations of one fact -- ``plan_tensors`` divides the global
# expert count by the plan's own ``expert_range``, ``nn.MoE.narrow_held`` divides it by the
# component tier's -- and ``shard_component`` refuses the build when they disagree.
#
# Section 1 compares PLANS and section 3 compares BYTES at EP=1, so nothing above this line has ever
# compared the two at a degree where they can differ. They did differ: ``nn.place`` resolves no ops
# inside a subtree whose root declares itself UNEXECUTED (Qwen3.5's ``mtp.{d}`` row), and the prune
# used to ride along on that walk, so the MTP row kept all E experts while the plan charged this
# rank ``[lo, hi)`` of them, and no component-tier model with an MTP row could be built at any EP>1.
#
# These cases stop one line SHORT of ``shard_component`` on purpose. It refuses EP>1 on CPU before
# the set check, at ``validate_component_placement``: the reference ``moe.combine`` resolves to
# ``ref.k_order_combine``, which is outside twin class ``moe.combine.korder_fp32``, so an end-to-end
# CPU case can never reach the comparison these make. The two objects are exactly the two it
# compares, taken the way it takes them.


#: EP alone, and not the TPxEP corner section 1 plans: placement is what these cases RUN, and the
#: reference ``moe.shared_expert`` exposes no ``row_parallel`` seam, so ``apply_placement`` refuses
#: TP>1 on this arm before any expert is narrowed (the sibling ``test_nn_moe_placement_parity_cpu``
#: says the same of its own ETP rows). The narrowing divides by EP and by nothing else, so the TP
#: degree is not a degree of freedom this invariant has.
EP_PLACEMENTS = [
    ("ep2r0", dict(ep=2, ep_rank=0)),
    ("ep2r1", dict(ep=2, ep_rank=1)),
    ("ep4r0", dict(ep=4, ep_rank=0)),
    ("ep4r3", dict(ep=4, ep_rank=3)),
    ("ep8r3", dict(ep=8, ep_rank=3)),
    ("ep8r7", dict(ep=8, ep_rank=7)),
]


def _placed_at(family_cfg, place_):
    """A component model, its plan, and its tree placed -- in ``shard_component``'s own order."""
    model = Model(family_cfg)
    plan = P.component_shard_plan(model, place_, dict(inventory(model).tensors))
    nn_place(model, place_, op_table=ImplementationTable(mode='reference'))
    return model, plan


def _unexecuted_roots(model) -> list[str]:
    return [path for path, m in model.named_modules() if is_unexecuted_subtree(m)]


@pytest.mark.parametrize("label,kw", EP_PLACEMENTS, ids=[p[0] for p in EP_PLACEMENTS])
def test_the_placed_tree_holds_exactly_what_the_plan_charges_it(family_cfg, label, kw):
    """The invariant ``shard_component`` refuses on, at the degrees it can be broken at.

    One ``LocalSpec`` per logical tensor this rank holds, and one parameter on the tree for each --
    no more, because a tensor the plan never charged is bytes nobody loads and nobody syncs, and no
    fewer, because a tensor the plan charged and the tree lacks is a checkpoint key nothing claims.
    """
    place_ = placement(**kw)
    model, plan = _placed_at(family_cfg, place_)
    held = {name for name, spec in plan.items() if spec.ep_local}
    have = {name for name, _ in model.named_parameters()}
    assert have == held, (
        f"{label}: in the plan but not on the tree: {sorted(held - have)[:4]}; "
        f"on the tree but not in the plan: {sorted(have - held)[:4]}"
    )


@pytest.mark.parametrize("label,kw", EP_PLACEMENTS, ids=[p[0] for p in EP_PLACEMENTS])
def test_the_two_transforms_hold_the_same_experts(cfg, family_cfg, label, kw):
    """The same statement across the two tiers: ``shard``'s plan-driven prune over a ``Stack``
    (``_prune_unheld_experts``, which walks ``blocks()`` -- decoder rows and MTP rows alike) against
    the component tier's placed tree. The incumbent is qualified at EP=8 in production, so this is
    the comparison that says the port kept what it replaced."""
    place_ = placement(**kw)
    incumbent = build_unified_model(cfg, reference_table())
    incumbent_shard._prune_unheld_experts(incumbent, P.shard_plan(cfg, place_))
    component, _ = _placed_at(family_cfg, place_)
    left = {n for n, _ in incumbent.named_parameters()}
    right = {n for n, _ in component.named_parameters()}
    assert left == right, (
        f"{label}: only incumbent {sorted(left - right)[:4]}, only component {sorted(right - left)[:4]}"
    )


@pytest.mark.parametrize("label,kw", EP_PLACEMENTS, ids=[p[0] for p in EP_PLACEMENTS])
def test_an_unexecuted_mixture_is_narrowed_and_still_unplaced(family_cfg, label, kw):
    """The mechanism, stated so that a fix which merely PLACED the MTP row would fail here.

    Narrowing is a hold act: it gives the row this rank's ``ep_range`` and this rank's experts. It
    is not a placement: the component keeps no site, resolves no op and appears in no report, which
    is what keeps an engine and a trainer from reporting a per-site difference at a row neither of
    them runs (``nn/unexecuted.py``)."""
    place_ = placement(**kw)
    model, _ = _placed_at(family_cfg, place_)
    roots = _unexecuted_roots(model)
    inside = [
        (path, m)
        for path, m in model.named_modules()
        if isinstance(m, MoE) and any(path == r or path.startswith(f"{r}.") for r in roots)
    ]
    assert inside, f"{label}: no mixture under an unexecuted root -- the case would prove nothing"
    for path, moe in inside:
        lo, hi = P.expert_range(moe.num_experts, place_.ep.size, place_.ep.rank)
        assert moe.ep_range == (lo, hi), f"{label}: {path} kept ep_range={moe.ep_range}, expected {(lo, hi)}"
        keys = sorted(int(k) for k in moe.experts._modules)
        assert keys == list(range(lo, hi)), (
            f"{label}: {path} holds experts {keys[:6]}, expected {list(range(lo, hi))[:6]}"
        )
        assert moe.site is None and not moe.placed, f"{label}: {path} was PLACED; narrowing must resolve nothing"
    placed_sites = set(resolved_ops(model)) | set(verify_placed(model))
    assert not [s for s in placed_sites for r in roots if s == r or s.startswith(f"{r}.")], (
        f"{label}: an unexecuted subtree reached the execution reports"
    )


def test_ep_one_narrows_nothing(family_cfg):
    """The guard on every case above: at EP=1 the placed tree is the whole model, MTP row included,
    so nothing here can be satisfied by a narrowing that simply removed the row."""
    model, plan = _placed_at(family_cfg, placement())
    have = {name for name, _ in model.named_parameters()}
    assert have == set(plan), "at EP=1 every planned tensor is this rank's"
    for path, moe in ((p, m) for p, m in model.named_modules() if isinstance(m, MoE)):
        assert moe.ep_range is None, f"{path}: EP=1 means all of them"
        assert len(moe.experts._modules) == moe.num_experts, f"{path}: EP=1 dropped an expert"


def test_the_ep_cases_are_not_vacuous(family_cfg):
    """This checkpoint really does carry a mixture inside an unexecuted subtree, and EP really does
    take experts off it. Without both, every case in this section passes on an empty set."""
    model = Model(family_cfg)
    roots = _unexecuted_roots(model)
    assert roots, "the tiny checkpoint has no unexecuted subtree (no MTP row): section 4 proves nothing"
    under = [
        p for p, m in model.named_modules()
        if isinstance(m, MoE) and any(p == r or p.startswith(f"{r}.") for r in roots)
    ]
    assert under, f"no mixture under {roots}: section 4 proves nothing"
    whole, _ = _placed_at(family_cfg, placement())
    cut, _ = _placed_at(family_cfg, placement(ep=2, ep_rank=0))
    dropped = {n for n, _ in whole.named_parameters()} - {n for n, _ in cut.named_parameters()}
    assert any(n.startswith(f"{roots[0]}.") for n in dropped), (
        f"EP=2 took no tensor off {roots[0]}: the regression these cases pin cannot be expressed"
    )
