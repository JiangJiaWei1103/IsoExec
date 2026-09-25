"""The placed tree and an ``OpTable`` state the same composition -- and where they legitimately do not.

THE INVARIANT, stated carefully, because the naive form does not hold and the reasons are the
interesting part.

It is NOT "the tree folds equal to ``reference_table()``". Two things stop that being true, and
neither is a defect:

* ``execution_view(reference_table(), registry)`` refuses outright. ``records_from_table`` tags every
  record :data:`~isoexec.checks.execution.TABLE_PROVIDER`, and the reference table's ``ref.*`` impl
  ids are declared by no ``ops/*/spec.py``, so each one fails ``_spec``. The undeclared-impl
  admission is keyed on the PROVIDER, and a table does not carry one; only the caller that assembled
  it knows, which is why :func:`~isoexec.checks.execution.records_from_table` takes ``provider=`` and
  why this file passes ``REFERENCE_PROVIDER`` when it folds the table it built.
* an admitted record with no declaration behind it has no declared-key filter, so it carries the
  caller's OWN arguments -- the norms' ``eps``, ``row_parallel``'s ``tp``, the rope's ``theta``.
  A table has no site and therefore no constructor to have received them from, and its ``pins`` say
  only what the composition itself states. So the two sides legitimately differ in ``inputs`` KEYS.

So the invariant is: *the tree's records, folded per op, state the same composition as an
``OpTable`` that states it* -- the same op ids, the same twin class for every one of them, the same
value for every input both sides hold -- *and the only difference is that the tree's records carry
caller arguments the table has nowhere to put*. That last part is asserted as an exact SET
(:data:`TREE_ONLY_INPUTS`), key by key, never as a tolerance: a difference nobody enumerated is a
difference nobody noticed.

The table is built here, explicitly, rather than fetched from ``ops/reference.py``. A proof whose
expected value is computed by the thing it is checking proves that the thing agrees with itself.

Structured for a GPU variant: :func:`assert_states_the_same_composition` takes the model, the table
and the tree-only set, so an accelerator case supplies its own composition (real kernel impl ids,
their own twin classes) and its own caller-argument set and calls the same function.
"""

from __future__ import annotations

import dataclasses

import pytest

from isoexec.checks import Refusal
from isoexec.checks.execution import (
    REFERENCE_PROVIDER,
    SubstitutedImpl,
    UnfilledSlot,
    UnregisteredImpl,
    execution_view,
    records_from_table,
    records_from_tree,
)
from isoexec.core.bindings import OpBinding, OpTable
from isoexec.core.registry_build import build_registry
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.models.qwen3_5_35b_experimental import Model, import_hf
from isoexec.nn import place, resolved_ops
from isoexec.schema import Axis, Placement

#: The leaf plan ``ops/reference.py`` states, so the fixed reduction tree the row-parallel seams
#: build is the one the plain-torch composition was written for.
LEAVES, LEAF_DTYPE = 8, "bf16"


def _uncalled(*args, **kwargs):
    """The callable of every binding below. A composition is a STATEMENT about which impl serves
    which op; this file folds that statement and runs no arithmetic, so a binding that was called
    would mean the test had started doing something else."""
    raise AssertionError("the invariant folds a composition; it never calls one")


def placement(*, tp: int = 1, side: str = "trainer") -> Placement:
    one = Axis(1, 0, None)
    axis = Axis(tp, 0, object() if tp > 1 else None)
    return Placement(
        tp=axis, ep=one, dp=one, pp=one, etp=axis if tp > 1 else one, cp=one, side=side, leaves=LEAVES
    )


def placed_model(*, tp: int = 1, side: str = "trainer") -> Model:
    """The Qwen3.5-35B experimental model on meta, placed by ``nn.place`` and nothing else.

    On meta because a composition is a statement about resolutions, not about bytes: ``place`` is the
    walk that resolves every component's slots, and it needs no storage to do it.
    """
    model = Model(import_hf(TINY_MOE_HF), device="meta")
    place(model, placement(tp=tp, side=side))
    return model


#: ``{op id: (impl id, owns, pins)}`` -- the plain-torch composition this model runs on a
#: non-accelerator host, written out rather than read off ``ops/reference.py``.
#:
#: ``gdn.core`` OWNS the l2 norm and the gating because the recurrent core computes both in-kernel,
#: which is the same statement the placed tree's core stage makes with ``fn.owns``. The only pins are
#: the ones a table can hold: each norm's convention, and the row-parallel leaf plan.
COMPOSITION: dict[str, tuple[str, dict[str, str], dict[str, object]]] = {
    "attention.core.gqa": ("ref.attention", {}, {}),
    "attention.gate": ("ref.sigmoid_gate", {}, {}),
    "collectives.row_parallel": ("ref.leaf_tree", {}, {"leaves": LEAVES, "leaf_dtype": LEAF_DTYPE}),
    "conv.short": ("ref.conv_silu", {}, {}),
    "embed.lookup": ("ref.embedding", {}, {}),
    "gdn.core": (
        "ref.gdn_recurrent",
        {"gdn.l2norm": "ref.gdn_recurrent", "gdn.gating": "ref.gdn_recurrent"},
        {},
    ),
    "logprobs.head": ("ref.head_bf16", {}, {}),
    "logprobs.lm_head_slice": ("ref.identity", {}, {}),
    "logprobs.log_softmax": ("ref.log_softmax", {}, {}),
    "mm": ("ref.mm", {}, {}),
    "moe.combine": ("ref.k_order_combine", {}, {}),
    "moe.expert_mlp": ("ref.experts", {}, {}),
    "moe.route_mechanics": ("ref.stable_topk_softmax", {}, {}),
    "moe.route_score": ("ref.router_gemm_fp32", {}, {}),
    "moe.shared_expert": ("ref.shared", {}, {}),
    "norms.gated_out": ("ref.gated_rms_zero_centered", {}, {"convention": "gated_rms_zero_centered"}),
    "norms.qk": ("ref.qk_zero_centered", {}, {"convention": "rms_zero_centered"}),
    "norms.rms.final": ("ref.rms_zero_centered", {}, {"convention": "rms_zero_centered"}),
    "norms.rms.pre_attn": ("ref.rms_zero_centered", {}, {"convention": "rms_zero_centered"}),
    "norms.rms.pre_mlp": ("ref.rms_zero_centered", {}, {"convention": "rms_zero_centered"}),
    "residual.add.attn": ("ref.add", {}, {}),
    "residual.add.mlp": ("ref.add", {}, {}),
    "rope.apply": ("ref.rope", {}, {}),
}

#: ``{op id: the input keys the TREE's record holds and the table's does not}`` -- the whole of the
#: legitimate difference, enumerated.
#:
#: Every one is a CONSTRUCTOR argument of the component that resolved the op: the norms' ``eps``, the
#: attention core's ``scale`` and ``head_dim``, the rope's ``style`` / ``rotary_dim`` / ``theta``, the
#: router's ``routing`` / ``top_k`` / ``routed_scale``, the ``tp`` degree the placement handed the
#: component. A table states one composition for a whole model and has no site to have received any
#: of them at, so its ``pins`` cannot hold them; the impls here are undeclared references, so there is
#: no declared-key filter to drop them either, and they ride into the record.
#:
#: They are a difference in KEYS and never in VALUES: the assertion below refuses a key both sides
#: hold with different values, and refuses a key the TABLE holds that the tree does not -- that one
#: would be the composition claiming a decision the model never made.
TREE_ONLY_INPUTS: dict[str, tuple[str, ...]] = {
    "attention.core.gqa": ("head_dim", "scale"),
    "attention.gate": ("gate",),
    "collectives.row_parallel": ("tp",),
    "embed.lookup": ("tp",),
    "logprobs.head": ("boundary_out_dtype", "tp"),
    "moe.combine": ("top_k",),
    "moe.expert_mlp": ("act", "leaf_dtype", "leaves"),
    "moe.route_mechanics": ("routed_scale", "routing", "top_k"),
    "moe.route_score": ("routing",),
    "moe.shared_expert": ("gated",),
    "norms.gated_out": ("eps",),
    "norms.qk": ("eps",),
    "norms.rms.final": ("eps",),
    "norms.rms.pre_attn": ("eps",),
    "norms.rms.pre_mlp": ("eps",),
    "rope.apply": ("rotary_dim", "style", "theta"),
}


def composition_table(composition=COMPOSITION) -> OpTable:
    """``composition`` as the ``OpTable`` a host would assemble to state it."""
    return OpTable(
        {
            op: OpBinding(_uncalled, impl, owns=dict(owns), pins=dict(pins))
            for op, (impl, owns, pins) in composition.items()
        }
    )


def assert_states_the_same_composition(model, table: OpTable, *, tree_only, registry=None, provider=None) -> dict:
    """The invariant. Returns ``{op: the tree-only keys}``, so a caller can print what it proved.

    ``provider`` is a statement about the table the CALLER handed in, and it defaults to
    ``REFERENCE_PROVIDER`` because the table this file builds is one: every impl in it is
    ``ops/reference.py``'s plain-torch statement of its op, which is exactly the class of impl
    the fold admits with no declaration behind it. Without it the table refuses before the
    comparison starts, which is the first thing the naive form of this test hits.

    An ACCELERATOR arm hands in a table of declared kernels and passes ``TABLE_PROVIDER`` instead --
    it needs no admission, because every impl in it has a declaration -- and saying so is not
    cosmetic: the admission is keyed on the provider, so a caller that left the default in place
    would be claiming a table of real kernels was a reference, and any undeclared id in it would be
    admitted silently rather than refused.
    """
    registry = registry or build_registry()
    tree = execution_view(records_from_tree(model), registry)
    stated = execution_view(records_from_table(table, provider=provider or REFERENCE_PROVIDER), registry)

    # Every assertion below is over a SET DIFFERENCE, and every one of them holds when both sides
    # are empty. A tree that resolved nothing, a table restricted down to nothing, a fold that
    # returned `{}` because it refused every record quietly -- each would walk through the whole
    # invariant and report success. So the subject is asserted to exist before it is compared.
    assert tree, "the placed tree folded to no ops at all; there is nothing here to prove equal"
    assert stated, "the table folded to no ops at all; there is nothing here to prove equal"

    assert set(tree) == set(stated), (
        f"the tree and the table do not run the same ops: tree only {sorted(set(tree) - set(stated))}, "
        f"table only {sorted(set(stated) - set(tree))}"
    )
    assert {op: e["twin_class"] for op, e in tree.items()} == {op: e["twin_class"] for op, e in stated.items()}

    extra: dict[str, tuple[str, ...]] = {}
    for op in sorted(tree):
        held, says = tree[op]["inputs"], stated[op]["inputs"]
        table_only = sorted(set(says) - set(held))
        assert not table_only, f"{op}: the table states inputs the tree does not hold: {table_only}"
        differing = sorted(k for k in set(says) & set(held) if says[k] != held[k])
        assert not differing, f"{op}: the two sides disagree about {differing} ({says} vs {held})"
        if set(held) - set(says):
            extra[op] = tuple(sorted(set(held) - set(says)))
    assert extra == dict(tree_only), (
        f"the legitimate difference is not the set this proof states:\n  proved: {extra}\n  stated: {dict(tree_only)}"
    )
    return extra


def test_the_tree_and_the_table_state_the_same_composition():
    """The whole claim, on the Qwen3.5-35B experimental model, TP=1 trainer, on a CPU host."""
    model = placed_model()
    extra = assert_states_the_same_composition(model, composition_table(), tree_only=TREE_ONLY_INPUTS)
    # ...and the difference is only ever an ADDITION on the tree's side, never a contradiction.
    assert set(extra) < set(COMPOSITION)
    # The evidence this proof produces, written to pytest's captured stream: ``-s`` (or a failure)
    # shows the claim and its one exception together, and an ordinary run stays quiet.
    print(f"\n  {len(COMPOSITION)} ops, same twin class on both sides, no differing input value.")
    print("  tree-only input keys (caller arguments a table has no site to have received):")
    for op, keys in sorted(extra.items()):
        print(f"    {op:26s} +{list(keys)}")


def test_the_tree_says_where_and_the_table_cannot():
    """The half of the diagnosis that motivates the tree adapter at all."""
    from isoexec.checks.execution import per_site_digests

    registry = build_registry()
    sites = per_site_digests(records_from_tree(placed_model()), registry)
    stated = records_from_table(composition_table(), provider=REFERENCE_PROVIDER)
    assert set(per_site_digests(stated, registry)) == {"*"}
    assert len(sites) == len(resolved_ops(placed_model())) == 23
    assert "lm.layers.0.mixer" in sites and "lm.head" in sites
    # The three GDN rows are one composition and the softmax row is another, and it SHOWS.
    assert sites["lm.layers.0.mixer"] == sites["lm.layers.1.mixer"] != sites["lm.layers.3.mixer"]


def test_the_seam_a_placement_does_not_need_is_recorded_and_stays_out_of_the_digest():
    """``impl="none"`` is a statement, not an absence -- and the scope rule is what makes the
    qualified trainer/engine pair equal, not a collision between "moved nothing" and "moved bytes"."""
    from isoexec.checks.execution import NO_MOVEMENT, PLACEMENT_SCOPED

    records = records_from_tree(placed_model())
    identities = {r.op for r in records if r.impl == NO_MOVEMENT}
    assert identities == {
        "collectives.tp_copy",
        "collectives.all_gather",
        "collectives.sp_gather",
        "collectives.sp_scatter",
        # The context-parallel seam is recorded at cp=1 for exactly the reason this case is about:
        # this tree is placed WITHOUT context parallelism, and "no gather here" is a statement a
        # peer can read where an absent entry is not (``nn/_seams.py::cp_attention``).
        "collectives.cp_gather",
    }
    assert identities <= PLACEMENT_SCOPED
    # Every one of them is OUT of the view, so the trainer this rank is and the engine it will be
    # compared against agree about the arithmetic whatever movement either of them performs.
    view = execution_view(records, build_registry())
    # `identities` is pinned above; the OTHER operand is not, and an empty view would make the
    # intersection empty for the wrong reason.
    assert view, "the records folded to no ops; 'these are out of the view' would be vacuous"
    assert not identities & set(view)


def test_the_impl_id_none_is_the_same_string_the_nn_tier_records():
    """``checks/`` restates the constant rather than importing ``nn`` (see the module docstring of
    ``checks/execution.py``), so the two spellings are pinned against each other here."""
    from isoexec.checks import execution
    from isoexec.nn import _seams, _slots

    assert execution.NO_MOVEMENT == _seams.NO_MOVEMENT
    assert execution.COLLECTIVES_PROVIDER == _seams.PROVIDER
    assert execution.TEST_PROVIDER == _slots.TEST_PROVIDER
    # And the verb that says a slot is settled: every deliberately-empty slot of the shipped model
    # spells it this way, which is what lets the adapter tell "nothing fills this" from "you do".
    from isoexec.nn import verify_placed

    verbs = [v for slots in verify_placed(placed_model()).values() for v in slots.values()]
    assert verbs and all(v.startswith(execution.SETTLED_SLOT) for v in verbs)


# -- what the fold must refuse --------------------------------------------------------------------


def _site(model, path: str):
    """The component at ``path``, addressed the way a refusal names it."""
    return model.get_submodule(path)


def test_an_owned_impl_the_registry_lacks_refuses_and_names_the_site():
    """One site's stage claims to compute an op with an impl nothing declares."""
    model = placed_model()
    mixer = _site(model, "lm.layers.0.mixer")
    core = mixer.slots.resolved()["core"]
    # A GDN package whose fused core claims to compute an l2 norm the registry never saw. The
    # provider must be a KERNEL package, not ``ops.reference``: an undeclared id from the
    # reference provider is admitted by design (a plain-torch statement is a class of one and can
    # never compare equal to a kernel), so the control has to be the case that admission excludes.
    core.fn.owns = {
        "gdn.core": "native_fused_sigmoid",
        "gdn.gating": "native_fused_sigmoid",
        "gdn.l2norm": "no_such_l2",
    }
    mixer.slots.core = dataclasses.replace(core, impl="native_fused_sigmoid", provider="ops.gdn_sm90")
    with pytest.raises(UnregisteredImpl) as exc:
        execution_view(records_from_tree(model), build_registry())
    assert "lm.layers.0.mixer" in str(exc.value) and "no_such_l2" in str(exc.value)


def test_two_sites_folding_to_different_records_for_one_op_refuse():
    """A whole-model view is one entry per op, so two sites that disagree have none to state."""
    model = placed_model()
    norm = _site(model, "lm.layers.3.pre_attn_norm")
    resolved = norm.slots.resolved()["norm"]
    norm.slots.norm = dataclasses.replace(resolved, inputs={**resolved.inputs, "eps": 1e-05})
    with pytest.raises(Refusal) as exc:
        execution_view(records_from_tree(model), build_registry())
    assert "folds to different records" in str(exc.value)
    # Both ends are named: where the op was first stated, and the site that disagrees with it.
    assert "lm.layers.0.pre_attn_norm" in str(exc.value) and "lm.layers.3.pre_attn_norm" in str(exc.value)


def test_a_test_provider_record_anywhere_refuses():
    """``OpSlots`` stamps ``provider="test"`` on a slot filled with a bare callable. A substitution
    is visible for exactly this reason, and here the visibility becomes the refusal."""
    model = placed_model()
    _site(model, "lm.layers.3.mixer").slots.core = lambda *a, **k: None
    with pytest.raises(SubstitutedImpl) as exc:
        execution_view(records_from_tree(model), build_registry())
    assert "lm.layers.3.mixer" in str(exc.value) and "'test'" in str(exc.value)


def test_a_slot_still_waiting_on_attach_core_refuses_at_fold_time():
    """An engine model is not a composition until its adapter has attached the cache-bearing cores.

    Folding one would digest a peer that cannot call half of what its record claims -- and ``place``
    deliberately does NOT check for unfilled slots, because on an engine they are normal right up
    until the adapter runs. This is the later moment where they stop being normal.
    """
    from isoexec.nn import verify_placed

    model = placed_model(side="engine")
    waiting = verify_placed(model)
    # Both cache-bearing slots of a GDN row, and the softmax row's core, wait on the same verb.
    assert waiting["lm.layers.0.mixer"]["core"].startswith("the engine adapter calls attach_core")
    assert waiting["lm.layers.3.mixer"]["core"].startswith("the engine adapter calls attach_core")
    with pytest.raises(UnfilledSlot) as exc:
        records_from_tree(model)
    message = str(exc.value)
    assert "attach_core" in message and "lm.layers.0.mixer." in message


def test_a_settled_slot_is_not_a_refusal():
    """The other side of the same rule: a verb that says nothing fills the slot is a STATEMENT, and
    the site simply runs one op fewer. At TP=1 the shared expert's fc2 K-reduction is that case."""
    from isoexec.nn import verify_placed

    model = placed_model()
    waiting = {s: v for s, v in verify_placed(model).items() if v}
    assert {slot for slots in waiting.values() for slot in slots} == {"shared_row_parallel"}
    assert records_from_tree(model)  # no refusal


# -- the two sequence-parallel seam op ids ---------------------------------------------------------


def _seam(op: str, impl: str, **inputs):
    from isoexec.checks.execution import COLLECTIVES_PROVIDER, Record

    return Record("lm.layers.0.mlp", op, impl, None, COLLECTIVES_PROVIDER, inputs)


def test_the_two_sequence_parallel_seams_are_now_declared_and_judged_normally():
    """The interim expired: ``ops/collectives/spec.py`` declares both op ids.

    Step B admitted them with no declaration behind them -- a named, closed set, the same allowance
    an undeclared reference impl gets -- and said the fix belonged to the owner of
    ``ops/collectives/``. That owner has landed it, and the admission has been DELETED rather than
    left guarded: the records go through ``_spec`` like any other pair. This test is what says so,
    and what will notice if the declaration is ever withdrawn -- not by reading a constant that
    names the two ids, but by asking the registry for the declaration and then judging a record
    against it.
    """
    from isoexec.checks.execution import check_inputs, execution_view, per_op_digests

    registry = build_registry()
    # The declaration itself, asked of the registry rather than restated in a constant here.
    for op, impl in (
        ("collectives.sp_gather", "seq_all_gather_replicated_fwd_slice_bwd"),
        ("collectives.sp_scatter", "seq_scatter_fwd_all_gather_bwd"),
    ):
        assert registry.has_op(op), f"{op} is no longer declared"
        assert impl in registry.get_op(op).impls, f"{op} no longer declares {impl}"
        assert set(registry.get_op(op).impls[impl].inputs) == {"tp"}
    records = [
        _seam("collectives.sp_gather", "seq_all_gather_replicated_fwd_slice_bwd", tp=2, sp=True, rank=0),
        _seam("collectives.sp_scatter", "seq_scatter_fwd_all_gather_bwd", tp=2, sp=True, rank=0),
    ]
    # Judged against the declaration now: ``tp`` is the one declared input and the seams supply it
    # (``nn/_seams.py`` records ``tp``, ``sp`` and the rank; the last two are host-added).
    check_inputs(records, registry)
    # ...and still out of the shared digest, because SP is a trainer LAYOUT: a trainer that turns it
    # on must stay comparable to the engine it is measured against, which runs neither seam.
    assert execution_view(records, registry) == {}
    assert per_op_digests(records, registry) == {}


def test_a_declared_seam_that_skips_its_declared_input_now_refuses():
    """What the declaration BOUGHT. Under the interim a seam record carried whatever the caller
    passed and nothing judged it; the declaration makes ``tp`` a decision the host owes."""
    from isoexec.checks.execution import MissingInput, check_inputs

    with pytest.raises(MissingInput) as exc:
        check_inputs([_seam("collectives.sp_gather", "seq_all_gather_replicated_fwd_slice_bwd", sp=True)], build_registry())
    assert "collectives.sp_gather" in str(exc.value) and "'tp'" in str(exc.value)


def test_a_third_undeclared_collective_still_refuses():
    """The allowance is a closed set of op ids, not a licence for the provider."""
    record = _seam("collectives.sp_transpose", "invented_here", tp=2)
    with pytest.raises(UnregisteredImpl) as exc:
        execution_view([record], build_registry())
    assert "lm.layers.0.mlp" in str(exc.value) and "collectives.sp_transpose" in str(exc.value)


def test_an_identity_seam_on_an_op_that_is_not_placement_scoped_is_a_class_of_one():
    """The general rule behind the ``"none"`` admission, stated where the scope rule cannot hide it.

    Every op ``nn/_seams.py`` fills with the identity today is placement-scoped, so the fold drops
    it either way. This is what the fold does when one is not: the identity takes the singleton class
    ``"{op}:none"``, which is not the class of any kernel, so a peer that ran the op and a peer that
    recorded no movement can never read as equal.
    """
    from isoexec.checks.execution import COLLECTIVES_PROVIDER, NO_MOVEMENT, PLACEMENT_SCOPED, Record

    op = "collectives.row_parallel"
    assert op not in PLACEMENT_SCOPED
    record = Record("lm.layers.0.mlp", op, NO_MOVEMENT, None, COLLECTIVES_PROVIDER, {"tp": 1})
    view = execution_view([record], build_registry())
    assert view == {op: {"twin_class": "collectives.row_parallel:none", "inputs": {"tp": 1}}}
    assert view[op]["twin_class"] != "collectives.row_parallel.pik_tree"  # the real kernels' class


def test_a_slot_and_a_fused_stage_naming_one_op_state_it_once_with_the_inputs():
    """Qwen3.5's softmax row resolves ``norms.qk`` in its own slot AND lists it among the ops the
    ``qk_rope`` stage computes. That is ONE resolution named twice, not two records: emitting the
    owned one as well would state an empty input set over the top of the real ``eps``."""
    records = [r for r in records_from_tree(placed_model()) if r.op == "norms.qk"]
    assert len(records) == 1
    assert records[0].site == "lm.layers.3.mixer"
    assert dict(records[0].inputs) == {"eps": 1e-06, "convention": "rms_zero_centered"}
    # The stage does list it, and names the same impl -- which is what makes the two one record.
    stage = placed_model().get_submodule("lm.layers.3.mixer").slots.resolved()["qk_rope"]
    assert stage.fn.owns["norms.qk"] == records[0].impl == "ref.qk_zero_centered"


def test_a_stage_that_names_a_different_impl_for_a_slot_of_the_same_site_refuses():
    """The other half: two statements about one op at one site must agree, or the site does not
    have one answer to give."""
    model = placed_model()
    mixer = model.get_submodule("lm.layers.3.mixer")
    stage = mixer.slots.resolved()["qk_rope"]
    stage.fn.owns = {**stage.fn.owns, "norms.qk": "ref.qk_plain"}
    with pytest.raises(Refusal) as exc:
        records_from_tree(model)
    assert "lm.layers.3.mixer" in str(exc.value) and "one site computes one op one way" in str(exc.value)
