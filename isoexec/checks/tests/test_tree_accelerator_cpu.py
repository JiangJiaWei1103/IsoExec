"""The ACCELERATOR arm of this folder's tree-facing proofs: the step B invariant, on sm90.

``conftest.py`` pins ``ops/_dispatch.ARCH`` to the non-accelerator sentinel for every file matching
:data:`~isoexec.checks.tests.conftest.TREE_COMPOSITION`, because what those files hand the checks is
the REFERENCE composition. A pin that nothing checks is a subject nobody stated, so this file undoes
the pin for itself and states the other arm -- at this folder's own subject, which is a real ported
model placed through ``isoexec.nn`` and folded by ``checks/execution.py``.

THE INVARIANT, on the accelerator. ``test_tree_table_invariant_cpu.py`` states it against a table it
writes out by hand, because a proof whose expected value is computed by the thing it is checking
proves only that the thing agrees with itself. Here the expected value is not written out and is not
the tier's either: it is ``runtimes/eager/host.trainer_op_table``, the INCUMBENT -- the table the
shipped trainer assembles and every engine is compared against. Two independently written
compositions of the same model, folded by the same rules, producing the same per-op view is the
whole claim of migration step 2, and it is the strongest form the claim has.

It holds EXACTLY here, with no tree-only input keys at all, and the reason is worth stating: on the
reference arm the impl ids are undeclared (``ref.*``), so the fold has no declared-key filter and
the component's own constructor arguments ride into the record beside the table's pins. On an
accelerator every impl is declared, the filter applies, and what remains on both sides is exactly
the inputs the kernels declare. A difference that existed only because nothing was declared
disappears when something is.

WHAT THE TREE ONLY RUNS, AND BOTH DIRECTIONS OF IT. A host table binds every op id in the vocabulary
whether or not the model reaches it -- ``mlp.act`` for an all-mixture model,
``collectives.tree_all_reduce`` at TP=1 -- while a placed tree resolves what its components execute
and nothing else. So the table is restricted to the ops the tree runs before the comparison. That
restriction is computed FROM the tree, which is exactly the shape that makes a proof vacuous: a tree
that silently resolved fewer ops would shrink the restriction with it and still compare equal. So
BOTH directions are pinned before the restriction is taken.

* ``runs - bound`` must be empty: an op the tree ran and the table does not bind is the component
  tier inventing arithmetic.
* ``bound - runs`` must equal :data:`UNREACHED` -- a CLOSED, hand-written set per model, with the
  reason each entry is in it. This is the direction a computed restriction cannot state for itself.
  A row that stops resolving ``norms.qk``, a mixer that quietly loses its gate, a stage that fails
  to claim the op it owns: each one lands here and fails, instead of disappearing from both sides.
"""

from __future__ import annotations

import pytest

from isoexec.checks.execution import PLACEMENT_SCOPED, TABLE_PROVIDER
from isoexec.core.bindings import OpTable
from isoexec.core.arch import NON_ACCELERATOR_ARCH, is_accelerator_arch
from isoexec.nn import _resolve, place, resolved_ops
from isoexec.nn._resolve import OpResolutionError

from . import _trees as T
from .test_tree_table_invariant_cpu import assert_states_the_same_composition

#: The arch of the node these proofs run on. Any real accelerator tag would do; this is the one the
#: fleet has, and ``ops/_dispatch.FAMILIES`` declares a package for it on every dispatched family.
ACCELERATOR = "sm90"

#: ``(id, the ported model, the INCUMBENT importer that gives the host table its config)``. The two
#: ported folders are the only things that can answer "does a real model resolve a real kernel at
#: every site", and both are read at their SHIPPED geometry: the SM90 norm recipe has a forward for
#: a closed set of widths, and the tiny synthetic checkpoints are below it (see the refusal below).
PORTED = (
    ("qwen3_5", lambda: T.qwen_model(real=True), "isoexec.models.qwen3_5_35b_a3b.config", lambda: T.qwen_hf(real=True)),
    ("mimo_7b", T.mimo_model, "isoexec.models.mimo_7b.config", T.mimo_hf),
)


#: ``{model: the ops the INCUMBENT TABLE binds that this model does not reach}``. Hand-written, with
#: the reason, because it is the half of the composition a tree cannot be asked to state about
#: itself -- see the module docstring. ``collectives.tree_all_reduce`` is in both entries for the
#: same reason: it is the K-reduction seam ``shard()`` installs, and these trees are placed at TP=1.
UNREACHED: dict[str, frozenset[str]] = {
    # Qwen3.5-35B-A3B is all-mixture: every row's MLP is the MoE path, so the dense activation is
    # bound by the table and reached by nothing.
    "qwen3_5": frozenset({"collectives.tree_all_reduce", "mlp.act"}),
    # MiMo-7B is dense softmax attention with no q/k norm: no mixture (the five ``moe.*``), no
    # gated delta net (``gdn.*``, ``conv.short``, ``norms.gated_out``), no output gate, and its
    # attention rows carry no per-head gamma, so ``norms.qk`` has no site to be resolved at.
    "mimo_7b": frozenset({
        "attention.gate",
        "collectives.tree_all_reduce",
        "conv.short",
        "gdn.core",
        "gdn.gating",
        "gdn.l2norm",
        "moe.combine",
        "moe.expert_mlp",
        "moe.route_mechanics",
        "moe.route_score",
        "moe.shared_expert",
        "norms.gated_out",
        "norms.qk",
    }),
}


@pytest.fixture
def on_accelerator(monkeypatch):
    """Undo ``conftest.py``'s pin for one test: resolve as the 8xH100 node resolves.

    Patching the same ONE attribute the fixture patched, so this file exercises the seam it is
    asserting rather than a second path to the same answer. Nothing below touches a device: a
    resolution builds a closure and reads a declaration, and a composition is a statement about
    which impl serves which op at which site.
    """
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", ACCELERATOR)
    return ACCELERATOR


def _placed(factory):
    model = factory()
    place(model, T.placement(side="trainer"))
    return model


def _incumbent_table(module: str, hf: dict) -> OpTable:
    from isoexec.tests.incumbent.trainer_table import trainer_op_table
    importer = __import__(module, fromlist=["*"])
    return trainer_op_table(importer.import_hf(hf))


def _tree_ops(model) -> set[str]:
    """Every op id the placed tree executes, its stages' OWNED ids included."""
    out: set[str] = set()
    for slots in resolved_ops(model).values():
        for resolved in slots.values():
            out.add(resolved.op)
            out.update(resolved.ops)
    return out


def test_the_folder_pin_is_in_effect_and_has_exactly_one_attribute():
    """``conftest.py`` pinned ``_dispatch.ARCH``; ``live_arch`` must be reading that same attribute.

    If these ever part, a composition can be half pinned -- the dispatched families answering for
    the sentinel and the untabled ones for the real device -- which is a table no host ever runs,
    and every digest this folder takes would be of that table.
    """
    from isoexec.ops import _dispatch

    assert _resolve.live_arch() == _dispatch.ARCH == NON_ACCELERATOR_ARCH
    assert not is_accelerator_arch(_resolve.live_arch())
    assert _resolve.accelerator_provider("mm") is None


@pytest.mark.parametrize(("name", "factory", "module", "hf"), PORTED, ids=[p[0] for p in PORTED])
def test_a_ported_model_places_on_an_accelerator_and_names_real_kernels(name, factory, module, hf, on_accelerator):
    """The gap this step closed: both ported folders place, and no site takes the torch reference.

    ``resolved_ops`` is read for the statement it makes -- provider, impl, version -- rather than
    for a count, because the failure it is guarding against is one site quietly holding
    ``ops.reference`` while every other holds a kernel.
    """
    del name, module, hf
    model = _placed(factory)
    records = [r for slots in resolved_ops(model).values() for r in slots.values()]
    assert records
    kernels = [r for r in records if not r.op.startswith("collectives.")]
    assert kernels and all(r.provider.startswith("ops.") for r in kernels)
    assert not [r for r in kernels if r.provider == _resolve.REFERENCE_PROVIDER]
    # A declared kernel has a declared version; a plain-torch reference has none and cannot be
    # mistaken for one.
    assert all(r.version is not None for r in kernels)


@pytest.mark.parametrize(("name", "factory", "module", "hf"), PORTED, ids=[p[0] for p in PORTED])
def test_the_placed_tree_and_the_incumbent_table_state_the_same_composition(name, factory, module, hf, on_accelerator):
    """THE STEP B INVARIANT, on the accelerator arm. See the module docstring."""
    model = _placed(factory)
    table = _incumbent_table(module, hf())
    runs = _tree_ops(model)
    bound = set(table.op_ids()) | {owned for op in table.op_ids() for owned in table[op].owns}
    assert runs and bound, f"{name}: tree ran {len(runs)} ops and the table bound {len(bound)}"
    # The placement-scoped byte movements are the one legitimate absence: a trainer table binds no
    # `tp_copy` or `all_gather` at all -- `shard()` installs them from the placement -- and the fold
    # takes them out of the shared digest on both sides anyway, because which bytes a rank moved is
    # not a fact its peer has to share. Every OTHER op the tree runs must be one the table binds.
    unbound = sorted(runs - bound - PLACEMENT_SCOPED)
    assert not unbound, f"{name}: the tree runs ops the incumbent table does not bind: {unbound}"
    # ...and the other direction, BEFORE the restriction is computed off `runs`. Without this the
    # restriction and the comparison both shrink with a tree that ran less, and the proof holds
    # while claiming less -- which is the one failure this file exists to not have.
    unreached = sorted(bound - runs - PLACEMENT_SCOPED)
    assert unreached == sorted(UNREACHED[name]), (
        f"{name}: the ops the table binds and the tree does not reach are not the set this proof "
        f"states.\n  proved: {unreached}\n  stated: {sorted(UNREACHED[name])}\n"
        f"  newly unreached (the tree stopped running these): "
        f"{sorted(set(unreached) - UNREACHED[name])}\n"
        f"  newly reached (update UNREACHED): {sorted(UNREACHED[name] - set(unreached))}"
    )

    restricted = OpTable({op: table[op] for op in table.op_ids() if op in runs})
    extra = assert_states_the_same_composition(model, restricted, tree_only={}, provider=TABLE_PROVIDER)
    assert extra == {}, f"{name}: on a declared composition there is nothing for a tree-only key to be"
    print(f"\n  {name}: {len(restricted.op_ids())} ops, same twin class and same inputs on both sides.")


@pytest.mark.parametrize(("name", "factory", "module", "hf"), PORTED, ids=[p[0] for p in PORTED])
def test_every_impl_the_tree_resolves_is_the_one_the_incumbent_table_binds(name, factory, module, hf, on_accelerator):
    """The same claim without the fold, so a failure says WHICH op rather than which digest."""
    model = _placed(factory)
    table = _incumbent_table(module, hf())
    stated = {op: table[op].impl_id for op in table.op_ids()}
    for op in table.op_ids():
        stated.update(table[op].owns)
    held: dict[str, str] = {}
    for slots in resolved_ops(model).values():
        for resolved in slots.values():
            held[resolved.op] = resolved.impl
            held.update(getattr(resolved.fn, "owns", {}) or {})
    shared = sorted(set(held) & set(stated))
    assert shared
    assert {op: held[op] for op in shared} == {op: stated[op] for op in shared}, name


@pytest.mark.parametrize(("name", "factory", "module", "hf"), PORTED, ids=[p[0] for p in PORTED])
def test_the_engine_side_places_too_and_its_adapter_slots_are_the_only_ones_waiting(
    name, factory, module, hf, on_accelerator
):
    """An engine model resolves the same stateless arithmetic and leaves only its own handles open.

    The arch decides what serves an op; the SIDE decides which slots a component can fill at all.
    Getting that split wrong would show up here as an engine that refused at placement or as a
    trainer-only op quietly resolving on the engine arm.
    """
    from isoexec.checks.execution import SETTLED_SLOT
    from isoexec.nn import verify_placed

    del name, module, hf
    trainer, engine = T.placed_pair(factory)  # the adapter's own slots are attached by the fixture
    # Every assertion in this test reads `resolved_ops(engine)`/`verify_placed(engine)`. A
    # placement that registered no sites makes all three hold over zero sites -- the same guard the
    # trainer-side test above already has.
    assert resolved_ops(engine), f"{name}: the engine model placed no sites"
    assert set(resolved_ops(engine)) == set(resolved_ops(trainer))
    owed = {
        f"{site}.{slot}": verb
        for site, slots in verify_placed(engine).items()
        for slot, verb in slots.items()
        if not verb.startswith(SETTLED_SLOT)
    }
    assert not owed, f"an engine model still owes {owed}"
    assert not [
        r for slots in resolved_ops(engine).values() for r in slots.values()
        if r.provider == _resolve.REFERENCE_PROVIDER
    ]


@pytest.mark.parametrize(("name", "factory", "module", "hf"), PORTED, ids=[p[0] for p in PORTED])
def test_the_degree_changes_the_seams_and_never_the_kernels(name, factory, module, hf, on_accelerator):
    """At TP=2 the collectives change and every stateless op resolves to the same kernel it did at
    TP=1 -- which is the claim that makes a TP=1 trainer comparable to a TP=8 engine at all."""
    del module, hf
    one = _placed(factory)
    two = factory()
    place(two, T.placement(tp=2, side="trainer"))

    def kernels(model):
        return {r.op: r.impl for slots in resolved_ops(model).values() for r in slots.values()
                if not r.op.startswith("collectives.")}

    # Both sides are the same computation over two models, so they empty together.
    assert kernels(one), f"{name}: no non-collective kernel resolved; the claim has no subject"
    assert kernels(one) == kernels(two), name


def test_a_model_whose_widths_the_recipe_refuses_is_refused_at_placement_too(on_accelerator):
    """The tiny synthetic Qwen checkpoint has a 32-wide GDN out-norm, and recipe v1 has no forward
    for it -- so ``norms_sm90/integration.bind`` refuses the host table and the tier refuses the
    placement. The two refusals are the same sentence about the same model, which is the point:
    a composition that one path admits and the other rejects is a composition nobody can compare.
    """
    from isoexec.models.qwen3_5_35b_a3b.config import import_hf
    from isoexec.tests.incumbent.trainer_table import trainer_op_table
    with pytest.raises(ValueError, match="no forward for widths"):
        trainer_op_table(import_hf(T.qwen_hf()))
    with pytest.raises(OpResolutionError, match="no forward for width"):
        place(T.qwen_model(), T.placement(side="trainer"))


def test_the_refusal_names_the_site_that_asked(on_accelerator):
    """A refusal a check could not act on is a refusal nobody can fix: it names the FQN, so the
    reading is "this site has no kernel", not "the tier is broken"."""
    with pytest.raises(OpResolutionError) as exc:
        place(T.qwen_model(), T.placement(side="trainer"))
    site, _, _rest = str(exc.value).partition(":")
    assert site.startswith("lm."), site


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
