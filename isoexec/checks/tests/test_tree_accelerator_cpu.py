"""Compare SM90 component resolutions with independent incumbent bindings on CPU. Pin both reached
operations and the exact unreached set before comparing execution views.
"""

from __future__ import annotations

import pytest

from isoexec.tests.incumbent.checks import PLACEMENT_SCOPED, TABLE_PROVIDER
from isoexec.tests.incumbent.bindings import OpTable
from isoexec.core.arch import NON_ACCELERATOR_ARCH, is_accelerator_arch
from isoexec.nn import place, resolved_ops
from isoexec.ops import table as _resolve
from isoexec.ops.table import OpResolutionError

from isoexec.checks.tests import _trees as T
from isoexec.checks.tests.test_tree_table_invariant_cpu import assert_states_the_same_composition

# The arch of the node these proofs run on. Any real accelerator tag would do; this is the one the
# fleet has, and ``ops/_dispatch.FAMILIES`` declares a package for it on every dispatched family.
ACCELERATOR = "sm90"

# Use shipped model widths admitted by the SM90 norm recipes.
PORTED = (
    ("qwen3_5", lambda: T.qwen_model(real=True), "isoexec.models.qwen3_5_35b_a3b.config", lambda: T.qwen_hf(real=True)),
    ("mimo_7b", T.mimo_model, "isoexec.models.mimo_7b.config", T.mimo_hf),
)


# Exact incumbent operations this model does not execute at TP=1.
UNREACHED: dict[str, frozenset[str]] = {
    # Qwen3.5-35B-A3B is all-mixture: every row's MLP is the MoE path, so the dense activation is
    # bound by the table and reached by nothing.
    "qwen3_5": frozenset({"collectives.tree_all_reduce", "mlp.act"}),
    # MiMo has no mixture, GDN, output gate, or per-head Q/K norm.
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
    """Resolve against SM90 declarations without allocating tensors or launching kernels."""
    return T.pin_arch(monkeypatch, ACCELERATOR)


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
    for resolved in T.resolutions(model):
        out.add(resolved.op)
        out.update(resolved.ops)
    return out


def test_the_folder_pin_is_in_effect_and_has_exactly_one_attribute():
    """Architecture readers must use the same patched dispatch attribute."""
    from isoexec.ops import _dispatch

    assert _resolve.live_arch() == _dispatch.ARCH == NON_ACCELERATOR_ARCH
    assert not is_accelerator_arch(_resolve.live_arch())
    assert _resolve.accelerator_provider("mm") is None


@pytest.mark.parametrize(("name", "factory", "module", "hf"), PORTED, ids=[p[0] for p in PORTED])
def test_a_ported_model_places_on_an_accelerator_and_names_real_kernels(name, factory, module, hf, on_accelerator):
    """Accelerator placement must resolve declared kernels at every site."""
    del name, module, hf
    model = _placed(factory)
    records = T.resolutions(model)
    assert records
    kernels = [r for r in records if not r.op.startswith("collectives.")]
    assert kernels and all(r.provider.startswith("ops.") for r in kernels)
    assert not [r for r in kernels if r.provider == _resolve.REFERENCE_PROVIDER]
    assert all(r.version is not None for r in kernels)


@pytest.mark.parametrize(("name", "factory", "module", "hf"), PORTED, ids=[p[0] for p in PORTED])
def test_the_placed_tree_and_the_incumbent_table_state_the_same_composition(name, factory, module, hf, on_accelerator):
    """THE STEP B INVARIANT, on the accelerator arm. See the module docstring."""
    model = _placed(factory)
    table = _incumbent_table(module, hf())
    runs = _tree_ops(model)
    bound = set(table.op_ids()) | {owned for op in table.op_ids() for owned in table[op].owns}
    assert runs and bound, f"{name}: tree ran {len(runs)} ops and the table bound {len(bound)}"
    # Placement-only movement is excluded from the shared digest; every numerical op must be
    # bound.
    unbound = sorted(runs - bound - PLACEMENT_SCOPED)
    assert not unbound, f"{name}: the tree runs ops the incumbent table does not bind: {unbound}"
    # Pin missing operations before restricting the table, so lost sites cannot disappear from
    # both sides.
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
    for resolved in T.resolutions(model):
        held[resolved.op] = resolved.impl
        held.update(getattr(resolved.fn, "owns", {}) or {})
    shared = sorted(set(held) & set(stated))
    assert shared
    assert {op: held[op] for op in shared} == {op: stated[op] for op in shared}, name


@pytest.mark.parametrize(("name", "factory", "module", "hf"), PORTED, ids=[p[0] for p in PORTED])
def test_the_engine_side_places_too_and_its_adapter_slots_are_the_only_ones_waiting(
    name, factory, module, hf, on_accelerator
):
    """Engine placement resolves stateless ops and leaves only adapter-owned slots open."""
    from isoexec.nn import verify_placed

    del module, hf
    trainer, engine = T.placed_pair(factory, op_table=_resolve.OpTable())
    # Require nonempty engine sites before checking every resolution.
    assert resolved_ops(engine), f"{name}: the engine model placed no sites"
    assert set(resolved_ops(engine)) == set(resolved_ops(trainer))
    owed = {
        f"{site}.{slot}": verb
        for site, slots in verify_placed(engine, required_only=True).items()
        for slot, verb in slots.items()
    }
    assert not owed, f"an engine model still owes {owed}"
    assert not [
        r for r in T.resolutions(engine)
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
        return {r.op: r.impl for r in T.resolutions(model)
                if not r.op.startswith("collectives.")}

    assert kernels(one), f"{name}: no non-collective kernel resolved; the claim has no subject"
    assert kernels(one) == kernels(two), name


def test_a_model_whose_widths_the_recipe_refuses_is_refused_at_placement_too(on_accelerator):
    """Placement must reject the same unsupported norm widths as the incumbent binder."""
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
