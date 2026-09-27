"""Compare operation families reached by the incumbent census and composed slots. Families declare
expected reached/absent operations, additional placement seams and held MTP tensor names.
"""

from __future__ import annotations

from isoexec.ops.table import OpTable

from isoexec.nn import inventory, place, resolved_ops, verify_placed
from isoexec.schema.kinds import census


def owned(model) -> dict[str, set[str]]:
    """Collect implementation IDs by operation from each binding's full ownership record, including
    fused stages.
    """
    out: dict[str, set[str]] = {}
    for slots in resolved_ops(model).values():
        for resolved in slots.values():
            for op in resolved.ops:
                out.setdefault(op, set()).add(resolved.impl)
    return out


def reached_by_census(fixtures, hf) -> set[str]:
    """The op families the incumbent's fold over the layer table declares for ``hf``."""
    _, incumbent_cfg = fixtures.configs(hf)
    return {decl.op_family for decl in census(incumbent_cfg)}


def assert_absent(owned_ops, reached, names) -> None:
    """``names`` reach neither mechanism, so each absence is agreement and not a hole."""
    assert set(names).isdisjoint(owned_ops), sorted(set(names) & set(owned_ops))
    assert set(names).isdisjoint(reached), sorted(set(names) & set(reached))


def engine_waiting(model) -> dict[str, list[str]]:
    """Return the engine slots awaiting state-bearing adapter attachment, including convolution
    when its ownership depends on the core.
    """
    return {
        site: sorted(slot for slot, verb in slots.items() if "attach_core" in verb)
        for site, slots in verify_placed(model).items()
    }


def assert_no_test_provider(model) -> None:
    """Require every resolved binding to come from a production or reference provider, rather than
    a fixture-injected callable.
    """
    substituted = {
        f"{site}.{slot}": resolved.impl
        for site, slots in resolved_ops(model).items()
        for slot, resolved in slots.items()
        if resolved.provider == "test"
    }
    assert substituted == {}


def test_every_op_the_census_reaches_has_an_owner_in_the_composition(request):
    module = request.module
    f = module.FIXTURES
    hf = f.tiny_hf()
    owned_ops = owned(f.component(hf))
    reached = reached_by_census(f, hf)
    assert set(module.CENSUS_REACHES) <= reached, sorted(set(module.CENSUS_REACHES) - reached)
    assert owned_ops, "the composed model owns no ops; nothing resolved"
    missing = sorted(reached - set(owned_ops))
    assert missing == [], f"op ids with no owner in the composed model: {missing}"
    assert_absent(owned_ops, reached, module.CENSUS_ABSENT)


def test_the_ops_the_walk_adds_are_the_placement_seams(request):
    """Check that the walk adds exactly the communication seams absent from the architecture
    census.
    """
    f = request.module.FIXTURES
    hf = f.tiny_hf()
    extra = sorted(set(owned(f.component(hf))) - reached_by_census(f, hf))
    assert extra == list(request.module.WALK_ADDS)


def test_neither_the_census_nor_the_composition_reaches_a_mixture_op(request):
    """Require mixture operations to be absent in both descriptions of a dense model."""
    f = request.module.FIXTURES
    hf = f.tiny_hf()
    owned_ops = owned(f.component(hf))
    reached = reached_by_census(f, hf)
    assert not [op for op in owned_ops if op.startswith("moe.")]
    assert not [op for op in reached if op.startswith("moe.")]
    assert "mlp.act" in owned_ops


def test_a_trainer_at_tp1_leaves_no_slot_waiting_on_anything(request):
    """Require trainer slots to be resolved or explicitly absent for the configuration."""
    f = request.module.FIXTURES
    assert {site: slots for site, slots in verify_placed(f.component(f.tiny_hf())).items() if slots} == {}


def test_nothing_under_the_mtp_row_is_placed_reported_or_waiting_on_anything(request):
    """Require all execution walks to skip the held MTP subtree consistently."""
    f = request.module.FIXTURES
    hf = f.tiny_hf()
    for side in ("trainer", "engine"):
        model = request.module.MODEL(f.configs(hf)[0], device="meta")
        placed = place(model, f.placement(side=side), op_table=OpTable(mode="reference"))
        assert [site for site in placed if site.startswith("mtp")] == [], side
        assert [site for site in resolved_ops(model) if site.startswith("mtp")] == [], side
        assert [site for site in verify_placed(model) if site.startswith("mtp")] == [], side


def test_the_mtp_tensors_are_still_loaded_sharded_and_synced(request):
    """Require the skipped MTP subtree to retain its logical tensors and shard declarations."""
    f = request.module.FIXTURES
    held = [name for name in inventory(f.component(f.tiny_hf(), device="meta")) if name.startswith("mtp.")]
    assert held, "the MTP row holds tensors"
    missing = [name for name in request.module.MTP_HELD if name not in held]
    assert missing == [], missing
