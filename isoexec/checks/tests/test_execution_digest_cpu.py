"""CPU tests for execution digests and registered operator equivalence."""

from __future__ import annotations

import dataclasses

import pytest

from isoexec.checks.execution import (
    IllegalInput,
    MissingInput,
    UnregisteredImpl,
    check_inputs,
    execution_digest,
    execution_view,
)
from isoexec.core.bindings import OpBinding, OpTable

from . import _fixtures as fx


def test_the_two_hosts_expand_to_the_same_view():
    """The trainer binds conv.short standalone; the engine fuses it into gdn.core. Same view."""
    reg = fx.registry()
    trainer = execution_view(fx.trainer_table(), reg)
    engine = execution_view(fx.engine_table(), reg)
    assert trainer == engine
    assert set(trainer) == {"mm", "gdn.core", "conv.short", "gdn.l2norm"}
    assert trainer["gdn.l2norm"] == {"twin_class": "gdn.l2norm:native_fused_sigmoid", "inputs": {}}
    # The two hosts name DIFFERENT conv impls and still agree, because the class says they are equal.
    assert trainer["conv.short"] == {"twin_class": "gdn.cpr", "inputs": {}}


def test_the_digest_is_equal_across_the_two_hosts():
    reg = fx.registry()
    p = fx.precision()
    assert execution_digest(fx.trainer_table(), p, reg) == execution_digest(fx.engine_table(), p, reg)


def test_host_added_pins_and_key_order_do_not_enter():
    """`tp`, `state`, `chunk_size` are report material: they say how, not what."""
    reg = fx.registry()
    view = execution_view(fx.engine_table(), reg)
    assert view["mm"]["inputs"] == {"provider": "bi"}
    assert view["gdn.core"]["inputs"] == {"kernel": "cpr"}
    reordered = OpTable(dict(reversed(list(fx.trainer_table()._entries.items()))))
    assert execution_view(reordered, reg) == execution_view(fx.trainer_table(), reg)


def test_a_twin_class_change_rotates_the_digest():
    """Drop the twin declaration and the two hosts stop agreeing -- which is the honest answer."""
    p = fx.precision()
    singletons = fx.registry(conv_twin="")
    assert execution_digest(fx.trainer_table(), p, fx.registry()) != execution_digest(fx.trainer_table(), p, singletons)
    assert execution_digest(fx.trainer_table(), p, singletons) != execution_digest(fx.engine_table(), p, singletons)


def test_a_declared_input_change_rotates_the_digest():
    reg = fx.registry()
    p = fx.precision()
    base = fx.trainer_table()
    other = base.with_entries({"mm": OpBinding(fx._fn, "triton_batch_invariant", pins={"provider": "x"})})
    assert execution_digest(base, p, reg) != execution_digest(other, p, reg)


def test_a_precision_change_rotates_the_digest():
    reg = fx.registry()
    p = fx.precision()
    q = dict(p)
    q["mm"] = dataclasses.replace(p["mm"], gemm_impl="cublaslt_pinned")
    assert execution_digest(fx.trainer_table(), p, reg) != execution_digest(fx.trainer_table(), q, reg)


def test_an_unregistered_impl_refuses():
    reg = fx.registry()
    table = fx.trainer_table().with_entries({"mm": OpBinding(fx._fn, "nope", pins={"provider": "bi"})})
    with pytest.raises(UnregisteredImpl, match="digests.execution"):
        execution_view(table, reg)


def test_a_declared_input_the_binding_did_not_supply_refuses():
    reg = fx.registry()
    table = fx.trainer_table().with_entries({"mm": OpBinding(fx._fn, "triton_batch_invariant")})
    with pytest.raises(MissingInput, match="declares input 'provider'"):
        execution_view(table, reg)


def test_check_inputs_judges_the_value_the_digest_only_hashes():
    reg = fx.registry()
    check_inputs(fx.trainer_table(), reg)
    table = fx.trainer_table().with_entries(
        {"mm": OpBinding(fx._fn, "triton_batch_invariant", pins={"provider": "not_admitted"})}
    )
    with pytest.raises(IllegalInput, match="the impl declares OneOf"):
        check_inputs(table, reg)


def test_an_owned_impl_the_registry_does_not_declare_refuses():
    """`owns` goes through the same door as a bound pair: op id AND impl id must be declared."""
    reg = fx.registry()
    table = OpTable(
        {
            "mm": OpBinding(fx._fn, "triton_batch_invariant", pins={"provider": "bi"}),
            "gdn.core": OpBinding(
                fx._fn, "native_fused_sigmoid", owns={"conv.short": "no_such_conv"}, pins={"kernel": "cpr"}
            ),
        }
    )
    with pytest.raises(UnregisteredImpl, match="no_such_conv"):
        execution_view(table, reg)
    with pytest.raises(UnregisteredImpl, match="no_such_conv"):
        check_inputs(table, reg)


def test_two_owners_naming_different_impls_refuse():
    """One op, one owner: two bindings may name the same op only if they name the same impl."""
    from isoexec.checks import Refusal

    reg = fx.registry()
    reg.add(fx.impl("cuda_v1", op="gdn.other"))
    table = OpTable(
        {
            "mm": OpBinding(fx._fn, "triton_batch_invariant", pins={"provider": "bi"}),
            "gdn.core": OpBinding(
                fx._fn, "native_fused_sigmoid", owns={"conv.short": "causal_conv1d_fn"}, pins={"kernel": "cpr"}
            ),
            "gdn.other": OpBinding(fx._fn, "cuda_v1", owns={"conv.short": "causal_conv1d_update"}),
        }
    )
    with pytest.raises(Refusal, match="owned by two bindings naming different impls"):
        execution_view(table, reg)


def test_the_trainer_tp_wires_are_out_of_the_digest():
    """Trainer-only TP movement must not change the trainer/engine execution digest."""
    from isoexec.checks.execution import (
        PLACEMENT_SCOPED,
        check_inputs,
        execution_digest,
        execution_view,
    )
    from isoexec.core.bindings import OpBinding, OpTable
    from isoexec.core.registry import (
        ANY,
        OneOf,
    )

    from . import _fixtures as F

    # Only trainer-side byte movement is excluded from the numerical digest. The two
    # sequence-parallel seams are the fourth and fifth: SP is a trainer LAYOUT of the residual
    # stream, so a trainer that enables it must stay comparable to the engine that runs neither.
    assert PLACEMENT_SCOPED == {
        "collectives.tp_copy",
        "collectives.all_gather",
        "collectives.cp_gather",
        "collectives.sp_gather",
        "collectives.sp_scatter",
    }
    reg = F.registry()
    reg.add(
        F.impl(
            "identity_fwd_tree_sum_bwd",
            {"tp": ANY, "leaves": ANY, "leaf_dtype": OneOf("bf16")},
            op="collectives.tp_copy",
        )
    )
    engine = F.engine_table()
    entries = dict(F.trainer_table()._entries)
    entries["collectives.tp_copy"] = OpBinding(
        F._fn,
        "identity_fwd_tree_sum_bwd",
        pins={"tp": 4, "leaves": 8, "leaf_dtype": "bf16"},
    )
    trainer_tp4 = OpTable(entries)

    view_tp4 = execution_view(trainer_tp4, reg)
    # A view that folded to nothing satisfies all three of these: the negative membership, the
    # equality and the digest equality. So it is asserted to exist first.
    assert view_tp4, "the TP=4 table folded to no ops; the scope claim would be about nothing"
    assert "collectives.tp_copy" not in view_tp4
    assert view_tp4 == execution_view(engine, reg)
    assert execution_digest(trainer_tp4, F.precision(), reg) == execution_digest(engine, F.precision(), reg)
    # ...and it is still judged where it exists: an illegal declared value refuses at install.
    entries["collectives.tp_copy"] = OpBinding(
        F._fn,
        "identity_fwd_tree_sum_bwd",
        pins={"tp": 4, "leaves": 8, "leaf_dtype": "fp8"},
    )
    with pytest.raises(Exception, match="leaf_dtype"):
        check_inputs(OpTable(entries), reg)


def test_isinstance_impl_spec():
    """`_fixtures.impl` produces a real ImplSpec (guards the test above's registry surgery)."""
    from isoexec.core.registry import ImplSpec as _I

    from . import _fixtures as F

    assert isinstance(F.impl("x", op="mm"), _I)


# -- the record list, and the adapter from the table that still produces it ------------------------


def _records(table):
    from isoexec.checks.execution import records_from_table

    return records_from_table(table)


def test_the_adapter_states_one_record_per_owned_op_id_in_the_fold_order():
    """A binding states a pair for itself and one more for each op its callable also computes."""
    from isoexec.checks.execution import TABLE_PROVIDER, WHOLE_MODEL_SITE

    records = _records(fx.engine_table())
    assert [(r.op, r.impl, r.owned) for r in records] == [
        ("gdn.core", "native_fused_sigmoid", False),
        ("conv.short", "causal_conv1d_update", True),
        ("gdn.l2norm", "native_fused_sigmoid", True),
        ("mm", "triton_batch_invariant", False),
    ]
    # A table states one composition for the whole model, so every record answers "*" to "where".
    assert {r.site for r in records} == {WHOLE_MODEL_SITE}
    assert {r.provider for r in records} == {TABLE_PROVIDER}
    assert {r.version for r in records} == {None}
    # The owner has the caller's inputs; an owned op states that it has none of its own.
    assert dict(records[0].inputs) == {"kernel": "cpr", "state": "cpr_pool", "chunk_size": 64}
    assert records[1].inputs is None


def test_the_table_and_its_records_fold_to_the_same_view():
    """Step A's whole claim: the adapter is transparent, so no shipped digest moves."""
    reg = fx.registry()
    for table in (fx.trainer_table(), fx.engine_table()):
        assert execution_view(_records(table), reg) == execution_view(table, reg)
        assert execution_digest(_records(table), fx.precision(), reg) == execution_digest(
            table, fx.precision(), reg
        )


def test_neither_version_nor_provider_is_hashed():
    """Both ride along for diagnosis: the peers run one wheel, and a trainer and an engine
    computing the same proven arithmetic legitimately name different providers."""
    import dataclasses as dc

    from isoexec.checks.execution import per_op_digests

    reg = fx.registry()
    records = _records(fx.trainer_table())
    # `retagged` is derived from `records`, so an empty `records` makes both views `{}` and proves
    # "neither version nor provider is hashed" without hashing anything.
    assert records, "the table produced no records; the retag would be a retag of nothing"
    retagged = [dc.replace(r, version=7, provider="ops.gdn_sm90") for r in records]
    assert execution_view(retagged, reg) == execution_view(records, reg)
    assert per_op_digests(retagged, reg) == per_op_digests(records, reg)


def test_an_owned_record_is_not_judged_against_the_declared_inputs_of_its_impl():
    """The caller supplies inputs to the OWNER. An owned op that also declares one is not a host
    that skipped a decision, so it must not refuse -- but a BINDING that supplied nothing is."""
    from isoexec.core.bindings import OpBinding

    reg = fx.registry()
    reg.add(fx.impl("fused_l2", {"eps": fx.OneOf(1e-6)}, op="gdn.l2norm"))
    table = OpTable(
        {
            "mm": OpBinding(fx._fn, "triton_batch_invariant", pins={"provider": "bi"}),
            "gdn.core": OpBinding(
                fx._fn, "native_fused_sigmoid", owns={"gdn.l2norm": "fused_l2"}, pins={"kernel": "cpr"}
            ),
        }
    )
    assert execution_view(table, reg)["gdn.l2norm"] == {"twin_class": "gdn.l2norm:fused_l2", "inputs": {}}
    bound = OpTable({**table._entries, "gdn.core": OpBinding(fx._fn, "native_fused_sigmoid", pins={"kernel": "cpr"})})
    bound = bound.with_entries({"gdn.l2norm": OpBinding(fx._fn, "fused_l2")})
    with pytest.raises(MissingInput, match="declares input 'eps'"):
        execution_view(bound, reg)


# -- the reference provider: a plain-torch statement the registry deliberately does not declare ----


def _reference_record(op, impl, inputs, *, provider):
    from isoexec.checks.execution import Record

    return Record("lm.layers.0.attn", op, impl, None, provider, inputs)


def test_a_reference_impl_the_registry_does_not_declare_is_admitted_as_a_class_of_one():
    """`ops/reference.py` states every op in plain torch under ids no spec.py declares, and that
    absence is the point: a reference must never compare equal to the kernel it is a reference for."""
    from isoexec.checks.execution import REFERENCE_PROVIDER

    reg = fx.registry()
    view = execution_view(
        [_reference_record("conv.short", "ref.conv", {"pad": "causal"}, provider=REFERENCE_PROVIDER)], reg
    )
    assert view == {"conv.short": {"twin_class": "conv.short:ref.conv", "inputs": {"pad": "causal"}}}
    # The real twin class of the same op is a different string, so the two can never hash equal.
    assert view["conv.short"]["twin_class"] != "gdn.cpr"


def test_the_same_undeclared_pair_from_any_other_provider_refuses():
    reg = fx.registry()
    record = _reference_record("conv.short", "ref.conv", {}, provider="ops.gdn_sm90")
    with pytest.raises(UnregisteredImpl, match="ref.conv"):
        execution_view([record], reg)


def test_a_reference_record_for_a_pair_the_registry_DOES_declare_is_judged_normally():
    """The admission is narrow: it covers the missing declaration, not the provider."""
    from isoexec.checks.execution import REFERENCE_PROVIDER

    reg = fx.registry()
    view = execution_view(
        [_reference_record("conv.short", "causal_conv1d_fn", {}, provider=REFERENCE_PROVIDER)], reg
    )
    assert view == {"conv.short": {"twin_class": "gdn.cpr", "inputs": {}}}


# -- per_site: the half of the diagnosis a table cannot give -------------------------------------


def test_per_site_is_one_entry_for_a_table_and_one_per_site_for_records():
    from isoexec.checks.execution import SITE_DIGEST_HEX, Record, per_site_digests

    reg = fx.registry()
    table_sites = per_site_digests(fx.trainer_table(), reg)
    assert set(table_sites) == {"*"}
    assert len(table_sites["*"]) == SITE_DIGEST_HEX

    mm = ("mm", "triton_batch_invariant", None, "ops.mm", {"provider": "bi"})
    conv = ("conv.short", "causal_conv1d_fn", None, "ops.gdn_sm90", {})
    sites = per_site_digests(
        [Record("layer.0", *mm), Record("layer.1", *mm), Record("layer.1", *conv)], reg
    )
    assert set(sites) == {"layer.0", "layer.1"}
    # Same op, same resolution, two sites: the two digests differ only because layer.1 runs more.
    assert sites["layer.0"] != sites["layer.1"]
    assert per_site_digests([Record("layer.0", *mm)], reg)["layer.0"] == sites["layer.0"]


def test_a_placement_scoped_op_contributes_to_no_site():
    """It is out of the numerical digest, so it is out of the per-site breakdown that explains it."""
    from isoexec.checks.execution import Record, per_site_digests
    from isoexec.core.registry import ANY, OneOf

    reg = fx.registry()
    reg.add(fx.impl("identity_fwd_tree_sum_bwd", {"tp": ANY, "leaf_dtype": OneOf("bf16")}, op="collectives.tp_copy"))
    scoped = Record(
        "layer.0", "collectives.tp_copy", "identity_fwd_tree_sum_bwd", None, "ops.collectives",
        {"tp": 4, "leaf_dtype": "bf16"},
    )
    assert per_site_digests([scoped], reg) == {}


def test_per_op_is_a_full_digest_and_per_site_is_short():
    """Under a pipeline deployment the peers hold different subsets of sites, so the per-op map is
    the compared evidence on the intersection rather than a hint beside the whole-model digest."""
    from isoexec.checks.execution import SITE_DIGEST_HEX, per_op_digests, per_site_digests

    reg = fx.registry()
    per_op = per_op_digests(fx.trainer_table(), reg)
    assert per_op and all(len(v) == 64 and int(v, 16) >= 0 for v in per_op.values())
    per_site = per_site_digests(fx.trainer_table(), reg)
    assert per_site and all(len(v) == SITE_DIGEST_HEX for v in per_site.values())


def test_diff_per_site_names_the_three_ways_two_peers_can_disagree():
    from isoexec.checks.execution import diff_per_site

    assert diff_per_site({}, {"a": "1"}) == "neither side reported a per-site breakdown"
    assert diff_per_site({"a": "1"}, {"a": "1"}) == "the per-site breakdowns agree"
    text = diff_per_site({"a": "1", "here": "2"}, {"a": "9", "there": "3"})
    assert text == "differing sites: ['a']; placed here only: ['here']; placed on the peer only: ['there']"
