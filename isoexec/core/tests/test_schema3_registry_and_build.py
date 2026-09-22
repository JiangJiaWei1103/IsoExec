"""Registry declarations and builder inputs: the ImplSpec rules that fail closed, the lint,
binding-only ops, the case table, structured pins, the config fold, uncontracted-case refusal, and
the GraphReplayChecker.

M6.4 shrank ``ImplSpec`` to what a check consumes, so the declarations this file guards are now the
pins (legal shapes), ``invariance``/``pinned_alternative`` (the deterministic-twin mechanism) and
``twin_class`` (which registration refuses without a battery in ``TWIN_PROOFS``). ``capture``,
``hazards`` and ``fused_stages`` are gone, and with them the tests whose whole subject they were.
"""

import dataclasses

import pytest

from isoexec.core.registry import (
    ENGINE_SITES,
    LM_SITES,
    TRAINER_SITES,
    TWIN_PROOFS,
    ImplSpec,
    OpSpec,
    Registry,
    RegistryError,
)
from isoexec.core.registry_build import build_registry
from isoexec.schema.kinds import REGION_IDS

SM90 = frozenset({"sm90"})
DECL: dict = {}  # M6.4: nothing is a required keyword any more except the identity fields
GATE_REF = "ops/collectives/tests/test_bf16_leaf_scheme_cpu.py"
#: A proof ref that must resolve to NO gate. Deliberately unpronounceable: the resolver matches
#: substrings of gate source, so any sentinel made of ordinary words is one assertion message away
#: from resolving and quietly disarming every negative control that uses it.
NO_SUCH_GATE = "zzz_no_such_gate_sentinel_do_not_write_this_string_in_a_gate"


def _impl(impl_id, **kw):
    d = dict(DECL)
    d.update(kw)
    return ImplSpec(impl_id, 1, SM90, **d)


# --- ImplSpec declarations -------------------------------------------------------------------


def test_the_identity_fields_are_required():
    with pytest.raises(TypeError):
        ImplSpec("x")  # no version / supported_archs
    with pytest.raises(RegistryError, match="at least one supported arch"):
        ImplSpec("x", 1, frozenset())


def test_declaration_vocabularies_and_variant_rules():
    with pytest.raises(RegistryError, match="invariance="):
        _impl("x", invariance="sometimes")
    with pytest.raises(RegistryError, match="without a pinned_alternative"):
        _impl("x", invariance="variant")
    with pytest.raises(RegistryError, match="nothing to pin"):
        _impl("x", pinned_alternative="y")
    with pytest.raises(RegistryError, match="ITSELF"):
        _impl("x", invariance="variant", pinned_alternative="x")


def test_a_twin_class_with_no_battery_is_refused():
    """A twin claim is a test that passes; TWIN_PROOFS is where the test is named."""
    with pytest.raises(RegistryError, match="TWIN_PROOFS does not name a battery"):
        _impl("x", twin_class="gnd.cpr")
    _impl("x", twin_class=next(iter(TWIN_PROOFS)))


def test_a_pin_declaration_must_be_judgeable():
    with pytest.raises(RegistryError, match="neither a literal, PER_MODEL, nor OneOf"):
        _impl("x", pins={"provider": object()})


def test_add_impl_stamps_the_op_and_refuses_a_contradiction():
    op = OpSpec("mm").add_impl(_impl("ref"))
    assert op.impls["ref"].op == "mm"
    with pytest.raises(RegistryError, match="declares op"):
        OpSpec("rope.apply").add_impl(_impl("ref", op="mm"))


def test_lint_variant_must_name_registered_invariant_sibling():
    reg = Registry()
    op = OpSpec("mm")
    op.add_impl(_impl("v", invariance="variant", pinned_alternative="ghost"))
    reg.register_op(op)
    assert any("not a registered impl" in p for p in reg.lint())
    op.add_impl(_impl("ghost", invariance="variant", pinned_alternative="v"))
    assert any("itself a variant" in p for p in reg.lint())
    op.impls["ghost"] = _impl("ghost")
    assert reg.lint() == []


def test_production_registry_is_lint_clean_and_fully_declared():
    reg = build_registry(strict=True)
    assert reg.lint() == []
    for op in reg.ops.values():
        for impl in op.impls.values():
            assert impl.invariance in ("by_construction", "variant")
            assert impl.op == op.name
            assert not impl.twin_class or impl.twin_class in TWIN_PROOFS
            if impl.invariance == "variant":
                assert op.impls[impl.pinned_alternative].invariance == "by_construction"
    # THE variant site names its pinned twin. `collectives.nccl_pin` carried the other three
    # (`unpinned`/`cap8`/`engine_cap8` -> `pinned`) and went in M6.4: a process-wide environment
    # tuple is not an op, no host ever bound it, and `checks/toolchain.py` carries the identity.
    assert reg.get_op("logprobs.log_softmax").impls["aten_reference"].pinned_alternative == "sm90_online_leaf8_v1"


def test_site_vocabulary_matches_schema_cases():
    # `set(CASE_CONTRACTED) <= _BASE_SITES` stood on the first line: the contract's case table had
    # to be a subset of the registry's site vocabulary. There is no case table; the site names are
    # the vocabulary, and this is what pins them.
    assert set(TRAINER_SITES) == {"trainer_fwd", "trainer_recompute", "trainer_score"}
    assert set(ENGINE_SITES) == {"engine_prefill", "engine_decode", "engine_verify", "engine_draft"}
    assert "trainer_recompute" in LM_SITES and "engine_draft" not in LM_SITES


def test_new_schema3_regions_are_registered_with_eager_references():
    reg = build_registry(strict=True)
    for rid, impl in (
        ("logprobs.head", "eager"),
        ("embed.lookup", "eager"),
        ("norms.qk", "eager_zero_centered"),
        ("attention.gate", "eager_swish"),
        ("residual.add.attn", "eager"),
        ("residual.add.mlp", "eager"),
        ("moe.shared_expert", "eager"),
    ):
        assert rid in REGION_IDS
        # `spec.route == "canonical"` stood here: the reference impls were marked so the contract
        # builder could tell a framework default from an owned provider. Nothing distinguishes them
        # now, and no check ever compared the mark -- what a reference impl IS, is registered and
        # bindable, which is the assertion that survives.
        assert impl in reg.get_op(rid).impls
    assert "fp32" in reg.get_op("logprobs.head").impls["eager"].pins["boundary_out_dtype"]
    for impl in reg.get_op("attention.core.gqa").impls.values():
        assert "bf16" in impl.pins["kv_dtype"]


# --- binding-only ops and fused stages ----------------------------------------------------------


def _reg():
    reg = Registry()
    reg.register_op(OpSpec("mm").add_impl(_impl("ref")))
    reg.register_op(OpSpec("moe.expert_mlp").add_impl(_impl("fused", subsumes=("moe.combine",))))
    reg.register_op(OpSpec("moe.combine").add_impl(_impl("eager")))
    return reg


def test_an_op_is_a_name_and_its_impls():
    """M6.4: ``OpSpec`` carries no ``sites`` and no ``binding_only``, and ``Registry`` no longer
    answers ``installed_keys`` / ``region_ops``. All four served one reader -- a manifest keyed by
    (op, site) that could refuse a selection naming a binding. There is no manifest and no
    selection: a host binds a table and ``checks/execution`` compares it against the other side's.

    ``gdn.state`` was the op that made ``binding_only`` necessary, and it is the clearest case of
    what the field cost: an op with three impls that ``OpTable`` refuses to hold and no digest can
    see. It went with the field."""
    reg = _reg()
    assert not hasattr(reg, "installed_keys") and not hasattr(reg, "region_ops")
    assert {f.name for f in dataclasses.fields(OpSpec)} == {"name", "impls"}
    assert {f.name for f in dataclasses.fields(ImplSpec)} == {
        "impl_id",
        "version",
        "supported_archs",
        "pins",
        "subsumes",
        "op",
        "invariance",
        "pinned_alternative",
        "twin_class",
    }
    assert "gdn.state" not in build_registry(strict=True).ops


def test_subsumption_cannot_name_an_unregistered_op():
    reg3 = _reg()
    reg3.get_op("moe.expert_mlp").impls["fused"] = _impl("fused", subsumes=("ghost",))
    with pytest.raises(RegistryError, match="subsumes unregistered op"):
        reg3.assert_subsumption_closed()
    # The JOIN itself -- one entry whose region is the pair `("moe.combine", "moe.expert_mlp")` --
    # was a contract fact. Its live equivalent is `checks.execution.execution_view`'s subsumption
    # CLOSURE, which gives the subsumed op the owner's twin class and no pins, asserted by
    # `checks/tests/test_execution_digest_cpu.py` and by the cross-host digest test.


# --- what went with the contract ----------------------------------------------------------------
#
# Everything below this line used to test the BUILDER: the case table's contractedness, structured
# pin encoding, the config fold into the identity triple, the refusal to select an uncontracted
# case, and the GraphReplayChecker's verdicts. All five were tests of a derivation -- config and
# source in, an authored expectation out -- which is the thing M6 deleted, because two processes on
# one commit cannot disagree about it.
#
# What each one's SUBJECT became, so the coverage is traceable rather than merely gone:
#   * the case table -> `schema/kinds.py` is the vocabulary now; nothing derives a contract from it;
#   * `_encode_pin` -> `checks/execution._plain`, tested by `checks/tests/test_execution_digest_cpu.py`
#     (an unhashable pin refuses instead of being encoded);
#   * the config fold -> check 1, pinned by `models/qwen3_5_35b_a3b/tests/test_digests.py`;
#   * uncontracted-case refusal -> there are no cases to select; a host binds a table and the digest
#     compares it;
#   * `GraphReplayChecker` -> design 04 section 2.9 decision 6: capture is HOST-owned, and the
#     engine's capture posture rides `checks/toolchain`'s switch map rather than a claim the trainer
#     is asked to believe.
