"""Registry declarations and builder inputs: the ImplSpec rules that fail closed, the lint,
binding-only ops, the case table, structured pins, the config fold, uncontracted-case refusal, and
the GraphReplayChecker.

M6.4 shrank ``ImplSpec`` to what a check consumes, so the declarations this file guards are now the
``inputs`` (legal shapes -- ``ANY`` or ``OneOf``, never a bare literal) and ``twin_class`` (which
registration refuses without a battery in ``TWIN_PROOFS``, and which the lint refuses if its members
span two op ids). ``capture``, ``hazards``, ``fused_stages``, ``provider`` and the
``invariance``/``pinned_alternative`` pair are gone, and with them the tests whose whole subject
they were -- the last of those because no host ever read the declared twin: the execution digest
compares the impl ids two hosts actually bound.
"""

import dataclasses
import types

import pytest

from isoexec.core.registry import (
    ANY,
    TWIN_PROOFS,
    ImplSpec,
    OneOf,
    OpSpec,
    Registry,
    RegistryError,
)
from isoexec.core.registry_build import build_registry, declare_into

SM90 = frozenset({"sm90"})
#: ``op`` is the one required keyword M6.4 left standing, and most cases here are about some OTHER
#: rule, so `_impl` supplies a name they can ignore. Grouping and refusal cases pass their own.
DECL: dict = {"op": "mm"}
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
    with pytest.raises(TypeError):
        ImplSpec("x", 1, SM90)  # no op: a flat list says nothing about what an entry implements
    with pytest.raises(RegistryError, match="at least one supported arch"):
        ImplSpec("x", 1, frozenset(), op="mm")


def test_a_twin_class_with_no_battery_is_refused():
    """A twin claim is a test that passes; TWIN_PROOFS is where the test is named."""
    with pytest.raises(RegistryError, match="TWIN_PROOFS does not name a battery"):
        _impl("x", twin_class="gnd.cpr")
    _impl("x", twin_class=next(iter(TWIN_PROOFS)))


def test_an_input_declaration_must_be_a_key_and_a_domain():
    """``ANY`` or ``OneOf``; a live object is not a declaration and neither is a bare literal.

    A literal was two different statements wearing one syntax -- a constant the host had to restate,
    or a one-value domain -- so it stopped being a declaration at all: the constant belongs beside
    the kernel and the domain is spelled ``OneOf(value)``."""
    with pytest.raises(RegistryError, match="neither ANY nor OneOf"):
        _impl("x", inputs={"provider": object()})
    for literal in ("bf16", 1, True, None, ("a", "b")):
        with pytest.raises(RegistryError, match="neither ANY nor OneOf"):
            _impl("x", inputs={"convention": literal})
    _impl("x", inputs={"convention": OneOf("bf16"), "tp": ANY})


def test_add_groups_flat_declarations_by_the_op_each_one_names():
    """Several packages contributing to one op id is the normal case; only a repeated impl id is a
    contradiction. This is what makes the per-package get-or-create helpers unnecessary."""
    reg = Registry.from_impls([_impl("a", op="mm"), _impl("b", op="rope.apply")])
    reg.add(_impl("c", op="mm"))  # a second package extending an op the first declared
    assert set(reg.get_op("mm").impls) == {"a", "c"}
    assert reg.get_op("rope.apply").impls["b"].op == "rope.apply"
    with pytest.raises(RegistryError, match="already has impl"):
        reg.add(_impl("a", op="mm"))
    # `op` is required, so the only way to arrive without one is to name the empty string; the
    # refusal lives here rather than in `ImplSpec` because it is about the list, not the value.
    with pytest.raises(RegistryError, match="declares no op"):
        reg.add(_impl("nameless", op=""))


def test_the_imperative_authoring_path_is_gone():
    """``OpSpec`` is a RESULT -- what ``get_op`` hands back -- and no longer an authoring form.

    ``Registry.register_op`` and ``OpSpec.add_impl`` were the builder the flat declarations
    replaced, kept alive only while unconverted families still called them. Their one behaviour
    with no counterpart in ``add`` was the stamp's ``op``-disagrees-with-spec refusal, which a flat
    declaration cannot reach: there is no second place naming the op to disagree with.
    """
    assert not hasattr(Registry, "register_op")
    assert not hasattr(OpSpec, "add_impl")


def test_a_forwarders_inner_failure_is_not_blamed_on_the_forwarder():
    """``declare_into`` reads ``IMPLS`` directly, never ``getattr(mod, "IMPLS", ...)``, because a
    family forwarder SYNTHESISES the name through ``__getattr__``. A probe with a default would
    swallow whatever AttributeError the arch-package chain behind it raised and name the FORWARDER
    as the module with no attribute. A broken arch package is the likely failure on this path, so
    the originating error has to reach the caller naming the module that actually broke."""
    inner = "isoexec.ops.ghost.ghost_sm90.spec"
    forwarder = types.ModuleType("isoexec.ops.ghost.spec")
    forwarder.__getattr__ = lambda name: (_ for _ in ()).throw(
        AttributeError(f"module {inner!r} has no attribute {name!r}")
    )
    with pytest.raises(AttributeError, match="ghost_sm90.spec"):
        declare_into(Registry(), forwarder)


def test_declare_into_adds_a_modules_flat_declarations():
    """One shape, and modules accumulate into one registry -- which is what makes family order in
    ``registry_build._FAMILIES`` a presentation choice rather than a correctness one."""
    first = types.ModuleType("first.spec")
    first.IMPLS = (_impl("a", op="mm"),)
    second = types.ModuleType("second.spec")
    second.IMPLS = (_impl("b", op="mm"),)
    reg = Registry()
    declare_into(reg, first)
    declare_into(reg, second)
    assert set(reg.get_op("mm").impls) == {"a", "b"}


def test_production_registry_is_lint_clean_and_fully_declared():
    reg = build_registry(strict=True)
    assert reg.lint() == []
    for op in reg.ops.values():
        for impl in op.impls.values():
            assert impl.op == op.name
            assert not impl.twin_class or impl.twin_class in TWIN_PROOFS
    # `logprobs.log_softmax` holds both the ATen row and the SM90 recipe, which is the shape the
    # deleted `invariance`/`pinned_alternative` pair described declaratively. Nothing consulted the
    # declaration: which of the two a host bound is what `checks/execution` compares.
    assert set(reg.get_op("logprobs.log_softmax").impls) == {"aten_reference", "sm90_online_leaf8_v1"}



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
        # `spec.route == "canonical"` stood here: the reference impls were marked so the contract
        # builder could tell a framework default from an owned provider. Nothing distinguishes them
        # now, and no check ever compared the mark -- what a reference impl IS, is registered and
        # bindable, which is the assertion that survives.
        assert impl in reg.get_op(rid).impls
    # The head's fp32 boundary and the core's bf16 cache are the KERNELS' -- implied by
    # (op, impl_id, version) and written once beside them -- so neither op declares an input.
    assert not reg.get_op("logprobs.head").impls["eager"].inputs
    for impl in reg.get_op("attention.core.gqa").impls.values():
        assert not impl.inputs


# --- binding-only ops and fused stages ----------------------------------------------------------


def _reg():
    return Registry.from_impls(
        [
            _impl("ref", op="mm"),
            _impl("fused", op="moe.expert_mlp"),
            _impl("eager", op="moe.combine"),
        ]
    )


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
        "inputs",
        "op",
        "twin_class",
    }
    assert "gdn.state" not in build_registry(strict=True).ops


def test_a_twin_class_may_not_span_two_op_ids():
    """The recovered meaning of the field, now enforced.

    ``ImplSpec.subsumes`` and ``assert_subsumption_closed`` stood here. A declaration no longer says
    which ops a fused kernel absorbs -- it is declared as an ordinary impl of each op it computes,
    and WHICH ones a given callable folds in is the binding's ``owns``, checked through the same
    door as any bound pair (`checks/tests/test_execution_digest_cpu.py`). What is left for the
    declaration side to police is the twin class itself: members proven bitwise-equal are impls of
    ONE op, and a class that spans two is the fold smuggled back in."""
    cls = next(iter(TWIN_PROOFS))
    reg = Registry.from_impls([_impl("a", op="mm", twin_class=cls), _impl("b", op="rope.apply", twin_class=cls)])
    with pytest.raises(RegistryError, match="spans 2 op ids"):
        reg.assert_twin_classes_single_op()
    assert reg.lint() and "spans 2 op ids" in reg.lint()[0]
    one_op = Registry.from_impls([_impl("a", op="mm", twin_class=cls), _impl("b", op="mm", twin_class=cls)])
    assert not one_op.lint()
    assert not build_registry(strict=True).lint()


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
#     (an unhashable input refuses instead of being encoded);
#   * the config fold -> check 1, pinned by `models/qwen3_5_35b_a3b/tests/test_digests_cpu.py`;
#   * uncontracted-case refusal -> there are no cases to select; a host binds a table and the digest
#     compares it;
#   * `GraphReplayChecker` -> design 04 section 2.9 decision 6: capture is HOST-owned, and the
#     engine's capture posture rides `checks/toolchain`'s switch map rather than a claim the trainer
#     is asked to believe.
