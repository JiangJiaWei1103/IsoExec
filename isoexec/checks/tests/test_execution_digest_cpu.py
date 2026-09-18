"""L0 (CPU) -- check 2: the execution digest.

Positive: two hosts that fused their layers differently produce the SAME digest, because the
registry says the kernels involved are twins, and because host-added report material never enters.
Negative, one per rule: a twin-class change, a declared-pin change and a precision change each
rotate it; an unregistered impl, a missing declared pin and an illegal pin value each refuse.
"""

from __future__ import annotations

import dataclasses

import pytest

from isoexec.checks.execution import (
    IllegalPin,
    MissingPin,
    UnregisteredImpl,
    check_pins,
    execution_digest,
    execution_view,
)
from isoexec.common.bindings import OpBinding, OpTable

from . import _fixtures as fx


def test_the_two_hosts_expand_to_the_same_view():
    """The trainer binds conv.short standalone; the engine fuses it into gdn.core. Same view."""
    reg = fx.registry()
    trainer = execution_view(fx.trainer_table(), reg)
    engine = execution_view(fx.engine_table(), reg)
    assert trainer == engine
    assert set(trainer) == {"mm", "gdn.core", "conv.short", "gdn.l2norm"}
    assert trainer["gdn.l2norm"] == {"twin_class": "gdn.cpr", "pins": {}}


def test_the_digest_is_equal_across_the_two_hosts():
    reg = fx.registry()
    p = fx.precision()
    assert execution_digest(fx.trainer_table(), p, reg) == execution_digest(fx.engine_table(), p, reg)


def test_host_added_pins_and_key_order_do_not_enter():
    """`tp`, `state`, `chunk_size` are report material: they say how, not what."""
    reg = fx.registry()
    view = execution_view(fx.engine_table(), reg)
    assert view["mm"]["pins"] == {"provider": "bi"}
    assert view["gdn.core"]["pins"] == {"kernel": "cpr"}
    reordered = OpTable(dict(reversed(list(fx.trainer_table()._entries.items()))))
    assert execution_view(reordered, reg) == execution_view(fx.trainer_table(), reg)


def test_a_twin_class_change_rotates_the_digest():
    """Drop the twin declaration and the two hosts stop agreeing -- which is the honest answer."""
    p = fx.precision()
    singletons = fx.registry(gdn_twin="")
    assert execution_digest(fx.trainer_table(), p, fx.registry()) != execution_digest(fx.trainer_table(), p, singletons)
    assert execution_digest(fx.trainer_table(), p, singletons) != execution_digest(fx.engine_table(), p, singletons)


def test_a_declared_pin_change_rotates_the_digest():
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


def test_a_declared_pin_the_binding_did_not_set_refuses():
    reg = fx.registry()
    table = fx.trainer_table().with_entries({"mm": OpBinding(fx._fn, "triton_batch_invariant")})
    with pytest.raises(MissingPin, match="declares pin 'provider'"):
        execution_view(table, reg)


def test_check_pins_judges_the_value_the_digest_only_hashes():
    reg = fx.registry()
    check_pins(fx.trainer_table(), reg)
    table = fx.trainer_table().with_entries(
        {"mm": OpBinding(fx._fn, "triton_batch_invariant", pins={"provider": "not_admitted"})}
    )
    with pytest.raises(IllegalPin, match="the impl declares OneOf"):
        check_pins(table, reg)


def test_the_trainer_tp_wires_are_out_of_the_digest():
    """The mismatched-TP deployment is the PRODUCTION shape (9B: train TP=4, roll out TP=8), so the
    two sides' tables differ by exactly the trainer's TP movement pair. Including it made the digest
    a function of the placement and refused a green pair (gate_trainer_engine tiny TP=4,
    2026-09-07). ``check_pins`` still judges them where they exist."""
    from isoexec.checks.execution import (
        PLACEMENT_SCOPED,
        check_pins,
        execution_digest,
        execution_view,
    )
    from isoexec.common.bindings import OpBinding, OpTable
    from isoexec.core.registry import (
        PER_MODEL,
        OneOf,
        OpSpec,
    )

    from . import _fixtures as F

    # The set is pinned on purpose: every member is a TRAINER-only movement whose forward is bytes.
    # ``collectives.cp_gather`` (context parallelism, cp > 1) joined for the same reason as the TP pair:
    # it gathers q/k/v and the attention core it feeds stays the digested ``attention.core.gqa`` binding.
    assert PLACEMENT_SCOPED == {"collectives.tp_copy", "collectives.all_gather", "collectives.cp_gather"}
    reg = F.registry()
    reg.register_op(
        OpSpec("collectives.tp_copy").add_impl(
            F.impl(
                "identity_fwd_tree_sum_bwd",
                {
                    "tp": PER_MODEL,
                    "backward_reduction": "x",
                    "leaves": PER_MODEL,
                    "leaf_dtype": OneOf("bf16"),
                },
            )
        )
    )
    engine = F.engine_table()
    entries = dict(F.trainer_table()._entries)
    entries["collectives.tp_copy"] = OpBinding(
        F._fn,
        "identity_fwd_tree_sum_bwd",
        pins={"tp": 4, "backward_reduction": "x", "leaves": 8, "leaf_dtype": "bf16"},
    )
    trainer_tp4 = OpTable(entries)

    assert "collectives.tp_copy" not in execution_view(trainer_tp4, reg)
    assert execution_view(trainer_tp4, reg) == execution_view(engine, reg)
    assert execution_digest(trainer_tp4, F.precision(), reg) == execution_digest(engine, F.precision(), reg)
    # ...and it is still judged where it exists: an illegal declared value refuses at install.
    entries["collectives.tp_copy"] = OpBinding(
        F._fn,
        "identity_fwd_tree_sum_bwd",
        pins={"tp": 4, "backward_reduction": "x", "leaves": 8, "leaf_dtype": "fp8"},
    )
    with pytest.raises(Exception, match="leaf_dtype"):
        check_pins(OpTable(entries), reg)


def test_isinstance_impl_spec():
    """`_fixtures.impl` produces a real ImplSpec (guards the test above's registry surgery)."""
    from isoexec.core.registry import ImplSpec as _I

    from . import _fixtures as F

    assert isinstance(F.impl("x"), _I)
