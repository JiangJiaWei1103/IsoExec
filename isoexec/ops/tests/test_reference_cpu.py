"""The reference-arm contract: what every family's ``reference.py`` owes ``ops/reference.py``.

``test_resolve_cpu.py`` states the same subject for the ACCELERATOR arm -- which kernel serves an op
id on the live arch. This file states it for the arm ``isoexec.ops.table.OpTable.bind`` takes when no kernel
package is selected: the plain-torch statement of every v1 op id, assembled out of the nine families
that own them.

Two properties carry real weight here and the rest are hygiene.

THE REFERENCE MUST NEVER BE ABLE TO DIGEST EQUAL TO A KERNEL. A reference that shares an impl id
with a declared implementation makes a CPU reference table and an accelerator table produce the same
execution digest while computing different functions -- which is exactly the defect that once had a
CPU reference report a GPU peer's digest byte for byte, because the leaf tree it folded was not part
of what it recorded. :func:`test_no_reference_impl_id_is_declared_by_any_kernel` is that property,
stated over the whole surface rather than over the one op it was found on.

ONE OP ID HAS ONE REFERENCE. The assembler merges nine dictionaries, so two families claiming one op
id would otherwise resolve to whichever import ran last. It refuses instead, and
:func:`test_two_families_claiming_one_op_id_refuse` proves the refusal by building the collision.

Nothing here touches a device or selects an architecture, and :func:`test_importing_the_reference_arm_selects_no_arch`
is the machine-checked statement of that: a reference is what a host runs when no kernel was
selected, so asking for one must not ask the arch question.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from isoexec.core.bindings import BoundOp
from isoexec.tests.incumbent.bindings import reference_table
from isoexec.core.registry_build import build_registry
from isoexec.ops import reference as ops_reference
from isoexec.ops.collectives.reference import REF_LEAF_DTYPE, REF_LEAVES
from isoexec.ops.reference import (
    REFERENCE_FAMILIES,
    ReferencePlan,
    family_bindings,
    reference_bindings,
)

#: Every op id the reference arm states, written out rather than read off the table it is checking.
#: A table that silently lost an op id would otherwise agree with itself: ``common/linear.py``'s
#: ``row_parallel_fn`` used to fall through to plain ``mm`` when ``collectives.row_parallel`` was
#: unbound, which ran a different function at every o_proj and fc2 with nothing recording that it
#: had happened.
V1_OP_IDS: frozenset[str] = frozenset(
    {
        "attention.core.gqa",
        "attention.core.mla",
        "attention.gate",
        "collectives.row_parallel",
        "conv.short",
        "embed.lookup",
        "gdn.core",
        "logprobs.head",
        "logprobs.lm_head_slice",
        "logprobs.log_softmax",
        "mlp.act",
        "mm",
        "moe.combine",
        "moe.expert_mlp",
        "moe.route_mechanics",
        "moe.route_score",
        "moe.shared_expert",
        "norms.gated_out",
        "norms.mla",
        "norms.qk",
        "norms.rms.final",
        "norms.rms.pre_attn",
        "norms.rms.pre_mlp",
        "residual.add.attn",
        "residual.add.mlp",
        "rope.apply",
    }
)

#: The ops ``gdn.core`` COMPUTES but is not asked for separately, because the reference runs the
#: l2 norm and the gating in-kernel exactly as the production fused impl does.
GDN_OWNED: frozenset[str] = frozenset({"gdn.l2norm", "gdn.gating"})


def test_the_table_states_every_v1_op_id_and_no_others():
    assert frozenset(reference_table().op_ids()) == V1_OP_IDS


def test_every_family_answers_the_one_call_shape():
    """Nine families, one ``bindings(plan)``, and no family's op ids written down in the assembler."""
    plan = ReferencePlan()
    seen: dict[str, str] = {}
    for family in REFERENCE_FAMILIES:
        entries = family_bindings(family, plan)
        assert entries, f"ops/{family}/reference.py states no op id"
        for op, binding in entries.items():
            assert isinstance(binding, BoundOp), f"{family} bound {op!r} to {type(binding).__name__}"
            assert op not in seen, f"{op!r} claimed by both {seen[op]} and {family}"
            seen[op] = family
    assert frozenset(seen) == V1_OP_IDS


def test_no_reference_impl_id_is_declared_by_any_kernel():
    """The one comparison the reference must always lose.

    Every reference impl id is in the ``ref.*`` namespace and no ``ops/*/spec.py`` declares it, so a
    reference table's execution digest cannot equal a kernel table's. ``collectives.row_parallel``
    is the case this is written for: it folds the same fixed leaf tree the pik kernel folds, with
    the same leaf count and the same rounding points, and binding it under the REGISTERED
    ``pik_tree`` id would have made the two digest identical while the leaf VALUES came from torch's
    GEMM rather than from pik's MMA k-order.
    """
    registry = build_registry()
    table = reference_table()
    for op in table.op_ids():
        binding = table[op]
        ids = {op: binding.impl_id, **dict(binding.owns)}
        for owned_op, impl in ids.items():
            assert impl.startswith("ref."), f"{owned_op}:{impl} is not in the ref.* namespace"
            declared = registry.get_op(owned_op).impls if registry.has_op(owned_op) else {}
            assert impl not in declared, (
                f"{owned_op}:{impl} is BOTH a reference binding and a declared implementation; a "
                f"reference that shares an impl id with a kernel digests equal to it while computing "
                f"a different function"
            )


def test_gdn_core_owns_the_steps_it_computes_in_kernel():
    table = reference_table()
    assert frozenset(table["gdn.core"].owns) == GDN_OWNED
    for owned in GDN_OWNED:
        assert owned not in table, f"{owned!r} is owned by gdn.core and must not also be bound"


def test_the_leaf_plan_is_the_callers_and_is_declared_on_the_binding():
    """A reference built for one leaf plan must not answer for another, so the plan it was built
    with is recorded on the binding rather than implied by the callable.

    Asked of :func:`reference_bindings`, which is what the ARM states -- a mapping of op id to the
    carrier ``ops/binding.py`` owns. ``reference_table`` converts those to the host table's
    ``OpBinding`` for the tiers still on the Stack, and :func:`test_the_stack_adapter_carries_every_field`
    is where that conversion is checked.
    """
    default = reference_bindings(ReferencePlan())["collectives.row_parallel"]
    assert dict(default.inputs) == {"leaves": REF_LEAVES, "leaf_dtype": REF_LEAF_DTYPE}
    other = reference_bindings(ReferencePlan(leaves=4, leaf_dtype="fp32"))["collectives.row_parallel"]
    assert dict(other.inputs) == {"leaves": 4, "leaf_dtype": "fp32"}
    assert other.fn is not default.fn


def test_the_stack_adapter_carries_every_field():
    """``reference_table`` is the ONE boundary that names ``OpTable``, and it must lose nothing.

    The reference arm states :class:`BoundOp`; the tiers still on the Stack -- ``common/``,
    ``runtimes/eager``, ``runtimes/fsdp*`` and the L0/L1 fixtures that build an incumbent to compare
    against -- look their ops up in a flat ``OpTable``. So the arm converts at the moment they ask,
    and this is the assertion that the conversion is a change of carrier and not of content: the same
    callable, the same impl id, the same owned set, and ``declares`` arriving under the host table's
    name for it, ``pins``.

    The callable is compared by qualified name and not by identity, because one family legitimately
    builds a fresh closure per call: ``ops/collectives/reference.py::ref_row_parallel`` closes over
    the leaf plan it was asked for, so two builds of one plan are two equal functions and not one
    object. Every other entry is a module-level function, and the test below pins identity on one.
    """
    bound = reference_bindings(ReferencePlan())
    table = reference_table()
    assert frozenset(table.op_ids()) == frozenset(bound)
    for op, b in bound.items():
        entry = table[op]
        assert entry.fn.__qualname__ == b.fn.__qualname__ and entry.impl_id == b.impl
        assert dict(entry.owns) == dict(b.owns)
        assert dict(entry.pins) == dict(b.inputs)


def test_the_adapter_rebinds_the_same_object():
    """It re-CARRIES the family's callable; it does not wrap it. One entry is enough to say so."""
    assert reference_table()["mm"].fn is reference_bindings(ReferencePlan())["mm"].fn


@pytest.mark.parametrize(
    "op, convention, impl",
    [
        ("norms.rms.pre_attn", "rms", "ref.rms"),
        ("norms.rms.pre_attn", "rms_zero_centered", "ref.rms_zero_centered"),
        ("norms.mla", "rms", "ref.rms"),
        ("norms.gated_out", "gated_rms", "ref.gated_rms"),
        ("norms.gated_out", "gated_rms_zero_centered", "ref.gated_rms_zero_centered"),
    ],
)
def test_a_stated_norm_convention_selects_its_own_implementation(op, convention, impl):
    """A convention SELECTS. ``rms`` and ``rms_zero_centered`` read the same gamma bytes two ways,
    so which one a site runs is a lookup and never a flag on one function."""
    binding = reference_bindings(ReferencePlan(conventions={op: convention}))[op]
    assert binding.impl == impl and binding.inputs["convention"] == convention


@pytest.mark.parametrize(
    "conventions, names",
    [
        ({"norms.qk": "rms"}, ("norms.qk", "rms")),
        ({"norms.mla": "rms_zero_centered"}, ("norms.mla", "rms_zero_centered")),
        ({"norms.gated_out": "rms"}, ("norms.gated_out", "rms")),
    ],
)
def test_a_convention_no_family_states_refuses_by_name(conventions, names):
    """Not a fallback to the binding that is there: reading ``rms`` weights with an
    ``rms_zero_centered`` implementation is the +-1 checkpoint-mapping bug class, which produces
    plausible numbers rather than an error."""
    with pytest.raises(ValueError) as exc:
        reference_table(conventions=conventions)
    for name in names:
        assert name in str(exc.value)


def test_an_op_id_that_states_no_convention_refuses_by_name():
    with pytest.raises(ValueError, match="mlp.act"):
        reference_table(conventions={"mlp.act": "rms"})


def test_two_families_claiming_one_op_id_refuse(monkeypatch):
    """The merge is not first- or last-wins. Two references for one op id is a composition that has
    not been stated, and which of them a table held would otherwise depend on the order of a tuple."""

    def collide(family, plan):
        if family == "mlp":
            return {"mm": BoundOp("mm", "ref.not_mm", None, "ops.reference", fn=lambda x, w: x)}
        return family_bindings(family, plan)

    monkeypatch.setattr(ops_reference, "family_bindings", collide)
    with pytest.raises(ValueError) as exc:
        reference_table()
    assert "'mm'" in str(exc.value) and "ops/mlp/reference.py" in str(exc.value)


_IMPORT_PROBE = """
import sys
import isoexec.ops.reference
leaked = sorted(m for m in sys.modules if m.split(".")[:2] in (["isoexec", "ops"], ["isoexec", "core"])
                and m not in ("isoexec.ops", "isoexec.ops.reference", "isoexec.core", "isoexec.core.bindings", "isoexec.ops._families"))
print("PULLED:" + ",".join(leaked))
"""

_BUILD_PROBE = """
import sys
import torch
from isoexec.tests.incumbent.bindings import reference_table
reference_table()
print("CUDA_INIT:" + str(torch.cuda.is_initialized()))
print("RUNTIME:" + ",".join(sorted(m for m in sys.modules if m.split(".")[0] in ("vllm", "megatron"))))
"""


def _run(probe: str) -> list[str]:
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, timeout=600, check=False
    )
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout.splitlines()


def test_importing_the_assembler_imports_no_family_and_no_arch_table():
    """``ops/reference.py`` names no family at module scope, on purpose.

    It once imported ``ops/collectives/reference.py`` for the leaf-plan defaults, and that one line
    made ``import isoexec.ops.reference`` pull in the collectives facade and with it
    ``ops/_dispatch`` and ``core/arch`` -- so asking where the plain-torch references live probed the
    architecture. The defaults are read by the family that owns them instead.
    """
    assert "PULLED:" in _run(_IMPORT_PROBE), _run(_IMPORT_PROBE)


def test_building_a_reference_table_initializes_no_cuda_and_imports_no_runtime():
    """A reference is what a host runs when no kernel was selected; building one must reach neither
    a device nor a serving framework."""
    lines = _run(_BUILD_PROBE)
    assert "CUDA_INIT:False" in lines, lines
    assert "RUNTIME:" in lines, lines


def test_building_a_reference_table_selects_no_kernel_package():
    """The arm is not arch-dispatched. ``ops/_dispatch.selected`` answers which KERNEL package serves
    a seam, and the reference arm is the answer for when none does -- so it must never ask."""
    from isoexec.ops import _dispatch

    asked: list[str] = []

    def refuse(seam):
        asked.append(seam)
        raise AssertionError(f"the reference arm asked _dispatch.selected({seam!r})")

    real, _dispatch.selected = _dispatch.selected, refuse
    try:
        reference_table()
    finally:
        _dispatch.selected = real
    assert asked == []
