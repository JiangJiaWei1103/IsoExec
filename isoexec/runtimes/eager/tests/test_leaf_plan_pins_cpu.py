"""The declared leaf count is the one that executes, not the constant next to it.

``row_parallel_trainer`` and ``tree_all_reduce_trainer`` fold with ``pik_tp_invariant.get_plan()``,
which is built from ``ISOEXEC_PIK_LEAVES``. The table used to pin the module constant ``PIK_LEAVES``
instead, so setting that variable to 16 left BOTH peers declaring ``leaves=8`` while the arithmetic
ran at G=16: a handshake that matched, per-op digests that agreed, and two different functions. The
declared-input mechanism exists to make exactly that impossible, and it can only do so if the value
is read back off the object the kernels were handed.

Two claims, and they are not the same claim:

* the fix is DIGEST-NEUTRAL in the default environment -- with the variable unset the plan is
  ``PIK_LEAVES`` and every pin keeps the value it had, so no shipped manifest moves;
* the pin TRACKS the variable -- change it and the recorded input changes with it, which is what
  turns a silent split into a per-op difference the handshake names.

CPU-only: ``trainer_op_table`` builds its bindings without a device (``install_trainer_kernels`` is
the part that needs one), and ``get_plan`` only constructs a ``ReductionPlan`` dataclass.
"""

from __future__ import annotations

import pytest

from isoexec.checks.execution import per_op_digests
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.tests.incumbent.trainer_table import trainer_op_table
from isoexec.runtimes.trainer_installs import PIK_LEAVES, pik_leaves

#: Every binding whose ``leaves`` pin is a statement about the same ReductionPlan.
LEAF_PLAN_OPS = ("collectives.row_parallel", "collectives.tree_all_reduce", "moe.expert_mlp")


@pytest.fixture(autouse=True)
def _reference_composition(monkeypatch):
    """Resolve the reference composition so this file asserts the same table on a GPU node."""
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)


def _table(monkeypatch, leaves_env: str | None):
    """The trainer table built under ``ISOEXEC_PIK_LEAVES=leaves_env`` (``None`` = unset).

    The plan is memoized in a module global, so the memo is cleared with the environment rather than
    around it -- reading a cached plan would make this test pass on a value nothing rebuilt.
    """
    from isoexec.ops.collectives import pik_tp_invariant as pik

    monkeypatch.setattr(pik, "_PLAN", None)
    if leaves_env is None:
        monkeypatch.delenv("ISOEXEC_PIK_LEAVES", raising=False)
    else:
        monkeypatch.setenv("ISOEXEC_PIK_LEAVES", leaves_env)
    return trainer_op_table(tiny_configs()["tiny_moe"])


def test_the_default_environment_leaves_every_leaf_pin_where_it_was(monkeypatch):
    """Digest neutrality: unset, ``get_plan().num_leaves`` IS ``PIK_LEAVES``."""
    table = _table(monkeypatch, None)
    assert pik_leaves() == PIK_LEAVES == 8
    for op in LEAF_PLAN_OPS:
        assert table[op].pins["leaves"] == PIK_LEAVES, op


def test_a_changed_leaf_count_moves_the_recorded_input(monkeypatch):
    """The lie, as a test: G=16 arithmetic must not be declared as G=8."""
    base = per_op_digests(_table(monkeypatch, None))
    table = _table(monkeypatch, "16")
    assert pik_leaves() == 16
    for op in LEAF_PLAN_OPS:
        assert table[op].pins["leaves"] == 16, f"{op} still declares the default while G=16 executes"
    moved = per_op_digests(table)
    for op in ("collectives.row_parallel", "moe.expert_mlp"):
        assert moved[op] != base[op], f"{op}: a different reduction tree produced the same digest"


def test_the_pin_is_read_off_the_plan_the_kernels_fold_with(monkeypatch):
    """Not a second copy of the environment variable: the same object ``get_plan`` hands the GEMM."""
    from isoexec.ops.collectives import pik_tp_invariant as pik

    table = _table(monkeypatch, "4")
    assert pik.get_plan().num_leaves == 4
    assert {table[op].pins["leaves"] for op in LEAF_PLAN_OPS} == {4}


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
