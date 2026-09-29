"""Check recorded leaf counts follow the live reduction plan and environment overrides. Default
settings must retain their existing binding inputs.
"""

from __future__ import annotations

import pytest

from isoexec.tests.incumbent.checks import per_op_digests
from isoexec.tests.incumbent.registry import oracle_registry
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.tests.incumbent.trainer_table import trainer_op_table
from isoexec.runtimes.trainer_installs import PIK_LEAVES, pik_leaves

#: Every binding whose ``leaves`` pin is a statement about the same ReductionPlan.
LEAF_PLAN_OPS = ("collectives.row_parallel", "collectives.tree_all_reduce", "moe.expert_mlp")


# So this file asserts the same table on a GPU node as in the dev venv.
from isoexec.ops.tests._arch_pin import _reference_composition  # noqa: F401  (autouse here)


def _table(monkeypatch, leaves_env: str | None):
    """Build the trainer table under the requested leaf environment, clearing the memoized plan so
    each case rebuilds it.
    """
    from isoexec.ops.collectives import pik_tp_invariant as pik

    monkeypatch.setattr(pik, "_PLAN", None)
    if leaves_env is None:
        monkeypatch.delenv("ISOEXEC_PIK_LEAVES", raising=False)
    else:
        monkeypatch.setenv("ISOEXEC_PIK_LEAVES", leaves_env)
    return trainer_op_table(tiny_configs()["tiny_moe"])


def test_the_default_environment_leaves_every_leaf_pin_where_it_was(monkeypatch):
    """Digest neutrality: unset, ``get_plan().num_leaves`` is ``PIK_LEAVES``."""
    table = _table(monkeypatch, None)
    assert pik_leaves() == PIK_LEAVES == 8
    for op in LEAF_PLAN_OPS:
        assert table[op].pins["leaves"] == PIK_LEAVES, op


def test_a_changed_leaf_count_moves_the_recorded_input(monkeypatch):
    """The lie, as a test: G=16 arithmetic must not be declared as G=8."""
    registry = oracle_registry()
    base = per_op_digests(_table(monkeypatch, None), registry)
    table = _table(monkeypatch, "16")
    assert pik_leaves() == 16
    for op in LEAF_PLAN_OPS:
        assert table[op].pins["leaves"] == 16, f"{op} still declares the default while G=16 executes"
    moved = per_op_digests(table, registry)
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
