"""CPU gates: registry declarations, flag classification, table construction on the arch that selects it."""

from __future__ import annotations

from pathlib import Path

import pytest

from isoexec.core.registry import Registry
from isoexec.ops.rope.rope_sm90 import _register
from isoexec.ops.rope.rope_sm90 import reference as R


def test_registers_impls_on_existing_ops():
    """This package declares ``rope.apply`` and adds the fused impl to the norm family's
    ``norms.qk``, which the fused kernel spans -- so the norms family registers first, exactly as
    ``core/registry_build._FAMILIES`` orders them."""
    from isoexec.ops.norms.norms_sm90._register import register as register_norms

    reg = Registry()
    register_norms(reg)
    _register.register(reg)
    rope = reg.get_op("rope.apply").impls[_register.ROPE_IMPL]
    qk = reg.get_op("norms.qk").impls[_register.QK_IMPL]
    assert rope.version == qk.version == 1 and rope.supported_archs == frozenset({"sm90"})
    assert not rope.twin_class and not qk.twin_class, "a new recipe: no twin claim against eager/fused"
    assert tuple(qk.subsumes) == ("rope.apply",)
    assert qk.pins == {"convention": "rms_zero_centered"} and rope.pins == {}
    assert not reg.lint()


def test_registry_build_includes_the_family():
    from isoexec.core.registry_build import build_registry

    reg = build_registry()
    assert _register.ROPE_IMPL in reg.get_op("rope.apply").impls
    assert _register.QK_IMPL in reg.get_op("norms.qk").impls


def test_every_declared_hazard_is_mapped_in_the_readme():
    readme = (Path(__file__).parent / "README.md").read_text()
    for hazard in _register.HAZARDS:
        assert hazard in readme, hazard


def test_flags_are_classified():
    from isoexec.core import flags

    for name in ("ISOEXEC_ROPE_SM90_MAX_POSITIONS", "ISOEXEC_ROPE_SM90_BUILD_DIR", "ISOEXEC_ROPE_SM90_BUILD_VERBOSE"):
        assert name in flags.SIDE_LOCAL_SWITCHES


@pytest.mark.parametrize("model", ["tiny_dense", "tiny_moe"])
def test_trainer_and_engine_tables_digest_equal_when_the_arch_selects_it(model, monkeypatch):
    pytest.importorskip("vllm")
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    # The fixture's 32-wide gated norm has no sm90 kernel, so norms stays on the reference impls.
    monkeypatch.setitem(_dispatch.FAMILIES["norms"].archs, "sm90", None)
    from isoexec.checks.execution import check_pins, execution_view
    from isoexec.core.registry_build import build_registry
    from isoexec.models.qwen3_5_35b_a3b.config import tiny_configs
    from isoexec.runtimes.eager.host import trainer_op_table
    from isoexec.runtimes.vllm.wrapper import engine_op_table

    cfg = tiny_configs()[model]
    reg = build_registry()
    trainer = trainer_op_table(cfg)
    engine = engine_op_table(cfg, trainer)
    for t in (trainer, engine):
        check_pins(t, reg)
        assert "rope.apply" not in t and t["norms.qk"].impl_id == _register.QK_IMPL
    view = execution_view(trainer, reg)
    assert view == execution_view(engine, reg)
    assert view["rope.apply"]["pins"] == {}


def test_mrope_masks_follow_the_qwen35_column_layout():
    m1, m2 = R.mrope_masks(64, (11, 11, 10), True)
    axis = [((m1 >> j) & 1) + 2 * ((m2 >> j) & 1) for j in range(32)]
    assert axis[:7] == [0, 1, 2, 0, 1, 2, 0] and axis.count(1) == 11 and axis.count(2) == 10
    m1, m2 = R.mrope_masks(64, (16, 8, 8), False)
    axis = [((m1 >> j) & 1) + 2 * ((m2 >> j) & 1) for j in range(32)]
    assert axis == [0] * 16 + [1] * 8 + [2] * 8
    assert R.mrope_masks(64, None, False) == (0, 0)


def test_inv_freq_is_host_double():
    inv = R.inv_freq_double(1e7, 64)
    assert inv[0] == 1.0 and inv[1] == 1.0 / (1e7 ** (2 / 64)) and len(inv) == 32
