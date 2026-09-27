"""CPU gates: registry declarations, flag classification, table construction on the arch that selects it."""

from __future__ import annotations

from pathlib import Path

import pytest

from isoexec.core.registry import Registry
from isoexec.ops.attention.rope_sm90 import reference as R
from isoexec.ops.attention.rope_sm90 import spec


def test_registers_impls_on_existing_ops():
    """Fused q/k norm/RoPE extends both op declarations without replacing existing norm implementations."""
    from isoexec.ops.norms.norms_sm90.spec import IMPLS as NORMS_IMPLS

    for first, second in ((NORMS_IMPLS, spec.IMPLS), (spec.IMPLS, NORMS_IMPLS)):
        reg = Registry.from_impls((*first, *second))
        rope = reg.get_op("rope.apply").impls[spec.ROPE_IMPL]
        qk = reg.get_op("norms.qk").impls[spec.QK_IMPL]
        assert rope.version == qk.version == 1 and rope.supported_archs == frozenset({"sm90"})
        assert not rope.twin_class and not qk.twin_class, "a new recipe: no twin claim against eager/fused"
        # The fused kernel is declared on BOTH ops it computes, under its own impl id.
        fused_rope = reg.get_op("rope.apply").impls[spec.QK_IMPL]
        assert fused_rope.version == 1 and not fused_rope.twin_class and not fused_rope.inputs
        assert set(qk.inputs) == {"convention"} and "rms_zero_centered" in qk.inputs["convention"]
        assert not rope.inputs
        # norms' eager reference survives the join: both packages' impls live on the one op.
        assert set(reg.get_op("norms.qk").impls) == {"eager_zero_centered", spec.QK_IMPL}
        assert set(reg.get_op("rope.apply").impls) == {"eager", spec.ROPE_IMPL, spec.QK_IMPL}
        assert not reg.lint()


def test_registry_build_includes_the_family():
    from isoexec.core.registry_build import build_registry

    reg = build_registry()
    assert spec.ROPE_IMPL in reg.get_op("rope.apply").impls
    assert spec.QK_IMPL in reg.get_op("norms.qk").impls


def test_every_declared_hazard_is_mapped_in_the_readme():
    readme = (Path(__file__).parent / "README.md").read_text()
    for hazard in spec.HAZARDS:
        assert hazard in readme, hazard


def test_flags_are_classified():
    from isoexec.core import flags

    for name in ("ISOEXEC_ROPE_SM90_MAX_POSITIONS", "ISOEXEC_ROPE_SM90_BUILD_DIR", "ISOEXEC_ROPE_SM90_BUILD_VERBOSE"):
        assert name in flags.SIDE_LOCAL_SWITCHES


@pytest.mark.parametrize("model", ["tiny_dense", "tiny_moe"])
def test_the_trainer_table_absorbs_the_rotation_into_the_qk_norm(model, monkeypatch):
    """The fused owner identifies its own rotation implementation in the shared resolver."""
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    # The fixture's 32-wide gated norm has no sm90 kernel, so norms stays on the reference impls.
    monkeypatch.setitem(_dispatch.FAMILIES["norms"].archs, "sm90", None)
    from isoexec.tests.incumbent.checks import check_inputs, execution_view
    from isoexec.core.registry_build import build_registry
    from isoexec.models.qwen3_5_35b_a3b.config import tiny_configs
    from isoexec.tests.incumbent.trainer_table import trainer_op_table
    cfg = tiny_configs()[model]
    reg = build_registry()
    trainer = trainer_op_table(cfg)
    check_inputs(trainer, reg)
    assert "rope.apply" not in trainer and trainer["norms.qk"].impl_id == spec.QK_IMPL
    assert dict(trainer["norms.qk"].owns) == {"rope.apply": spec.QK_IMPL}
    view = execution_view(trainer, reg)
    assert view["rope.apply"] == {"twin_class": f"rope.apply:{spec.QK_IMPL}", "inputs": {}}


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
