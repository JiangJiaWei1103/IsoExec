"""The CUTLASS requirement applies to deployments that actually run ``F.rms_norm``."""

import pytest

from isoexec.checks import Refusal, toolchain


class _Table:
    def __init__(self, impls):
        self._impls = impls

    def op_ids(self):
        return list(self._impls)

    def __getitem__(self, op):
        return type("B", (), {"impl_id": self._impls[op]})()


def _patch_table(monkeypatch, impls):
    import isoexec.tests.incumbent.trainer_table as tt
    monkeypatch.setattr(tt, "trainer_op_table", lambda cfg: _Table(impls))


def test_a_model_with_only_fused_norms_does_not_need_the_pin(monkeypatch):
    """The 35B's shape: five norm sites, every one a fused sm90 recipe."""
    _patch_table(monkeypatch, {
        "norms.rms.pre_attn": "sm90_rms_v1", "norms.rms.pre_mlp": "sm90_rms_v1",
        "norms.rms.final": "sm90_rms_v1", "norms.qk": "sm90_qk_norm_rope_v1",
        "norms.gated_out": "sm90_gated_v1",
    })
    assert toolchain._selects_an_eager_norm(object()) is False
    toolchain.require_native_rmsnorm_toolchain(object())  # must not raise, whatever is installed


@pytest.mark.parametrize("eager_impl", ["eager_torch_rms", "eager_zero_centered", "eager"])
def test_a_model_that_binds_any_eager_norm_still_needs_the_pin(monkeypatch, eager_impl):
    _patch_table(monkeypatch, {"norms.rms.final": "sm90_rms_v1", "norms.qk": eager_impl})
    assert toolchain._selects_an_eager_norm(object()) is True


def test_an_unanswerable_resolution_keeps_the_requirement(monkeypatch):
    """``None`` is not ``False``: guessing wrong costs a silent rounding difference."""
    import isoexec.tests.incumbent.trainer_table as tt
    monkeypatch.setattr(tt, "trainer_op_table", lambda cfg: (_ for _ in ()).throw(RuntimeError("no")))
    assert toolchain._selects_an_eager_norm(object()) is None
    assert toolchain._selects_an_eager_norm(None) is None
