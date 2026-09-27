"""Compiler admission reads the bindings that will actually execute."""
import pytest
from isoexec.checks import Refusal, toolchain
from isoexec.checks.execution import Record


def _record(impl):
    return Record("layer.norm", "norms.rms.final", impl, 1, "ops.norms", {})


def test_only_fused_norms_do_not_require_the_eager_compiler(monkeypatch):
    monkeypatch.setattr(toolchain.metadata, "version", lambda package: "4.6.2")
    records = [_record("sm90_rms_v1")]
    assert toolchain._selects_an_eager_norm(records) is False
    toolchain.require_native_rmsnorm_toolchain(records)


@pytest.mark.parametrize("impl", sorted(toolchain.EAGER_NORM_IMPLS))
def test_any_actual_eager_norm_requires_the_qualified_compiler(monkeypatch, impl):
    monkeypatch.setattr(toolchain.metadata, "version", lambda package: "4.6.2")
    records = [_record("sm90_rms_v1"), _record(impl)]
    assert toolchain._selects_an_eager_norm(records) is True
    with pytest.raises(Refusal, match="requires 4.5.2"):
        toolchain.require_native_rmsnorm_toolchain(records)


def test_unknown_selection_keeps_requirement():
    assert toolchain._selects_an_eager_norm(None) is None
