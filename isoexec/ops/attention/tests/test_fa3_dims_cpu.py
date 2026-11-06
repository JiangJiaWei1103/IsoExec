"""The FA3 head-dim model must match the build setup makes, and must refuse what that build computes wrongly."""

import tomllib
from pathlib import Path

import pytest

from isoexec.ops.attention import fa3_dims

MANIFEST = Path(__file__).resolve().parents[4] / "environments" / "default.toml"


@pytest.fixture(autouse=True)
def _fresh_build_record():
    fa3_dims.installed_build.cache_clear()
    yield
    fa3_dims.installed_build.cache_clear()
SETUP_BUILD = (fa3_dims.DISABLED_HDIMS, fa3_dims.HDIMDIFF64, fa3_dims.HDIMDIFF192)


def test_recorded_build_matches_the_setup_manifest():
    build = tomllib.loads(MANIFEST.read_text())["fa3"]["build_env"]

    def disabled(flag):
        return build.get(f"FLASH_ATTENTION_DISABLE_{flag}") == "TRUE"

    assert fa3_dims.DISABLED_HDIMS == {h for h in (64, 96, 128, 192, 256) if disabled(f"HDIM{h}")}
    assert fa3_dims.HDIMDIFF64 is not disabled("HDIMDIFF64")
    assert fa3_dims.HDIMDIFF192 is not disabled("HDIMDIFF192")


@pytest.mark.parametrize("d, dv, kernel", [
    (64, 512, (64, 512)),   # absorbed MLA: q_pe/k_pe width 64, latent V 512
    (64, 128, (64, 256)),
    (64, 64, (64, 64)),
    (128, 128, (128, 128)),
    (96, 96, (128, 128)),   # 96 is not built; the 128 kernel covers it
    (192, 128, (256, 256)), # unabsorbed MLA shape; 192 and (192, 128) are not built
    (256, 256, (256, 256)),
])
def test_dispatch_follows_fa3(d, dv, kernel):
    assert fa3_dims.require_fa3_forward(d, dv, where="test", build=SETUP_BUILD) == kernel


def test_a_head_dim_wider_than_every_kernel_is_refused():
    with pytest.raises(RuntimeError, match="no forward kernel for Q/K head dim 320"):
        fa3_dims.require_fa3_forward(320, 320, where="test", build=SETUP_BUILD)


def test_the_old_256_only_build_refuses_absorbed_mla():
    """The build before this fix: absorbed MLA ran the (256, 256) kernel and left V columns 256.. unwritten."""
    old = (frozenset({64, 96, 128, 192}), False, False)
    assert fa3_dims.fa3_forward_kernel(64, 512, old) == (256, 256)
    with pytest.raises(RuntimeError, match=r"V head dim 512; it would run the \(256, 256\) kernel"):
        fa3_dims.require_fa3_forward(64, 512, where="test", build=old)


def test_the_installed_build_record_is_read(monkeypatch):
    import sys
    import types

    flags = {f"FLASHATTENTION_DISABLE_HDIM{h}": h != 256 for h in (64, 96, 128, 192, 256)}
    flags.update(FLASH_ATTENTION_DISABLE_HDIMDIFF64=True, FLASH_ATTENTION_DISABLE_HDIMDIFF192=True)
    monkeypatch.setitem(sys.modules, "flash_attn_config", types.SimpleNamespace(CONFIG={"build_flags": flags}))
    assert fa3_dims.installed_build() == (frozenset({64, 96, 128, 192}), False, False)
    with pytest.raises(RuntimeError, match="V head dim 512"):
        fa3_dims.require_fa3_forward(64, 512, where="test")


def test_without_a_build_record_the_setup_build_is_assumed(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "flash_attn_config", None)
    assert fa3_dims.installed_build() == SETUP_BUILD
