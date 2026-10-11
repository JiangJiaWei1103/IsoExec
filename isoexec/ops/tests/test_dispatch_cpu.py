"""Check architecture selection, declaration proof coverage and refusal of unsupported accelerators."""

from __future__ import annotations

import pytest

from isoexec.core.arch import NON_ACCELERATOR_ARCH
from isoexec.ops import _dispatch

SM90_PACKAGES = {
    "conv": "gdn.conv_sm90",
    "gdn": "gdn.gdn_cpr_sm90",
    "logprobs": "logprobs.logprobs_sm90",
    "moe": "moe.moe_sm90",
    "norms": "norms.norms_sm90",
    "rope": "attention.rope_sm90",
}
SM100_PACKAGES = {name: package.replace("sm90", "sm100") for name, package in SM90_PACKAGES.items()}


def test_every_seam_has_a_cpu_row_and_both_proven_packages():
    assert set(_dispatch.FAMILIES) == set(SM90_PACKAGES)
    for name, fam in _dispatch.FAMILIES.items():
        assert fam.archs[NON_ACCELERATOR_ARCH] is None, name
        assert fam.archs["sm90"] == SM90_PACKAGES[name], name
        assert fam.archs["sm100"] == SM100_PACKAGES[name], name
        reference = SM90_PACKAGES[name]
        assert fam.reference_package == reference, name
        assert set(fam.verbs) <= {"bind", "install"}, name


def test_a_seam_row_is_not_a_registry_family():
    """The two sets used to coincide and no longer do."""
    from isoexec.core.registry_build import _FAMILIES

    assert {"rope", "conv"} & set(_FAMILIES) == set()
    assert {"gdn", "norms", "logprobs", "moe"} <= set(_FAMILIES)


def test_sm90_selects_every_package(monkeypatch):
    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    assert _dispatch.resolved() == SM90_PACKAGES


def test_sm100_selects_every_package(monkeypatch):
    monkeypatch.setattr(_dispatch, "ARCH", "sm100")
    assert _dispatch.resolved() == SM100_PACKAGES


def test_no_accelerator_selects_the_reference_impls(monkeypatch):
    monkeypatch.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
    assert _dispatch.resolved() == {name: "legacy" for name in _dispatch.FAMILIES}


@pytest.mark.parametrize("arch", ["sm80", "sm120"])
def test_an_arch_with_no_row_refuses_and_names_itself(monkeypatch, arch):
    monkeypatch.setattr(_dispatch, "ARCH", arch)
    for name in _dispatch.FAMILIES:
        with pytest.raises(_dispatch.ArchSelectionError) as e:
            _dispatch.selected(name)
        assert arch in str(e.value) and "refuses" in str(e.value)


def test_a_package_that_declares_nothing_cannot_pass_the_arch_proof(monkeypatch):
    import types

    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    monkeypatch.setitem(_dispatch.FAMILIES["norms"].archs, "sm90", "norms.empty_test")
    original = _dispatch.importlib.import_module

    def load(name, package=None):
        if name == "isoexec.ops.norms.empty_test.spec":
            return types.SimpleNamespace(IMPLS=())
        return original(name, package)

    monkeypatch.setattr(_dispatch.importlib, "import_module", load)
    _dispatch._assert_proven.cache_clear()
    try:
        with pytest.raises(_dispatch.ArchSelectionError, match="declares no impl"):
            _dispatch.selected("norms")
    finally:
        _dispatch._assert_proven.cache_clear()


def test_a_row_without_the_declarations_to_back_it_still_refuses(monkeypatch):
    monkeypatch.setattr(_dispatch, "ARCH", "sm100")
    monkeypatch.setitem(_dispatch.FAMILIES["norms"].archs, "sm100", "norms.norms_sm90")
    with pytest.raises(_dispatch.ArchSelectionError) as e:
        _dispatch.selected("norms")
    assert "supported_archs" in str(e.value) and "sm90_rms_v1" in str(e.value)


def test_the_row_is_the_only_switch(monkeypatch):
    """A bisect back to legacy on sm90 edits a row; no environment key does it any more."""
    import pathlib

    src = pathlib.Path(_dispatch.__file__).read_text()
    assert "environ" not in src and "getenv" not in src
    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    monkeypatch.setitem(_dispatch.FAMILIES["norms"].archs, "sm90", None)
    assert _dispatch.resolved()["norms"] == "legacy"


def test_the_resolution_is_reported_and_compared_by_check_three(monkeypatch):
    from isoexec.checks import Refusal
    from isoexec.checks.toolchain import NOT_COMPARED, check_toolchain, engine_switches

    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    local = engine_switches(host="megatron")
    assert local["arch_impls"] == _dispatch.resolved()
    assert "arch_impls" not in NOT_COMPARED
    monkeypatch.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
    peer = engine_switches(host="vllm")
    fields = {f: "x" for f in ("torch", "triton", "cuda", "nccl", "wheels", "arch", "native_overrides")}
    with pytest.raises(Refusal, match="arch_impls"):
        check_toolchain({**fields, "engine_switches": local}, {**fields, "engine_switches": peer})


def test_a_peer_that_does_not_report_the_resolution_refuses():
    """An older revision, whose arch seam does not exist, cannot pass as agreeing."""
    from isoexec.checks import Refusal
    from isoexec.checks.toolchain import check_toolchain, engine_switches

    local = engine_switches(host="megatron")
    peer = {k: v for k, v in local.items() if k != "arch_impls"}
    fields = {f: "x" for f in ("torch", "triton", "cuda", "nccl", "wheels", "arch", "native_overrides")}
    with pytest.raises(Refusal, match="arch_impls"):
        check_toolchain({**fields, "engine_switches": local}, {**fields, "engine_switches": peer})
