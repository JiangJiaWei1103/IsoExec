"""L0 (CPU) -- the arch seam: what it selects and what it refuses.

The seam is the ONE place a kernel family is chosen, so these are the properties the whole tree rests
on: an arch with no row refuses instead of downgrading, a package whose declarations do not name the
live arch refuses even if someone added the row, and a host with no accelerator gets the reference
impls.
"""

from __future__ import annotations

import pytest

from isoexec.core.arch import NON_ACCELERATOR_ARCH
from isoexec.ops import _dispatch


def test_every_family_has_a_cpu_row_and_an_sm90_package():
    for name, fam in _dispatch.FAMILIES.items():
        assert fam.archs[NON_ACCELERATOR_ARCH] is None, name
        assert fam.archs["sm90"] == f"{name}.{name}_sm90", name
        assert set(fam.verbs) <= {"bind", "install"}, name


def test_sm90_selects_every_package(monkeypatch):
    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    assert _dispatch.resolved() == {name: f"{name}.{name}_sm90" for name in _dispatch.FAMILIES}


def test_no_accelerator_selects_the_reference_impls(monkeypatch):
    monkeypatch.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
    assert _dispatch.resolved() == {name: "legacy" for name in _dispatch.FAMILIES}


@pytest.mark.parametrize("arch", ["sm100", "sm80", "sm120"])
def test_an_arch_with_no_row_refuses_and_names_itself(monkeypatch, arch):
    monkeypatch.setattr(_dispatch, "ARCH", arch)
    for name in _dispatch.FAMILIES:
        with pytest.raises(_dispatch.ArchSelectionError) as e:
            _dispatch.selected(name)
        assert arch in str(e.value) and "refuses" in str(e.value)


def test_a_row_without_the_declarations_to_back_it_still_refuses(monkeypatch):
    """`supported_archs` is enforced BY THE SELECTOR, so adding a row is not enough to run sm90 bits
    on sm100 -- the battery has to be rerun and the declaration widened."""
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
