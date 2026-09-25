"""Native extension caches must not depend on one host's private mount layout."""

import importlib
from pathlib import Path

import pytest

from isoexec.ops.build_cache import NUMERICS_FLAGS, sm90_build_dir


def test_default_cache_is_writable_and_source_isolated(tmp_path, monkeypatch):
    cache = tmp_path / "torch-extensions"
    source = tmp_path / "source"
    source.mkdir()
    kernel = source / "kernel.cu"
    kernel.write_text("version one")
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(cache))
    monkeypatch.delenv("ISOEXEC_GDN_SM90_BUILD_DIR", raising=False)

    first = sm90_build_dir("ISOEXEC_GDN_SM90_BUILD_DIR", "gdn-sm90", "torch-test", source)
    # The requested cache itself may legitimately live under /mnt/local_storage.
    # Portability means honoring that root, not forbidding a particular mount.
    assert first.is_relative_to(cache / "isoexec" / "gdn-sm90")
    same_sources = tmp_path / "second-checkout"
    same_sources.mkdir()
    (same_sources / "kernel.cu").write_text("version one")
    assert sm90_build_dir("ISOEXEC_GDN_SM90_BUILD_DIR", "gdn-sm90", "torch-test", same_sources) == first
    kernel.write_text("version two")
    assert sm90_build_dir("ISOEXEC_GDN_SM90_BUILD_DIR", "gdn-sm90", "torch-test", source) != first


def test_explicit_cache_override_preserves_existing_contract(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    override = tmp_path / "explicit"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "unused"))
    monkeypatch.setenv("ISOEXEC_GDN_SM90_BUILD_DIR", str(override))
    assert sm90_build_dir("ISOEXEC_GDN_SM90_BUILD_DIR", "gdn-sm90", "tag", source) == override
    assert sm90_build_dir(
        "ISOEXEC_GDN_SM90_BUILD_DIR", "gdn-sm90", "tag", source, append_tag_to_override=True
    ) == override / "tag"


def test_source_records_have_unambiguous_boundaries(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("ISOEXEC_GDN_SM90_BUILD_DIR", raising=False)
    left, right = tmp_path / "left", tmp_path / "right"
    left.mkdir()
    right.mkdir()
    (left / "a.h").write_bytes(b"Xb.h")
    (left / "b.h").write_bytes(b"Y")
    (right / "a.h").write_bytes(b"X")
    (right / "b.h").write_bytes(b"b.hY")
    assert sm90_build_dir("ISOEXEC_GDN_SM90_BUILD_DIR", "gdn-sm90", "tag", left) != sm90_build_dir(
        "ISOEXEC_GDN_SM90_BUILD_DIR", "gdn-sm90", "tag", right
    )


def test_cache_uses_xdg_fallback_when_torch_directory_is_absent(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.delenv("TORCH_EXTENSIONS_DIR", raising=False)
    monkeypatch.delenv("ISOEXEC_ROPE_SM90_BUILD_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    path = sm90_build_dir("ISOEXEC_ROPE_SM90_BUILD_DIR", "rope-sm90", "torch-test", source)
    assert path.is_relative_to(tmp_path / "xdg" / "torch_extensions" / "isoexec" / "rope-sm90")


@pytest.mark.parametrize(
    "module_name,override,family",
    [
        ("gdn.gdn_sm90._extension", "ISOEXEC_GDN_SM90_BUILD_DIR", "gdn-sm90"),
        ("attention.rope_sm90._extension", "ISOEXEC_ROPE_SM90_BUILD_DIR", "rope-sm90"),
        ("gdn.conv_sm90._extension", "ISOEXEC_CONV_SM90_BUILD_DIR", "conv-sm90"),
        ("logprobs.logprobs_sm90._extension", "ISOEXEC_LOGPROBS_SM90_BUILD_DIR", "logprobs-sm90"),
        ("norms.norms_sm90._extension", "ISOEXEC_NORMS_SM90_BUILD_DIR", "norms-sm90"),
        ("moe.moe_sm90._extension", "ISOEXEC_MOE_SM90_BUILD_DIR", "moe-sm90"),
        ("attention.mla_sm90.fwd", "ISOEXEC_MLA_SM90_BUILD_DIR", "mla-sm90"),
    ],
)
def test_extensions_load_from_resolved_cache(tmp_path, monkeypatch, module_name, override, family):
    import torch.utils.cpp_extension as cpp

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "torch-extensions"))
    monkeypatch.delenv(override, raising=False)
    seen = {}

    def fake_load(**kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(cpp, "load", fake_load)
    module = importlib.import_module(f"isoexec.ops.{module_name}")
    module.extension.cache_clear()
    try:
        module.extension()
    finally:
        module.extension.cache_clear()
    build = Path(seen["build_directory"])
    assert build.is_dir()
    assert build.is_relative_to(tmp_path / "torch-extensions" / "isoexec" / family)
    # The numerical contract, per package, on the command line nvcc actually receives: denormals
    # kept and no multiply-add contraction. A package that lost either would compile the same
    # sources to different bits, so this is asserted where the flags are passed, not where they
    # are declared.
    flags = seen["extra_cuda_cflags"]
    assert "-gencode=arch=compute_90a,code=sm_90a" in flags, (module_name, flags)
    # The numerical contract, per package, on the command line nvcc actually receives: denormals
    # kept and no multiply-add contraction. A package that lost either would compile the same
    # sources to different bits, so this is asserted where the flags are passed, not only where
    # they are declared. `mla_sm90` is excluded because its flag profile is a DECLARED variable
    # (`fwd.PROFILES`, folded into `profile_digest`), not the one profile the other six share.
    if not module_name.startswith("attention.mla_sm90"):
        assert set(NUMERICS_FLAGS) <= set(flags), (module_name, flags)
