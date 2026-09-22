import builtins
import ctypes
import hashlib
import os
from contextlib import contextmanager

import pytest

from isoexec.checks import Refusal
from isoexec.debug.refusal import bundle, replay


@contextmanager
def mapped_file(path, *, keep_fd=False):
    """Actual Linux mapping, without Python mmap's extra descriptor retaining the inode."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    size = path.stat().st_size
    fd = os.open(path, os.O_RDONLY)
    address = libc.mmap(None, size, 1, 2, fd, 0)  # PROT_READ, MAP_PRIVATE
    assert address != ctypes.c_void_p(-1).value, ctypes.get_errno()
    if not keep_fd:
        os.close(fd)
    try:
        yield
    finally:
        assert libc.munmap(address, size) == 0
        if keep_fd:
            os.close(fd)


@pytest.fixture
def no_map_files(monkeypatch):
    """Reproduce the unprivileged production fallback even on a privileged test host."""
    original = builtins.open

    def open_file(path, *args, **kwargs):
        if str(path).startswith("/proc/self/map_files/"):
            raise PermissionError("map_files not permitted")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", open_file)


def mapped_libraries(path):
    rows = [row for row in bundle._mapped_extensions() if row["path"] == str(path)]
    assert rows
    return rows


def collect(monkeypatch, rows):
    monkeypatch.setattr(bundle, "_mapped_extensions", lambda: rows)
    return bundle.loaded_extension_receipt()


def test_unchanged_mapping_hashes_exact_original(tmp_path, monkeypatch):
    path = tmp_path / "kernel.so"
    data = b"original" * 512
    path.write_bytes(data)
    with mapped_file(path):
        receipt = collect(monkeypatch, mapped_libraries(path))
    assert receipt["extensions"] == {str(path): hashlib.sha256(data).hexdigest()}
    assert receipt["extension_provenance"]["complete"]
    assert receipt["extension_provenance"]["libraries"][0]["source"] == "pathname"


def test_atomic_replacement_hashes_retained_original_not_new_path(tmp_path, monkeypatch, no_map_files):
    path, replacement = tmp_path / "kernel.so", tmp_path / "replacement"
    old, new = b"original" * 512, b"replaced" * 512
    path.write_bytes(old)
    replacement.write_bytes(new)
    with mapped_file(path, keep_fd=True):
        os.replace(replacement, path)
        receipt = collect(monkeypatch, mapped_libraries(path))
    library = receipt["extension_provenance"]["libraries"][0]
    assert library["deleted"] and library["pathname_replaced"]
    assert library["status"] == "verified" and library["source"] == "open-fd"
    assert receipt["extensions"][str(path)] == hashlib.sha256(old).hexdigest()
    assert receipt["extensions"][str(path)] != bundle.sha256(path)
    assert receipt["extension_provenance"]["complete"]


@pytest.mark.parametrize("replace", [False, True])
def test_inaccessible_original_is_explicit_and_replay_requires_override(tmp_path, monkeypatch, no_map_files, replace):
    path = tmp_path / "kernel.so"
    path.write_bytes(b"original" * 512)
    with mapped_file(path):
        # A historical cached digest cannot certify an inaccessible inode now.
        assert bundle._mapped_extension_receipt(mapped_libraries(path)[0])["status"] == "verified"
        if replace:
            replacement = tmp_path / "replacement"
            replacement.write_bytes(b"replaced" * 512)
            os.replace(replacement, path)
        else:
            path.unlink()
        receipt = collect(monkeypatch, mapped_libraries(path))
    library = receipt["extension_provenance"]["libraries"][0]
    assert library["status"] == "unavailable" and library["deleted"]
    assert not receipt["extension_provenance"]["complete"]
    assert receipt["extensions"] == {} and "sha256" not in library
    assert library.get("pathname_replaced", False) == replace
    manifest = {"process_receipts": [receipt]}
    with pytest.raises(Refusal, match="provenance unavailable"):
        replay.verify_receipts(manifest)
    assert replay.verify_receipts(manifest, force=True)
    monkeypatch.setattr(replay, "loaded_extension_receipt", lambda: receipt)
    with pytest.raises(Refusal, match="provenance unavailable"):
        replay.verify_loaded_extensions({"process_receipts": []})
    assert replay.verify_loaded_extensions({"process_receipts": []}, force=True)


def test_two_mapped_versions_preserved_and_conflict_refuses(tmp_path, monkeypatch, no_map_files):
    path, replacement = tmp_path / "kernel.so", tmp_path / "replacement"
    path.write_bytes(b"original" * 512)
    replacement.write_bytes(b"replaced" * 512)
    with mapped_file(path, keep_fd=True):
        os.replace(replacement, path)
        with mapped_file(path):
            receipt = collect(monkeypatch, mapped_libraries(path))
    provenance = receipt["extension_provenance"]
    assert not provenance["complete"] and len(provenance["libraries"]) == 2
    assert len({row["inode"] for row in provenance["libraries"]}) == 2
    assert len({row["sha256"] for row in provenance["libraries"]}) == 2
    assert provenance["conflicting_paths"] == [str(path)]
    assert receipt["extensions"] == {}  # A path/digest dictionary cannot represent both.
    with pytest.raises(Refusal, match="conflicting mapped extension versions"):
        replay.verify_receipts({"process_receipts": [receipt]})
    monkeypatch.setattr(replay, "loaded_extension_receipt", lambda: receipt)
    with pytest.raises(Refusal, match="conflicting mapped extension versions"):
        replay.verify_loaded_extensions({"process_receipts": [receipt]})


def test_same_bytes_different_inodes_do_not_create_false_version_conflict(tmp_path, monkeypatch, no_map_files):
    path, replacement = tmp_path / "kernel.so", tmp_path / "replacement"
    data = b"original" * 512
    path.write_bytes(data)
    replacement.write_bytes(data)
    with mapped_file(path, keep_fd=True):
        os.replace(replacement, path)
        with mapped_file(path):
            receipt = collect(monkeypatch, mapped_libraries(path))
    provenance = receipt["extension_provenance"]
    assert provenance["complete"] and len(provenance["libraries"]) == 2
    assert provenance["conflicting_paths"] == []
    assert receipt["extensions"] == {str(path): hashlib.sha256(data).hexdigest()}
    assert replay.verify_receipts({"process_receipts": [receipt]}) == []
    monkeypatch.setattr(replay, "loaded_extension_receipt", lambda: receipt)
    assert replay.verify_loaded_extensions({"process_receipts": [receipt]}) == []


def test_identity_change_during_hash_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / "kernel.so"
    path.write_bytes(b"original" * 512)
    identity = bundle._file_identity(path.stat())
    original = hashlib.file_digest

    def digest(stream, algorithm):
        result = original(stream, algorithm)
        path.write_bytes(b"changed-size")
        return result

    monkeypatch.setattr(hashlib, "file_digest", digest)
    with pytest.raises(OSError, match="changed while hashing"):
        bundle._extension_hash(str(path), identity)


@pytest.mark.parametrize("saved_engine", [False, True])
def test_bundle_does_not_label_incomplete_provenance_complete(tmp_path, monkeypatch, saved_engine):
    import torch

    monkeypatch.setenv("ISOEXEC_REFUSAL_ROOT", str(tmp_path))
    current = {"arch_impls": {}, "extension_provenance": {"complete": saved_engine}}
    monkeypatch.setattr(bundle, "process_receipt", lambda: current)
    context = (
        {"process_receipts": [{"extension_provenance": {"complete": True, "conflicting_paths": ["/old/kernel.so"]}}]}
        if saved_engine
        else {}
    )
    path = bundle.write_bundle(
        batch={
            "sequences": torch.tensor([[1, 2]]),
            "loss_mask": torch.ones(1, 1),
            "response_mask": torch.ones(1, 1),
            "rollout_logprobs": torch.zeros(1, 1),
        },
        trainer_logprobs=torch.ones(1, 1),
        context=context,
    )
    import json

    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["extension_provenance_complete"] is False
    with pytest.raises(Refusal, match="bundle extension provenance is incomplete"):
        replay.verify_receipts(manifest)
