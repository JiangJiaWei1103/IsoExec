"""The vendored FA3 tree is exactly upstream + PROVENANCE.json's rewrite rules, and complete for the build."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from isoexec.ops.attention.gqa_sm90 import spec
from isoexec.ops.attention.gqa_sm90._extension import FA3_DIR, SOURCES
from isoexec.ops.attention.gqa_sm90.tests import _vendor


def test_provenance_pins_the_commit_spec_states():
    prov = _vendor.load()
    assert prov["upstream"]["commit"] == spec.FA3_COMMIT
    assert prov["upstream"]["license"] == "BSD-3-Clause"


def test_every_vendored_file_matches_its_recorded_hash_and_nothing_else_is_there():
    prov = _vendor.load()
    listed = {_vendor.vendored_name(e["file"]) for e in prov["files"]}
    on_disk = {p.relative_to(FA3_DIR).as_posix() for p in FA3_DIR.rglob("*") if p.is_file()} - {"PROVENANCE.json"}
    assert on_disk == listed
    for entry in prov["files"]:
        data = (FA3_DIR / _vendor.vendored_name(entry["file"])).read_bytes()
        assert _vendor.sha256(data) == entry["vendored_sha256"], entry["file"]
        if not any(r["file"] == entry["file"] for r in prov["rewrite_rules"]):
            assert entry["upstream_sha256"] == entry["vendored_sha256"], f"{entry['file']} must be unmodified"


def test_only_the_operator_namespace_is_rewritten():
    prov = _vendor.load()
    assert {r["file"] for r in prov["rewrite_rules"]} == {"flash_api_stable.cpp"}
    for rule in prov["rewrite_rules"]:
        assert rule["old"].replace("flash_attn_3", "isoexec_gqa_sm90") == rule["new"]


def test_the_include_closure_is_vendored():
    """Every quoted include of a compiled source resolves inside fa3/ or names a CUTLASS/CUDA/torch header."""
    seen, todo = set(), list(SOURCES)
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        path = FA3_DIR / rel
        assert path.is_file(), rel
        for inc in re.findall(r'^\s*#include\s+"([^"]+)"', path.read_text(), re.M):
            local = next((c.resolve() for c in (path.parent / inc, FA3_DIR / inc) if c.is_file()), None)
            if local is not None and FA3_DIR in local.parents:
                todo.append(local.relative_to(FA3_DIR).as_posix())
            else:
                assert inc.startswith(("cutlass/", "cute/", "cub/")), f"{rel} includes {inc}, which is not vendored"


@pytest.mark.skipif(not os.environ.get("ISOEXEC_FA3_UPSTREAM"), reason="set ISOEXEC_FA3_UPSTREAM to a checkout")
def test_regenerating_from_upstream_reproduces_the_tree():
    checkout = Path(os.environ["ISOEXEC_FA3_UPSTREAM"])
    prov = _vendor.load()
    for entry in prov["files"]:
        raw = _vendor.upstream_path(checkout, entry["file"]).read_bytes()
        assert _vendor.sha256(raw) == entry["upstream_sha256"], f"upstream {entry['file']} moved"
        assert _vendor.rewrite(entry["file"], raw, prov["rewrite_rules"]) == \
            (FA3_DIR / _vendor.vendored_name(entry["file"])).read_bytes()
