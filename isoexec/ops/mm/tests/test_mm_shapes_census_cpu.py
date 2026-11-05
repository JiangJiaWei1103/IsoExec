"""Require each checkpoint's GEMM census to come from its own model folder.
The generic census module must not hard-code a model profile."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from isoexec.models.v1.registry import ResolutionError, config_for, gemm_census_for
from isoexec.ops.mm import mm_shapes

def _checkpoint(tmp_path: Path, name: str, raw: dict) -> str:
    """A directory shaped like a checkpoint: `config.json` is the whole entry condition."""
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    return str(d)


@pytest.fixture
def unpublished_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """A checkpoint whose publishing folder ships no `profile.py` (`qwen3_5_9b`)."""
    from isoexec.models.v1 import registry as models
    from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF

    monkeypatch.setattr(models, "_folder_for_config", lambda config: "qwen3_5_9b")
    return _checkpoint(tmp_path, "unpublished", TINY_MOE_HF)


@pytest.fixture
def qwen35_moe_path(tmp_path: Path) -> str:
    from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF

    return _checkpoint(tmp_path, "qwen35_moe", TINY_MOE_HF)


def test_a_folder_without_a_profile_is_refused_not_given_qwen35s_census(unpublished_path):
    """THE BUG. Before M6.4 this returned Qwen3.5's `attn.qkv`/`mlp.fc1`/`lm_head` sites for any model."""
    with pytest.raises(ResolutionError) as excinfo:
        mm_shapes.census_for(unpublished_path, 1, 1)
    message = str(excinfo.value)
    assert "qwen3_5_9b" in message and "profile" in message  # names the folder AND what it owes


def test_the_refusal_is_not_an_empty_census(unpublished_path):
    """An empty census reads as "this model runs no dense GEMMs", which is the same wrong answer
    with the evidence deleted. `census_union` must propagate, not swallow into `{}`."""
    with pytest.raises(ResolutionError):
        mm_shapes.census_union(unpublished_path, (1, 2), (1, 2))


def test_the_publishing_folder_still_answers_for_its_own_family(qwen35_moe_path):
    sites = mm_shapes.census_for(qwen35_moe_path, 1, 1)
    names = {s.name for s in sites}
    assert {"attn.qkv", "moe.router", "lm_head"} <= names  # MoE sites: qwen35's profile answered
    assert sites == gemm_census_for(config_for(qwen35_moe_path), tp=1, etp=1)


def test_tp_still_shards_the_sharded_sites(qwen35_moe_path):
    """Dispatch changed, derivation did not: `(tp, etp)` still reach the folder's census."""
    at1 = {s.name: s for s in mm_shapes.census_for(qwen35_moe_path, 1, 1)}
    at2 = {s.name: s for s in mm_shapes.census_for(qwen35_moe_path, 2, 2)}
    assert at2["attn.qkv"].N == at1["attn.qkv"].N // 2
    assert at2["moe.router"].N == at1["moe.router"].N  # axis="none": unsharded either way


def test_coverage_banner_names_the_refusal_instead_of_inventing_coverage(unpublished_path, capsys, monkeypatch):
    monkeypatch.setattr(mm_shapes, "_LIVE", None, raising=False)
    mm_shapes.set_live_context(model_path=unpublished_path, tp=1, etp=1, side="TRAINER")
    try:
        mm_shapes.report_install_coverage("MM_CUBLASLT", lambda key: True, flag="ISOEXEC_MM_CUBLASLT")
    finally:
        mm_shapes._LIVE = None
    out = capsys.readouterr().out
    assert "no census" in out and "ResolutionError" in out and "qwen3_5_9b" in out
    assert "sites covered" not in out  # never reports coverage against another model's sites


def test_mm_shapes_names_no_model_folder():
    """The structural half: `ops/` may ask the model tier, and may not know its folder names."""
    src = Path(mm_shapes.__file__).read_text(encoding="utf-8")
    from isoexec.models.v1.registry import SUPPORTED

    named = sorted(folder for folder in SUPPORTED if folder in src)
    assert named == [], f"mm_shapes.py names model folder(s) {named}; dispatch belongs in models/"
