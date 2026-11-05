"""CPU checks for canonical model-folder discovery and construction. Checkpoint routing must select
one family for both metadata and the meta-built model.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from isoexec.schema import sub_tensor_table
from isoexec.models.v1.registry import SUPPORTED, FOLDER_SURFACE, ResolutionError, build_component_model
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.models.qwen3_5_35b_a3b.config import import_hf as incumbent_import

FOLDER = "isoexec.models.qwen3_5_35b_a3b"


def test_a_module_without_the_folder_surface_is_refused_by_name() -> None:
    """A folder is ``Model`` plus its own ``import_hf``; anything else refuses before a build."""
    with pytest.raises(ResolutionError, match="not importable"):
        build_component_model("isoexec.models.no_such_folder", TINY_MOE_HF)
    with pytest.raises(ResolutionError, match="does not export"):
        build_component_model("isoexec.models.dialect", TINY_MOE_HF)
    assert FOLDER_SURFACE == ("Model", "model_config_from_hf")


def test_the_folder_builds_the_model_on_meta_through_its_own_importer() -> None:
    """Construction registers global shapes on meta: no bytes, no device, no op resolved."""
    model = build_component_model(FOLDER, TINY_MOE_HF)
    params = dict(model.named_parameters())
    assert params and all(p.is_meta for p in params.values())
    assert set(params) <= set(sub_tensor_table(incumbent_import(TINY_MOE_HF)))


#
# The folder is a fact about the checkpoint, not a deployment choice -- the same standing
# `config_for` has always had for the carrier config. These are the routing's obligations.


def test_every_supported_checkpoint_folder_has_a_component_folder() -> None:
    """One table, covering the whole supported set. A family with a `config.py` that imports a
    checkpoint and no component folder is a checkpoint this build can route but cannot construct,
    which would surface as an ImportError at a deployment's first build."""
    from isoexec.models.v1.registry import SUPPORTED

    assert len(SUPPORTED) == len(set(SUPPORTED))


@pytest.mark.parametrize("folder", sorted(SUPPORTED))
def test_every_component_folder_ships_the_folder_surface(folder: str) -> None:
    """The table names modules that exist and export what the component tier builds through."""
    import importlib

    module = importlib.import_module(f"isoexec.models.{folder}")
    missing = [name for name in FOLDER_SURFACE if not hasattr(module, name)]
    assert not missing, f"models/{folder}/ does not export {missing}"
    versioned = importlib.import_module(f"isoexec.models.v1.{folder}")
    for name in FOLDER_SURFACE:
        assert getattr(versioned, name) is getattr(module, name), (folder, name)


def test_a_checkpoint_routes_to_one_folder_for_both_halves_of_the_model(tmp_path: Path) -> None:
    """``component_folder_for`` is the component half of ``_folder_for`` and reads the same fact.

    If the two could disagree, a run would carry a carrier ``ModelConfig`` describing one model and
    a tree composing another, and the mcore schedule would cut a pipeline the tensors do not have.
    """
    import json

    from isoexec.models.v1.registry import _folder_for, component_folder_for, raw_config_for

    (tmp_path / "config.json").write_text(json.dumps(TINY_MOE_HF))
    raw = raw_config_for(str(tmp_path))
    assert component_folder_for(raw) == f"isoexec.models.{_folder_for(raw)}"
    assert component_folder_for(raw) == FOLDER


def test_the_path_door_routes_and_builds_in_one_call(tmp_path: Path) -> None:
    """``component_model_for(path)`` is ``config_for(path)``'s counterpart: one read of one file."""
    import json

    from isoexec.models.v1.registry import component_model_for
    from isoexec.models import v1

    (tmp_path / "config.json").write_text(json.dumps(TINY_MOE_HF))
    model = component_model_for(str(tmp_path))
    assert type(model) is type(build_component_model(FOLDER, TINY_MOE_HF))
    assert all(p.is_meta for p in model.parameters())
    assert v1.component_folder_for(TINY_MOE_HF) == "isoexec.models.v1.qwen3_5_35b_a3b"
    versioned = v1.component_model_for(str(tmp_path))
    assert type(versioned) is type(model)
    assert all(p.is_meta for p in versioned.parameters())
    assert [(name, p.shape, p.dtype) for name, p in versioned.named_parameters()] == [
        (name, p.shape, p.dtype) for name, p in model.named_parameters()
    ]


def test_a_checkpoint_no_folder_claims_refuses_rather_than_guessing(tmp_path: Path) -> None:
    import json

    from isoexec.models.v1.registry import component_model_for

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 4096}))
    with pytest.raises(ResolutionError, match="no model folder claims this checkpoint"):
        component_model_for(str(tmp_path))


def test_a_directory_with_no_config_refuses_by_path(tmp_path: Path) -> None:
    from isoexec.models.v1.registry import component_model_for, raw_config_for

    with pytest.raises(ResolutionError, match="no config.json at"):
        raw_config_for(str(tmp_path))
    with pytest.raises(ResolutionError, match="no config.json at"):
        component_model_for(str(tmp_path))
