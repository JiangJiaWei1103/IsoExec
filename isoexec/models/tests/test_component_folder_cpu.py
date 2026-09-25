"""The COMPONENT tier's model-folder surface: ``Model`` plus the folder's own ``import_hf``.

A model folder is data (``config.py``, ``weights.py``, ``profile.py``), and a folder that ships an
``isoexec.nn`` model ships two more names beside them. :func:`isoexec.models.build_component_model`
is the one call that turns a folder NAME -- which is all a deployment states, at whichever door its
host reads (vLLM's ``additional_config``, SGLang's json model overrides, SkyRL's trainer config) --
into a model, so this file is where that surface is asserted rather than in any one host's tests.
"""

from __future__ import annotations

import pytest

from isoexec.schema import sub_tensor_table
from isoexec.models import COMPONENT_FOLDERS, FOLDER_SURFACE, ResolutionError, build_component_model
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.models.qwen3_5_35b_a3b.config import import_hf as incumbent_import

FOLDER = "isoexec.models.qwen3_5_35b_experimental"


def test_a_module_without_the_folder_surface_is_refused_by_name():
    """A folder is ``Model`` plus its own ``import_hf``; anything else refuses before a build."""
    with pytest.raises(ResolutionError, match="not importable"):
        build_component_model("isoexec.models.no_such_folder_experimental", TINY_MOE_HF)
    with pytest.raises(ResolutionError, match="does not export"):
        build_component_model("isoexec.models.dialect", TINY_MOE_HF)
    assert FOLDER_SURFACE == ("Model", "import_hf")


def test_the_folder_builds_the_model_on_meta_through_its_own_importer():
    """Construction registers GLOBAL shapes on meta: no bytes, no device, no op resolved."""
    model = build_component_model(FOLDER, TINY_MOE_HF)
    params = dict(model.named_parameters())
    assert params and all(p.is_meta for p in params.values())
    assert set(params) <= set(sub_tensor_table(incumbent_import(TINY_MOE_HF)))


# -- routing: which folder a CHECKPOINT builds from ------------------------------------------------
#
# The folder is a fact about the checkpoint, not a deployment choice -- the same standing
# `config_for` has always had for the carrier config. These are the routing's obligations.


def test_every_supported_checkpoint_folder_has_a_component_folder():
    """One table, covering the whole supported set. A family with a `config.py` that imports a
    checkpoint and no component folder is a checkpoint this build can route but cannot construct,
    which would surface as an ImportError at a deployment's first build."""
    from isoexec.models import SUPPORTED

    assert set(COMPONENT_FOLDERS) == set(SUPPORTED)


@pytest.mark.parametrize("folder", sorted(COMPONENT_FOLDERS.values()))
def test_every_component_folder_ships_the_folder_surface(folder):
    """The table names modules that exist and export what the component tier builds through."""
    import importlib

    module = importlib.import_module(f"isoexec.models.{folder}")
    missing = [name for name in FOLDER_SURFACE if not hasattr(module, name)]
    assert not missing, f"models/{folder}/ does not export {missing}"


def test_a_checkpoint_routes_to_one_folder_for_both_halves_of_the_model(tmp_path):
    """``component_folder_for`` is the component half of ``_folder_for`` and reads the SAME fact.

    If the two could disagree, a run would carry a carrier ``ModelConfig`` describing one model and
    a tree composing another, and the mcore schedule would cut a pipeline the tensors do not have.
    """
    import json

    from isoexec.models import _folder_for, component_folder_for, raw_config_for

    (tmp_path / "config.json").write_text(json.dumps(TINY_MOE_HF))
    raw = raw_config_for(str(tmp_path))
    assert component_folder_for(raw) == f"isoexec.models.{COMPONENT_FOLDERS[_folder_for(raw)]}"
    assert component_folder_for(raw) == FOLDER


def test_the_path_door_routes_and_builds_in_one_call(tmp_path):
    """``component_model_for(path)`` is ``config_for(path)``'s counterpart: one read of one file."""
    import json

    from isoexec.models import component_model_for

    (tmp_path / "config.json").write_text(json.dumps(TINY_MOE_HF))
    model = component_model_for(str(tmp_path))
    assert type(model) is type(build_component_model(FOLDER, TINY_MOE_HF))
    assert all(p.is_meta for p in model.parameters())


def test_a_checkpoint_no_folder_claims_refuses_rather_than_guessing(tmp_path):
    import json

    from isoexec.models import component_model_for

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 4096}))
    with pytest.raises(ResolutionError, match="no model folder claims this checkpoint"):
        component_model_for(str(tmp_path))


def test_a_directory_with_no_config_refuses_by_path(tmp_path):
    from isoexec.models import component_model_for, raw_config_for

    with pytest.raises(ResolutionError, match="no config.json at"):
        raw_config_for(str(tmp_path))
    with pytest.raises(ResolutionError, match="no config.json at"):
        component_model_for(str(tmp_path))
