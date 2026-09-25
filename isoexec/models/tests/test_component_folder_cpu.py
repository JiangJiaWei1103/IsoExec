"""The COMPONENT tier's model-folder surface: ``Model`` plus the folder's own ``import_hf``.

A model folder is data (``config.py``, ``weights.py``, ``profile.py``), and a folder that ships an
``isoexec.nn`` model ships two more names beside them. :func:`isoexec.models.build_component_model`
is the one call that turns a folder NAME -- which is all a deployment states, at whichever door its
host reads (vLLM's ``additional_config``, SGLang's json model overrides, SkyRL's trainer config) --
into a model, so this file is where that surface is asserted rather than in any one host's tests.
"""

from __future__ import annotations

import pytest

from isoexec.common.vocabulary import sub_tensor_table
from isoexec.models import FOLDER_SURFACE, ResolutionError, build_component_model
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
