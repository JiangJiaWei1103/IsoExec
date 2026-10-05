"""Definition provenance includes helpers without ambient import heuristics."""

import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from isoexec.model.v2.artifacts import dependency_artifacts


def test_editable_dependency_hashes_source_and_ignores_unexecuted_imports(tmp_path: Path, monkeypatch):
    role = ModuleType("author_fixture.model")
    role.__file__ = str(tmp_path / "model.py")
    role.__package__ = "author_fixture"
    Path(role.__file__).write_text(
        "from typing import TYPE_CHECKING\n"
        "from editable_fixture import COEFFICIENT\n"
        "if TYPE_CHECKING:\n"
        "    import ambient_fixture\n"
    )
    dependency = ModuleType("editable_fixture")
    dependency.__file__ = str(tmp_path / "helper.py")
    Path(dependency.__file__).write_text("COEFFICIENT = 0.5\n")
    monkeypatch.setitem(sys.modules, dependency.__name__, dependency)
    monkeypatch.setattr(
        "isoexec.model.v2.artifacts.metadata.packages_distributions", lambda: {"editable_fixture": ["editable-fixture"]}
    )
    distribution = SimpleNamespace(
        version="1.0",
        read_text=lambda name: {
            "RECORD": "editable_loader.pth,unchanged,10\n",
            "direct_url.json": json.dumps({"dir_info": {"editable": True}}),
        }.get(name),
    )
    monkeypatch.setattr("isoexec.model.v2.artifacts.metadata.distribution", lambda name: distribution)
    initial = dependency_artifacts((role,), "author_fixture")
    assert initial[0]["kind"] == "package_source"
    # Identical roles see identical provenance regardless of other callers'
    # loaded modules. A type-only import was never an executed dependency.
    monkeypatch.setitem(sys.modules, "ambient_fixture", ModuleType("ambient_fixture"))
    assert dependency_artifacts((role,), "author_fixture") == initial
    Path(dependency.__file__).write_text("COEFFICIENT = 0.75\n")
    assert dependency_artifacts((role,), "author_fixture") != initial
