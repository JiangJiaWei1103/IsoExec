"""Portable artifact-boundary controls; these do not replace the native SDK gate."""

import base64
import hashlib
import importlib.util
from importlib import metadata
from pathlib import Path
from types import ModuleType

import pytest

from isoexec.runtimes.megatron import compat


def test_mcore_identity_requires_matching_loaded_sources_not_only_distribution_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    modules: dict[str, ModuleType] = {}
    records = []
    for name, relative in (("megatron.core", "megatron/core/__init__.py"),
                           ("megatron.core.fixture", "megatron/core/fixture.py")):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('__version__ = "0.20.0"\ndef probe():\n    pass\n')
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[name] = module
        digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).decode().rstrip("=")
        records.append(f"{relative},sha256={digest},{path.stat().st_size}\n")
    directory = tmp_path / 'megatron_core-0.20.0+b3393bbb0.dist-info'
    directory.mkdir()
    (directory / 'METADATA').write_text('Metadata-Version: 2.1\nName: megatron-core\nVersion: 0.20.0+b3393bbb0\n')
    (directory / 'RECORD').write_text(''.join(records))
    distribution = metadata.Distribution.at(directory)
    monkeypatch.setattr(compat.metadata, 'distribution', lambda _name: distribution)
    original_import = compat.importlib.import_module
    monkeypatch.setattr(compat.importlib, 'import_module',
                        lambda name, package=None: modules[name] if name in modules else original_import(name, package))
    monkeypatch.setattr(compat, 'INVENTORY', (compat.CompatSymbol('probe', 'megatron.core.fixture', 'abi'),))

    result = compat.installed_mcore_provenance()
    assert result['module_version'] == '0.20.0'
    assert result['distribution_version'] == '0.20.0+b3393bbb0'
    assert set(result['modules']) == set(modules)
    core = modules['megatron.core']
    vars(core)['__version__'] = '0.20.0+b3393bbb0'
    assert compat.installed_mcore_provenance()['module_version'] == core.__version__
    for version in ('0.19.0', '0.20.0+anotherbuild'):
        vars(core)['__version__'] = version
        with pytest.raises(ImportError, match='API version differs'):
            compat.installed_mcore_provenance()
    vars(core)['__version__'] = '0.20.0'

    source, spec = core.__file__, core.__spec__
    assert isinstance(source, str) and spec is not None
    shadow = tmp_path / 'shadow.py'
    shadow.write_text(Path(source).read_text())
    core.__file__ = str(shadow)
    spec.origin = str(shadow)
    with pytest.raises(ImportError, match='not hash-owned'):
        compat.installed_mcore_provenance()
    core.__file__, spec.origin = source, source
    Path(source).write_text('__version__ = "0.20.0"\nchanged_source = True\n')
    with pytest.raises(ImportError, match='bytes differ'):
        compat.installed_mcore_provenance()
