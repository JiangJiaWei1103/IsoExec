"""Explicit installed-artifact provenance, separate from semantic graph capture."""

from __future__ import annotations

from dataclasses import dataclass
import ast
import hashlib
from importlib import metadata
from importlib.util import resolve_name
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any


def artifact_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def package_artifact(module: ModuleType) -> dict[str, Any]:
    """Hash installed package bytes with stable relative names, excluding caches.

    This covers the package artifact, not arbitrary runtime imports outside it.
    Namespace roots must agree when they expose the same relative file name.
    """
    roots = tuple(Path(path) for path in getattr(module, "__path__", ()))
    if not roots:
        filename = getattr(module, "__file__", None)
        if filename is None:
            raise ValueError(f"{module.__name__}: no readable installed package artifact")
        roots = (Path(filename),)
    files: dict[str, str] = {}
    for root in roots:
        selected = sorted(root.rglob("*")) if root.is_dir() else [root]
        for path in selected:
            relative = path.relative_to(root).as_posix() if root.is_dir() else path.name
            if (
                not path.is_file()
                or any(part in ("__pycache__", ".git", ".pytest_cache") for part in path.parts)
                or path.suffix in (".pyc", ".pyo")
            ):
                continue
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            value = digest.hexdigest()
            if relative in files and files[relative] != value:
                raise ValueError(f"{module.__name__}: conflicting namespace artifact {relative}")
            files[relative] = value
    if not files:
        raise ValueError(f"{module.__name__}: installed package artifact is empty")
    return {
        "package": module.__name__,
        "scope": "installed_package_bytes",
        "files": files,
        "sha256": artifact_digest(files),
    }


def dependency_artifacts(roles: tuple[ModuleType, ...], authored_package: str) -> tuple[dict[str, Any], ...]:
    """Record module-level imports/bindings, not dynamic/transitive closure.

    Installed distribution RECORD manifests identify immutable wheel contents.
    Editable/local imports use installed package bytes instead. Native recipe and
    complete toolchain identities are independently supplied by CheckState.
    """
    names: set[str] = set()
    for role in roles:
        filename = getattr(role, "__file__", None)
        if filename is not None and Path(filename).suffix == ".py":
            # Primitive imports have no __module__ attribute. Unconditional
            # module-level declarations supply their provenance. Never infer
            # execution of a nested/type-only import from ambient sys.modules.
            for node in ast.parse(Path(filename).read_text()).body:
                imports = (
                    [alias.name for alias in node.names]
                    if isinstance(node, ast.Import)
                    else (
                        [resolve_name("." * node.level + (node.module or ""), role.__package__ or "")]
                        if isinstance(node, ast.ImportFrom)
                        else []
                    )
                )
                for imported in imports:
                    if imported != authored_package and not imported.startswith(authored_package + "."):
                        names.add(imported.split(".")[0])
        for value in vars(role).values():
            name = value.__name__ if isinstance(value, ModuleType) else getattr(value, "__module__", None)
            if isinstance(name, str) and name != authored_package and not name.startswith(authored_package + "."):
                names.add(name.split(".")[0])
    distributions = metadata.packages_distributions()
    result = []
    for name in sorted(names):
        if name == "builtins" or name in sys.stdlib_module_names:
            result.append({"name": name, "kind": "stdlib", "python": sys.version.split()[0]})
            continue
        candidates = sorted(distributions.get(name, ()))
        needs_source = not candidates
        for candidate in candidates:
            dist = metadata.distribution(candidate)
            direct_url = dist.read_text("direct_url.json")
            editable = bool(direct_url and json.loads(direct_url).get("dir_info", {}).get("editable"))
            record = dist.read_text("RECORD")
            if editable or record is None:
                # A PEP 660 RECORD describes its loader/metadata, not mutable
                # source files. Attest those real package bytes separately.
                needs_source = True
                continue
            result.append(
                {
                    "name": candidate,
                    "kind": "wheel_record",
                    "version": dist.version,
                    "sha256": hashlib.sha256(record.encode()).hexdigest(),
                }
            )
        if needs_source:
            module = sys.modules.get(name)
            if module is None:
                raise ValueError(f"{name}: direct dependency artifact is unavailable")
            result.append({"name": name, "kind": "package_source", "artifact": package_artifact(module)})
    return tuple(result)


@dataclass(frozen=True)
class DefinitionIdentity:
    """Factor definition provenance without claiming a transitive import closure."""

    package_artifact: str
    semantic_graph: str
    component_implementation: str
    dependency_artifacts: str

    def to_dict(self) -> dict[str, str | int]:
        return {
            "schema": 1,
            "package_artifact": self.package_artifact,
            "semantic_graph": self.semantic_graph,
            "component_implementation": self.component_implementation,
            "dependency_artifacts": self.dependency_artifacts,
            "dependency_scope": "direct_module_bindings",
        }

    @property
    def digest(self) -> str:
        return artifact_digest(self.to_dict())


__all__ = ["DefinitionIdentity", "artifact_digest", "package_artifact", "dependency_artifacts"]
