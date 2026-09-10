"""L0 (CPU) -- every twin class is a claim backed by a battery that exists.

``ImplSpec`` already refuses a ``twin_class`` with no ``TWIN_PROOFS`` entry, so what is left to
check is the other direction: the paths TWIN_PROOFS names are real files, and no class with more
than one declared member is missing its proof.
"""

from __future__ import annotations

import os

from isoexec.core.registry import TWIN_PROOFS
from isoexec.core.registry_build import build_registry

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[os.pardir] * 3))


def test_every_named_battery_exists():
    missing = [
        path for paths in TWIN_PROOFS.values() for path in paths if not os.path.isfile(os.path.join(_REPO_ROOT, path))
    ]
    assert not missing, f"TWIN_PROOFS names files that do not exist: {missing}"


def test_every_class_names_at_least_one_battery():
    assert all(TWIN_PROOFS[name] for name in TWIN_PROOFS)


def test_every_multi_member_class_has_a_proof():
    registry = build_registry()
    members: dict[str, list[str]] = {}
    for op in registry.ops.values():
        for impl in op.impls.values():
            if impl.twin_class:
                members.setdefault(impl.twin_class, []).append(f"{op.name}:{impl.impl_id}")
    unproven = {name: ms for name, ms in members.items() if len(ms) > 1 and not TWIN_PROOFS.get(name)}
    assert not unproven, f"twin classes with more than one member and no battery: {unproven}"
