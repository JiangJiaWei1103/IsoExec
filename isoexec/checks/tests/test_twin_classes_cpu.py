"""L0 (CPU) -- every twin class is a claim backed by a battery that exists.

``ImplSpec`` already refuses a ``twin_class`` with no ``TWIN_PROOFS`` entry, so what is left to
check is the other direction: local batteries exist, external gates name an immutable
debug snapshot, and no class with multiple members is missing its proof.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import PurePosixPath

import pytest

from isoexec.core.registry import DEBUG_PROOF_REVISION, DEBUG_PROOF_ROOT, TWIN_PROOFS
from isoexec.core.registry_build import build_registry

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[os.pardir] * 3))


@pytest.mark.parametrize("path", sorted({path for paths in TWIN_PROOFS.values() for path in paths}))
def test_every_named_battery_exists(path):
    if not path.startswith(DEBUG_PROOF_ROOT):
        assert os.path.isfile(os.path.join(_REPO_ROOT, path)), path
        return
    relative = path.removeprefix(DEBUG_PROOF_ROOT)
    assert relative.startswith("examples/validation/") and relative.endswith(".py")
    assert ".." not in PurePosixPath(relative).parts
    # Source archives and shallow clones may omit the debug snapshot. Never fetch
    # during CPU tests; the immutable link still identifies the external battery.
    try:
        present = subprocess.run(
            ["git", "-C", _REPO_ROOT, "cat-file", "-e", f"{DEBUG_PROOF_REVISION}^{{commit}}"],
            capture_output=True, check=False,
        )
    except FileNotFoundError:
        pytest.skip("git unavailable; external debug battery is pinned by revision")
    if present.returncode:
        pytest.skip("external debug snapshot absent from this source checkout")
    subprocess.run(
        ["git", "-C", _REPO_ROOT, "cat-file", "-e", f"{DEBUG_PROOF_REVISION}:{relative}"],
        capture_output=True, check=True,
    )


def test_every_class_names_at_least_one_battery():
    # `all()` over an empty mapping is True, and an empty TWIN_PROOFS would ALSO collapse
    # `test_every_named_battery_exists` to zero parametrized cases -- the same emptiness would
    # remove the sibling that might have caught it.
    assert TWIN_PROOFS, "TWIN_PROOFS is empty; no twin class names a battery because there are none"
    assert all(TWIN_PROOFS[name] for name in TWIN_PROOFS)


def test_every_multi_member_class_has_a_proof():
    registry = build_registry()
    members: dict[str, list[str]] = {}
    for op in registry.ops.values():
        for impl in op.impls.values():
            if impl.twin_class:
                members.setdefault(impl.twin_class, []).append(f"{op.name}:{impl.impl_id}")
    # Emptiness here would mean the SCAN found nothing -- a blank registry, or `twin_class`
    # renamed out from under this walk -- not that there is nothing to prove.
    assert registry.ops, "the registry declares no ops; this proof has no subject"
    assert members, "no declared impl carries a twin_class; this proof has no subject"
    unproven = {name: ms for name, ms in members.items() if len(ms) > 1 and not TWIN_PROOFS.get(name)}
    assert not unproven, f"twin classes with more than one member and no battery: {unproven}"
