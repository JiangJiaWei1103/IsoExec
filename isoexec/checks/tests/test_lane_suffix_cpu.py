"""L0 (CPU) -- every collected test file declares its lane in its name.

THE GATE LANE IS ``pytest isoexec -k cpu``. ``-k`` matches the whole node id, so a file named
``test_flag_channel_reach.py`` is DESELECTED by that lane: the word "cpu" appears nowhere in its
path or its test names. Thirty-three such files held 403 tests that the gate never ran -- among
them the thirty cases written after three flags reached production unchecked, the forty-nine
``pik`` all-reduce branch cases, and the only test of the CUTLASS 4.5.2 pin. They passed when run
directly and were absent from the lane that decides whether a change ships.

This is the mirror of ``test_gpu_battery_manifest_cpu.py``, which guards the other direction: a
battery that pytest does not collect at all. Together they say a test file is either collected and
lane-named, or named in a manifest with a written reason. The failure both refuse is the same one
-- evidence that exists and never runs.

THE THIRD DIRECTION, and the one both of those missed: a file that CLAIMS the CPU lane in its name
and that ``python_files`` never matches. ``*_gpu.py`` is covered, because the GPU manifest
enumerates every one of them; a collected file is covered, because the rule above lane-names it.
A ``*_cpu.py`` that does not begin with ``test_`` is in neither set, and
``test_every_cpu_lane_file_is_collected`` below is what closes that. It was a real hole:
``integrations/skyrl/tests/ray_online_prescore_cpu.py`` sat in the tree as a ``main()`` script with
zero references, the only multi-process Ray-transport witness for ``PrescoreCollector``, collected
by nothing and run by no one. Unlike a ``*_gpu.py`` script, a ``_cpu`` name is a promise that the
file passes on any runner, so there is no reason for one not to be collected -- the rule is
therefore an equality with an exemption list, not a manifest.

WHY A SUFFIX RATHER THAN A MARKER. A marker is applied inside the file, so the file has to be
imported before anyone knows what lane it is in, and a lane selector then has to be a ``-m``
expression that a CPU box cannot evaluate for a module whose import needs CUDA. The suffix is in
the path, which ``-k`` sees without importing anything.

WHAT ``_cpu`` PROMISES: the file passes with no visible CUDA device. What ``_gpu`` promises: it is
expected to skip there. A file that needs a device but is named ``_cpu`` turns the gate red on
every CPU runner, which is loud; the quiet direction -- the one this test exists for -- is the
CPU-only file that no lane selects.
"""

from __future__ import annotations

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]

#: Globs pytest collects, from ``python_files`` in ``pyproject.toml``. Kept in sync by
#: ``test_the_scan_matches_the_configured_python_files``.
_COLLECTED_GLOBS = ("test_*.py", "*_test.py")

#: Collected test files that still carry no lane suffix, each with the reason it was left. Not an
#: exemption from the rule -- ``test_every_collected_test_file_names_its_lane`` still requires
#: every file to be suffixed or listed here, so a file cannot lose its lane by being forgotten,
#: only by being written down.
#:
#: Every entry below is blocked on the same thing: the rename would have to edit a file outside the
#: test tree, and the pass that added this test was scoped to test files.
UNSUFFIXED: dict[str, str] = {
    "isoexec/ops/moe/moe_sm90/tests/test_sm90.py": (
        "GPU-only (skips without SM90). Cited by name in TWIN_PROOFS['moe.expert_mlp.sm90_wgmma_v1'] "
        "in core/registry.py; renaming it means editing that table"
    ),
    "isoexec/ops/moe/moe_sm90/tests/test_integration.py": (
        "GPU-only (skips without SM90). Also cited in TWIN_PROOFS['moe.expert_mlp.sm90_wgmma_v1']"
    ),
    "isoexec/ops/moe/moe_sm90/tests/test_tp8.py": (
        "GPU-only (skips without SM90). Cited by name in moe_sm90/TP8_PERFORMANCE.md, which is not "
        "a test file"
    ),
    "isoexec/ops/norms/norms_sm90/tests/test_sm90.py": (
        "GPU-only (skips without SM90). Cited by name in norms_sm90/reference.py's docstring and in "
        "norms_sm90/README.md, neither of which is a test file"
    ),
}


#: ``*_cpu.py`` files deliberately left uncollected, each with the reason. Empty on purpose: a
#: ``_cpu`` suffix promises the file passes with no CUDA device, so "pytest must not collect it"
#: needs an argument. Shared helpers belong in a ``_name.py`` module (see
#: ``ops/collectives/tests/_gloo_harness.py``), which carries no lane suffix and is not scanned.
UNCOLLECTED_CPU: dict[str, str] = {}


def _cpu_lane_files() -> list[str]:
    """Every ``*_cpu.py`` under ``isoexec/``, repo-relative, sorted."""
    return sorted(
        path.relative_to(_REPO_ROOT).as_posix()
        for path in (_REPO_ROOT / "isoexec").rglob("*_cpu.py")
        if "__pycache__" not in path.parts
    )


def _collected_test_files() -> list[str]:
    """Every file a default ``pytest isoexec`` collects as a test module, repo-relative, sorted."""
    found: set[str] = set()
    for glob in _COLLECTED_GLOBS:
        for path in (_REPO_ROOT / "isoexec").rglob(glob):
            if "__pycache__" in path.parts:
                continue
            found.add(path.relative_to(_REPO_ROOT).as_posix())
    return sorted(found)


def test_every_collected_test_file_names_its_lane():
    on_disk = _collected_test_files()
    # A near-empty scan would mean the WALK broke -- a moved tree, a changed glob -- not that the
    # tree is clean. The count is a floor, not an equality.
    assert len(on_disk) >= 250, f"only {len(on_disk)} test files found; the scan is probably wrong"

    unnamed = [p for p in on_disk if not p.endswith(("_cpu.py", "_gpu.py")) and p not in UNSUFFIXED]
    assert not unnamed, (
        "test files with no lane suffix, which `pytest -k cpu` therefore deselects and no lane "
        f"runs: {unnamed}. Rename each to `_cpu.py` (passes with no CUDA device) or `_gpu.py`, "
        "with `git mv`, and update the references to it. If a rename is blocked, add it to "
        "UNSUFFIXED with the reason."
    )


def test_every_cpu_lane_file_is_collected():
    """A file named ``_cpu`` that ``python_files`` never matches runs in no lane at all."""
    on_disk = _cpu_lane_files()
    assert len(on_disk) >= 250, f"only {len(on_disk)} `_cpu.py` files found; the scan is probably wrong"

    collected = set(_collected_test_files())
    uncollected = [p for p in on_disk if p not in collected and p not in UNCOLLECTED_CPU]
    assert not uncollected, (
        "files claim the CPU lane in their name but pytest's `python_files` "
        f"{list(_COLLECTED_GLOBS)} never matches them, so no lane runs them: {uncollected}. "
        "Rename each to `test_*_cpu.py` with `git mv` and give it real test functions (a `main()` "
        "script is not collected even once the name matches), or add it to UNCOLLECTED_CPU with "
        "the reason it must stay out."
    )


def test_uncollected_cpu_list_has_no_stale_entries():
    """An entry that outlived its file would quietly re-license the next uncollected file."""
    on_disk = set(_cpu_lane_files())
    stale = sorted(p for p in UNCOLLECTED_CPU if p not in on_disk)
    assert not stale, f"UNCOLLECTED_CPU names files that are gone or already renamed: {stale}"
    for path, reason in UNCOLLECTED_CPU.items():
        assert reason.strip(), f"{path} is exempted with no reason"


def test_unsuffixed_list_has_no_stale_entries():
    """An entry that outlived its file would quietly re-license the next unnamed file."""
    on_disk = set(_collected_test_files())
    stale = sorted(p for p in UNSUFFIXED if p not in on_disk)
    assert not stale, f"UNSUFFIXED names files that are gone or already renamed: {stale}"
    for path, reason in UNSUFFIXED.items():
        assert reason.strip(), f"{path} is exempted with no reason"


def test_the_scan_matches_the_configured_python_files():
    """The globs above are a copy of ``python_files``; a change there must reach this file.

    If they drift, this test scans a smaller set than pytest collects and the rule silently stops
    covering whatever the new glob added.
    """
    import tomllib

    with open(_REPO_ROOT / "pyproject.toml", "rb") as handle:
        configured = tomllib.load(handle)["tool"]["pytest"]["ini_options"]["python_files"]
    assert sorted(configured) == sorted(_COLLECTED_GLOBS), (
        f"pyproject's python_files is {configured}, but this file scans {list(_COLLECTED_GLOBS)}"
    )
