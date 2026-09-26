"""The one pin every "reference composition" proof needs, and the reason it is not optional.

A proof whose subject is the REFERENCE composition -- every op filled from ``ops/reference.py``,
the plain-torch statement of each op id -- is only stating that subject while the tier resolves the
reference. The tier RESOLVES A REAL KERNEL ON AN ACCELERATOR, so on a host with a visible CUDA
device those files compare the sm90 kernels against the plain-torch oracle: a different claim, one
nobody wrote, and on the 8xH100 node these proofs guard it fails outright. Unpinned, they pass only
on a machine that happens to have no GPU.

THE PIN IS ONE ATTRIBUTE: ``ops/_dispatch.ARCH``, which ``isoexec.nn._resolve.live_arch`` and
``_dispatch.selected`` both read, so nothing can be half pinned. It does not HIDE the accelerator;
it states which arm of the test this is. ``isoexec/nn/tests/test_accelerator_resolution_cpu.py``
and ``isoexec/checks/tests/test_tree_accelerator_cpu.py`` undo the pin for themselves and state the
other arm, where the expected value is the INCUMBENT trainer table rather than the reference.

Thirteen folders and files wrote this fixture out by hand. The failure mode of a copy going missing
is SILENCE -- the file still collects and still passes on a CPU box -- so the pin lives here once
and each folder imports it. A folder conftest that imports nothing pins nothing, which is why every
conftest that had this fixture still has a line for it.
"""

from __future__ import annotations

from fnmatch import fnmatch

import pytest


def pin_reference_arch(monkeypatch) -> str:
    """Point ``ops/_dispatch.ARCH`` at the non-accelerator arch for the caller's scope."""
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
    return NON_ACCELERATOR_ARCH


@pytest.fixture(autouse=True)
def _reference_composition(monkeypatch):
    """Per test. Import this into a conftest to pin a whole folder."""
    pin_reference_arch(monkeypatch)


@pytest.fixture(scope="module", autouse=True)
def _reference_composition_module():
    """Per module, for files that place their trees once in a module-scoped fixture.

    A function-scoped pin would be undone before the module-scoped fixture that needs it ever ran,
    which is not a pin.
    """
    with pytest.MonkeyPatch.context() as mp:
        pin_reference_arch(mp)
        yield


def reference_composition_for(pattern: str):
    """An autouse fixture pinning only the files of a folder whose names match ``pattern``.

    Some folders hold both kinds of file. ``runtimes/tests/`` is mostly about the INCUMBENT
    sharder, which resolves nothing through ``isoexec.nn``; ``checks/tests/`` is mostly about the
    checks over a synthetic composition. Neither is a function of the live arch, so a blanket pin
    would state a subject for files that do not have one.
    """

    @pytest.fixture(autouse=True)
    def _reference_composition(request, monkeypatch):
        if fnmatch(request.path.name, pattern):
            pin_reference_arch(monkeypatch)

    return _reference_composition
