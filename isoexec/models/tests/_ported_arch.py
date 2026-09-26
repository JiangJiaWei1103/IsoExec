"""The arch the ported model folders' proofs are written against.

The five ``models/*_experimental/tests/`` folders each compare their composed model against the
incumbent composition of the same checkpoint over the plain-torch reference table. That comparison
is only the stated one while the arch is pinned, so the pin is written once here and each folder's
``conftest.py`` imports it.

It is a FIXTURE a conftest has to name, rather than a helper a case could call, because the failure
mode is silence: a folder that lost the pin still collects and still passes on this 8xH100 node,
comparing the sm90 kernels against the plain-torch oracle and proving nothing.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _reference_composition(monkeypatch):
    """The subject is the REFERENCE composition -- every op filled from ``ops/reference.py``, the
    plain-torch statement of each op id.

    The tier RESOLVES a real kernel on an accelerator, so on a host with a visible CUDA device
    these files would be comparing the sm90 kernels against the plain-torch oracle. Without this
    pin the folders would pass only on a machine that happens to have no GPU -- a subject nobody
    stated -- and fail outright on the 8xH100 node these proofs are meant to guard.

    The pin is ``ops/_dispatch.ARCH``, the ONE attribute ``isoexec.nn._resolve.live_arch`` and
    ``_dispatch.selected`` both read, and the same seam
    ``runtimes/eager/tests/test_leaf_plan_pins_cpu.py`` already uses.

    It does not HIDE the accelerator, it states which arm of the test this is:
    ``isoexec/checks/tests/test_tree_accelerator_cpu.py`` undoes the pin for itself and places
    THESE models at the arch this pin removes, against the incumbent trainer table for the same
    config.
    """
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
