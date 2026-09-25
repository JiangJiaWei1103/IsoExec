"""The arch every proof in ``isoexec/nn/tests/`` is written against.

These files compare the nn tier's composition against ``ops/reference.py`` bit for bit.
That comparison is only defined where the reference is what fills the slots, which is what
the fixture below pins -- see its docstring for what is, and is not, thereby tested.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _reference_composition(monkeypatch):
    """This folder's subject is the REFERENCE composition -- every op filled from
    ``ops/reference.py``, the plain-torch statement of each op id. Since migration step 2
    (``docs/nn-component-api.md`` section 9) the tier RESOLVES a real kernel on an accelerator, so
    on a host with a visible CUDA device these files would be comparing the sm90 kernels against
    the plain-torch oracle and every bit-equality here would fail. Without this pin the whole folder
    would pass only on a machine that happens to have no GPU -- a subject nobody stated -- and fail
    outright on the 8xH100 node these proofs are meant to guard.

    The pin is ``ops/_dispatch.ARCH``, the ONE attribute ``isoexec.nn._resolve.live_arch`` and
    ``_dispatch.selected`` both read, and the same seam
    ``runtimes/eager/tests/test_leaf_plan_pins_cpu.py`` already uses.

    It does not HIDE the accelerator, it states which arm of the test this is:
    ``isoexec/nn/tests/test_accelerator_resolution_cpu.py`` undoes the pin for itself and asserts
    what the tier resolves at the arch this pin removes -- a real kernel at every op a shipped
    component fills, and a named refusal for every fact nothing serves.
    """
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
