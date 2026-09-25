"""The arch this model folder's proofs are written against.

Every file here places ``models/qwen3_5_35b_experimental``'s composed model and compares it
against the incumbent ``qwen3_5_35b_a3b`` composition over the plain-torch reference table.
The fixture below pins the arch that makes that the composition under test.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _reference_composition(monkeypatch):
    """This folder's subject is the REFERENCE composition -- every op filled from
    ``ops/reference.py``, the plain-torch statement of each op id. Since migration step 2
    (``docs/nn-component-api.md`` section 9) the tier RESOLVES a real kernel on an accelerator, so
    on a host with a visible CUDA device these files would be comparing the sm90 kernels against
    the plain-torch oracle. Without this pin the whole folder would pass only on a machine that
    happens to have no GPU -- a subject nobody stated -- and fail outright on the 8xH100 node these
    proofs are meant to guard.

    The pin is ``ops/_dispatch.ARCH``, the ONE attribute ``isoexec.nn._resolve.live_arch`` and
    ``_dispatch.selected`` both read, and the same seam
    ``runtimes/eager/tests/test_leaf_plan_pins_cpu.py`` already uses.

    It does not HIDE the accelerator, it states which arm of the test this is:
    ``isoexec/checks/tests/test_tree_accelerator_cpu.py`` undoes the pin for itself and places THESE
    models at the arch this pin removes, against the incumbent trainer table for the same config.
    """
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
