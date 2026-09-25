"""The arch the nn-vs-incumbent placement-parity files in this folder are written against.

Most files here are about the INCUMBENT sharder, which resolves nothing through ``isoexec.nn`` and
is a function of the live arch nowhere, so this folder cannot take a blanket pin: doing so would
state a subject for files that do not have one. The three that compare the nn tier against the
sharder do have one, and :data:`NN_REFERENCE_PARITY` names them.
"""

from __future__ import annotations

from fnmatch import fnmatch

import pytest

#: The files whose subject is the nn tier's REFERENCE composition. They live under ``runtimes/``
#: rather than ``nn/`` only because the comparison crosses the tier edge and ``nn -> runtimes`` is
#: forbidden (``checks/lint.py``); what they place and compare is an ``isoexec.nn`` component.
NN_REFERENCE_PARITY = "test_nn_*placement_parity_cpu.py"


@pytest.fixture(autouse=True)
def _reference_composition(request, monkeypatch):
    """Pin the non-accelerator arch for the :data:`NN_REFERENCE_PARITY` files, and nothing else.

    Their subject is the REFERENCE composition -- the nn component's slots filled from
    ``ops/reference.py``, compared against the incumbent sharder over the same reference table.
    Since migration step 2 (``docs/nn-component-api.md`` section 9) the tier
    RESOLVES a real kernel on an accelerator, so on a host with a visible CUDA device the two sides
    of the comparison would be the sm90 kernels and the plain-torch oracle. Without this pin these comparisons would pass only on a machine that
    happens to have no GPU -- a subject nobody stated -- and fail outright on the 8xH100 node they
    are meant to guard.

    The pin is ``ops/_dispatch.ARCH``, the ONE attribute ``isoexec.nn._resolve.live_arch`` and
    ``_dispatch.selected`` both read, and the same seam
    ``runtimes/eager/tests/test_leaf_plan_pins_cpu.py`` already uses.

    It does not HIDE the accelerator, it states which arm of the comparison this is:
    ``isoexec/nn/tests/test_accelerator_resolution_cpu.py`` and
    ``isoexec/checks/tests/test_tree_accelerator_cpu.py`` undo the pin for themselves and state the
    other arm, where the expected value is the INCUMBENT trainer table rather than the reference.
    """
    if not fnmatch(request.path.name, NN_REFERENCE_PARITY):
        return
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
