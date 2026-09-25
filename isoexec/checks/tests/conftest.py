"""The arch the tree-facing check files in this folder are written against.

Most files here are about the checks themselves over a SYNTHETIC composition (``_fixtures.py``'s
four made-up ops) or over an ``OpTable`` a host assembles, and neither is a function of the live
arch, so this folder cannot take a blanket pin: doing so would state a subject for files that do not
have one. The files that place a real component tree through ``isoexec.nn`` do have one, and
:data:`TREE_COMPOSITION` names them.
"""

from __future__ import annotations

from fnmatch import fnmatch

import pytest

#: The files whose subject is a PLACED COMPONENT TREE -- the ones that read ``_trees.py`` and ask
#: the checks a question about a real ported model rather than about a stand-in:
#: ``test_config_tree_cpu.py``, ``test_state_for_tree_cpu.py`` and
#: ``test_tree_table_invariant_cpu.py``. ``test_tree_accelerator_cpu.py`` matches too and undoes the
#: pin for itself, exactly as ``isoexec/nn/tests/test_accelerator_resolution_cpu.py`` does.
TREE_COMPOSITION = "test_*tree*_cpu.py"


@pytest.fixture(autouse=True)
def _reference_composition(request, monkeypatch):
    """Pin the non-accelerator arch for the :data:`TREE_COMPOSITION` files, and nothing else.

    Their subject is the REFERENCE composition -- the placed tree's slots filled from
    ``ops/reference.py``, the plain-torch statement of each op id, digested and handshaken. Since
    migration step 2 (``docs/nn-component-api.md`` section 9) the tier RESOLVES a real kernel on an
    accelerator, so on a host with a visible CUDA device ``_trees.py`` would place a kernel
    composition and these files would take digests of it -- different digests, under different impl
    ids. Without this pin they would pass only on a machine that happens to have no GPU -- a subject
    nobody stated -- and fail outright on the 8xH100 node they are meant to guard.

    The pin is ``ops/_dispatch.ARCH``, the ONE attribute ``isoexec.nn._resolve.live_arch`` and
    ``_dispatch.selected`` both read, and the same seam ``isoexec/nn/tests/conftest.py`` and
    ``runtimes/eager/tests/test_leaf_plan_pins_cpu.py`` already use.

    It does not HIDE the accelerator, it states which arm of the test this is:
    ``test_tree_accelerator_cpu.py`` beside this file undoes the pin for itself and states the other
    arm -- the same step B invariant over the same ported models, against the INCUMBENT trainer
    table rather than against a hand-written reference composition.
    """
    if not fnmatch(request.path.name, TREE_COMPOSITION):
        return
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
