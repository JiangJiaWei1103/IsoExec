"""The arch the tree-facing check files in this folder are written against.

Most files here are about the checks themselves over a SYNTHETIC composition (``_fixtures.py``'s
four made-up ops) or over an ``OpTable`` a host assembles, and neither is a function of the live
arch, so this folder cannot take a blanket pin: doing so would state a subject for files that do not
have one. The files that place a real component tree through ``isoexec.nn`` do have one, and
:data:`TREE_COMPOSITION` names them.
"""

from __future__ import annotations

from isoexec.ops.tests._arch_pin import reference_composition_for

#: The files whose subject is a PLACED COMPONENT TREE -- the ones that read ``_trees.py`` and ask
#: the checks a question about a real ported model rather than about a stand-in:
#: ``test_config_tree_cpu.py``, ``test_state_for_tree_cpu.py`` and
#: ``test_tree_table_invariant_cpu.py``. ``test_tree_accelerator_cpu.py`` matches too and undoes the
#: pin for itself, exactly as ``isoexec/nn/tests/test_accelerator_resolution_cpu.py`` does.
TREE_COMPOSITION = "test_*tree*_cpu.py"

#: Applied to the :data:`TREE_COMPOSITION` files and nothing else; the rest of this folder is
#: about the checks over a synthetic composition and has no live-arch subject.
_reference_composition = reference_composition_for(TREE_COMPOSITION)
