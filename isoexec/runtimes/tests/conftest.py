"""The arch the nn-vs-incumbent placement-parity files in this folder are written against.

Most files here are about the INCUMBENT sharder, which resolves nothing through ``isoexec.nn`` and
is a function of the live arch nowhere, so this folder cannot take a blanket pin: doing so would
state a subject for files that do not have one. The three that compare the nn tier against the
sharder do have one, and :data:`NN_REFERENCE_PARITY` names them.
"""

from __future__ import annotations

from isoexec.ops.tests._arch_pin import reference_composition_for

#: The files whose subject is the nn tier's REFERENCE composition. They live under ``runtimes/``
#: rather than ``nn/`` only because the comparison crosses the tier edge and ``nn -> runtimes`` is
#: forbidden (``checks/lint.py``); what they place and compare is an ``isoexec.nn`` component.
NN_REFERENCE_PARITY = "test_nn_*placement_parity_cpu.py"

#: Applied to the :data:`NN_REFERENCE_PARITY` files and nothing else; the rest of this folder is
#: about the INCUMBENT sharder, which resolves nothing through ``isoexec.nn``.
_reference_composition = reference_composition_for(NN_REFERENCE_PARITY)
