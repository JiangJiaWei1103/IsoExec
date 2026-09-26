"""The arch every proof in ``isoexec/nn/tests/`` is written against.

These files compare the nn tier's composition against ``ops/reference.py`` bit for bit. That
comparison is only defined where the reference is what fills the slots, which is what the imported
fixture pins -- see ``ops/tests/_arch_pin.py`` for what is, and is not, thereby tested.
``test_accelerator_resolution_cpu.py`` undoes the pin for itself and states the other arm.
"""

from __future__ import annotations

from isoexec.ops.tests._arch_pin import _reference_composition  # noqa: F401  (autouse here)
