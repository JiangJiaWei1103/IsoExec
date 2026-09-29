"""Pin architecture only for tests that place real component trees."""

from __future__ import annotations

from isoexec.ops.tests._arch_pin import reference_composition_for

# Pin only tests that place component trees; accelerator tests override the pin.
TREE_COMPOSITION = "test_*tree*_cpu.py"

# Applied to the :data:`TREE_COMPOSITION` files and nothing else; the rest of this folder is
# about the checks over a synthetic composition and has no live-arch subject.
_reference_composition = reference_composition_for(TREE_COMPOSITION)
