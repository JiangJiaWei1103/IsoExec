"""The arch this model folder's proofs are written against.

Every file here places this folder's composed model and compares it against the incumbent
``glm4_7_flash`` composition over the plain-torch reference table.

The pin is :func:`isoexec.models.tests._ported_arch._reference_composition`, imported here
because importing it into a conftest IS what applies it to the folder.
"""

from __future__ import annotations

from isoexec.models.tests._ported_arch import _reference_composition  # noqa: F401  (autouse here)
