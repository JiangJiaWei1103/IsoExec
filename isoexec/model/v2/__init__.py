"""Transitional import path for ``isoexec.models``; the modules now live in ``isoexec.frontend``.

Delete ``isoexec/model`` once ``isoexec.models`` imports ``isoexec.frontend`` directly
(``models/__init__.py``, ``models/v2/__init__.py``, ``models/v2/qwen2_moe/tests``).
"""

from isoexec.frontend.source import ModelSource, ModelSourceError

__all__ = ["ModelSource", "ModelSourceError"]
