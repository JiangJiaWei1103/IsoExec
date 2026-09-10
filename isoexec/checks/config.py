"""Check 1 -- the config digest.

Two processes that resolved different model configs are not running the same model, whatever their
kernels agree about. The digest is a pure function of the config object; nothing here reads the
environment, a file, or a runtime.

**The M3 seam, taken.** M6 wrote this module against schema 3's ``schema/canonical.canonical_json``
and recorded that at the M3 merge its body would become ``from ..schema.digest import
config_digest``. M3 landed ``schema/digest.py`` -- ``config_json(cfg)`` is
canonical sorted model JSON (with the explicit legacy defaults documented there),
and ``config_digest`` is its sha256 -- and deleted
``schema/canonical.py``, so that is what this module now re-exports. Nothing else in ``checks/``
moved: ``config_digest`` is the only name the handshake imports, and it still means "one digest over
the whole config", not schema 3's three projections.
"""

from __future__ import annotations

from ..schema.digest import config_digest

__all__ = ["config_digest"]
