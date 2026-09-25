"""L0 (CPU) -- the house rule: no ``os.environ`` in ``checks/`` outside ``toolchain.py``.

A check that reads ambient environment is comparing something other than what it claims to. The one
module that may is :mod:`~..toolchain`, because the process switches ARE what it compares; it reports
them and never branches on them.

AST, not grep: a string containing "os.environ" is not a read, and ``from os import environ`` is.
"""

from __future__ import annotations

import ast
import os

CHECKS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALLOWED = frozenset({"toolchain.py"})
_ENV_NAMES = frozenset({"environ", "getenv", "environb"})


def _env_reads(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=path)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _ENV_NAMES:
            if isinstance(node.value, ast.Name) and node.value.id == "os":
                hits.append(f"line {node.lineno}: os.{node.attr}")
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            for alias in node.names:
                if alias.name in _ENV_NAMES:
                    hits.append(f"line {node.lineno}: from os import {alias.name}")
    return hits


def test_only_toolchain_reads_the_environment():
    # The detector, not the walk, is the thing that can go quiet: `_env_reads` only recognizes
    # `os.environ`/`os.getenv` spelled as an attribute of a Name literally called `os`, so a module
    # doing `import os as _os` would scan clean. `test_toolchain_does_read_it` below is what keeps
    # the detector honest; this asserts the walk had files to give it.
    scanned = [n for n in sorted(os.listdir(CHECKS_DIR)) if n.endswith(".py") and n not in ALLOWED]
    assert len(scanned) > 5, f"only {len(scanned)} checks/ modules were scanned: {scanned}"
    offenders = {}
    for name in sorted(os.listdir(CHECKS_DIR)):
        if not name.endswith(".py") or name in ALLOWED:
            continue
        hits = _env_reads(os.path.join(CHECKS_DIR, name))
        if hits:
            offenders[name] = hits
    assert not offenders, (
        f"checks/ modules reading the environment outside toolchain.py: {offenders}. "
        f"A check that reads ambient env is not comparing what it says it compares."
    )


def test_toolchain_does_read_it():
    """The allowance is load-bearing, not vestigial: if this stops being true, drop the exception."""
    assert _env_reads(os.path.join(CHECKS_DIR, "toolchain.py"))
