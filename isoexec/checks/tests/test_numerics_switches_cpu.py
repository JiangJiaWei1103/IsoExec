"""L0 (CPU) -- the numerics-switch table is derived from the READS, not from intent.

Check 3 can only compare what it enumerates. Its enumeration used to be a 20-name literal in
``checks/toolchain.py`` pinned against ``core/flags.FLAGS``, and ``FLAGS`` is hand-maintained: the
vendored FLA's own switches (``FLA_USE_TMA``, ``FLA_TRIL_PRECISION``, ``USE_DEFAULT_FLA_NORM``,
``GDN_RECOMPUTE_SUPPRESS_LEVEL``) appear in neither, and each of them selects a different kernel. Two
processes on one commit with different environments produced different bits and every check passed.

So the rule is inverted here: every ``os.environ`` / ``os.getenv`` key read anywhere under ``ops/``
or ``runtimes/`` -- the tree where a read can select a kernel, a schedule, a leaf plan or an admitted
shape -- must be classified in ``core/flags.py``, as COMPARED (``NUMERICS_SWITCHES``) or as
side-local-with-a-reason (``SIDE_LOCAL_SWITCHES``). A new knob on a numerics path fails this test
until someone says which it is.

AST-only: no module under ``ops/`` or ``runtimes/`` is imported (most need a GPU, vLLM or SGLang).
"""

from __future__ import annotations

import ast
import os

from isoexec.core import flags

ISOEXEC_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#: The tree a read can select numerics from. ``core/``, ``debug/`` and the gates are deliberately out:
#: they read environment to decide what to RUN, not what a kernel does.
NUMERICS_ROOTS = ("ops", "runtimes", "common")


def _string_constants(tree: ast.AST) -> dict[str, str]:
    """``{name: value}`` for every ``NAME = "literal"`` in the module, at module or class level.

    Half the numerics knobs are not read through a literal. ``ops/gdn/gdn_sm90/gdn_ops.py`` writes
    ``_NATIVE_CONV_ENV = "ISOEXEC_GDN_NATIVE_CONV"`` and reads ``os.environ.get(_NATIVE_CONV_ENV)``;
    a scanner that only saw literals would report that file as reading nothing, which is the exact
    shape of hole this test exists to close.
    """
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
            value = node.value
        else:
            continue
        if not (isinstance(value, ast.Constant) and isinstance(value.value, str)):
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                out[target.id] = value.value
    return out


def _key_of(node: ast.AST, constants: dict[str, str]) -> str | None:
    """The environment key an expression names: a literal, a module constant, or ``self.ATTR``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    if isinstance(node, ast.Attribute):
        return constants.get(node.attr)
    return None


def _env_reads(path: str) -> set[str]:
    """Keys read from the environment in one file: ``os.environ[...]``,
    ``os.environ.get/pop/setdefault(...)`` and ``os.getenv(...)``, under any module alias, whether
    the key is a literal or a string constant the module defines."""
    with open(path, "r", encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=path)
    constants = _string_constants(tree)
    keys: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if not isinstance(func, ast.Attribute) or func.attr not in ("get", "getenv", "pop", "setdefault"):
                continue
            if not node.args:
                continue
            source = ast.unparse(func.value)
            if "environ" not in source and func.attr != "getenv":
                continue
            key = _key_of(node.args[0], constants)
            if key is not None:
                keys.add(key)
        elif isinstance(node, ast.Subscript):
            if not ast.unparse(node.value).endswith("environ"):
                continue
            key = _key_of(node.slice, constants)
            if key is not None:
                keys.add(key)
    return keys


def _numerics_env_reads() -> dict[str, list[str]]:
    """``{env key: [files]}`` over the production modules of ``ops/`` and ``runtimes/``."""
    found: dict[str, list[str]] = {}
    for root in NUMERICS_ROOTS:
        base = os.path.join(ISOEXEC_DIR, root)
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", "tests"))
            for filename in sorted(filenames):
                if not filename.endswith(".py") or filename.startswith("test_"):
                    continue
                path = os.path.join(dirpath, filename)
                for key in _env_reads(path):
                    found.setdefault(key, []).append(os.path.relpath(path, ISOEXEC_DIR))
    return found


def test_every_numerics_env_read_is_classified():
    table = set(flags.NUMERICS_SWITCHES) | set(flags.SIDE_LOCAL_SWITCHES)
    reads = _numerics_env_reads()
    # `os.walk` over a root that does not exist yields nothing and raises nothing, so a package
    # move or a renamed root would empty this scan silently -- and this test is the only thing
    # forcing a new numerics knob to be classified at all.
    assert reads, "the numerics env scan found no reads; the scan is broken, not the tree clean"
    assert table, "neither switch table names a key; there is nothing to classify against"
    unclassified = {key: sites for key, sites in sorted(reads.items()) if key not in table}
    assert not unclassified, (
        "these environment keys are read on a numerics path and appear in neither "
        "core/flags.NUMERICS_SWITCHES nor core/flags.SIDE_LOCAL_SWITCHES, so check 3 does not "
        f"compare them and two processes can differ in them silently: {unclassified}"
    )


def test_the_two_classes_are_disjoint_and_the_compared_set_is_what_toolchain_reports():
    from isoexec.checks.toolchain import (
        PROCESS_SWITCHES,
        SIDE_LOCAL_SWITCHES,
    )

    assert not (set(flags.NUMERICS_SWITCHES) & set(flags.SIDE_LOCAL_SWITCHES))
    assert set(PROCESS_SWITCHES) == set(flags.NUMERICS_SWITCHES)
    assert set(SIDE_LOCAL_SWITCHES) == set(flags.SIDE_LOCAL_SWITCHES)


def test_every_side_local_exemption_carries_a_reason():
    for name, reason in flags.SIDE_LOCAL_SWITCHES.items():
        assert isinstance(reason, str) and len(reason) > 12, name


def test_the_compared_switches_ride_the_message_and_a_one_sided_value_refuses():
    from isoexec.checks import Refusal
    from isoexec.checks.toolchain import (
        check_toolchain,
        toolchain_fingerprint,
    )

    local = toolchain_fingerprint(host="megatron")
    assert set(flags.NUMERICS_SWITCHES) <= set(local["engine_switches"])
    check_toolchain(local, local)
    peer = {**local, "engine_switches": {**local["engine_switches"], "ISOEXEC_PIK_LEAVES": "4"}}
    try:
        check_toolchain(local, peer)
    except Refusal as refusal:
        assert str(refusal).startswith("toolchain.engine_switches.ISOEXEC_PIK_LEAVES")
    else:
        raise AssertionError("a one-sided numerics switch must refuse")


def test_a_side_local_switch_does_not_refuse():
    from isoexec.checks.toolchain import (
        check_toolchain,
        toolchain_fingerprint,
    )

    local = toolchain_fingerprint(host="megatron")
    peer = {
        **local,
        "engine_switches": {
            **local["engine_switches"],
            "side_local": {**local["engine_switches"]["side_local"], "PIK_CACHE": "/elsewhere"},
        },
    }
    check_toolchain(local, peer)  # a cache path is not a composition


def test_every_compared_switch_has_a_declared_default():
    assert flags.NUMERICS_SWITCHES, "no compared switch; this loop asserts nothing"
    for name in flags.NUMERICS_SWITCHES:
        flag = flags.get(name)
        assert not flag.default_dynamic, name
        assert isinstance(flag.default, str), name


def test_unset_and_explicit_default_compare_equal(monkeypatch):
    from isoexec.checks.toolchain import engine_switches

    name = "PIK_AUTOTUNE_M_BUCKET_FLOOR"
    monkeypatch.delenv(name, raising=False)
    unset = engine_switches(host="eager")
    # Without this the equality below is `{} == {}` the moment the fingerprint stops reporting the
    # key, and "unset and explicit default compare equal" would be proved about a switch nobody
    # reported.
    assert name in unset, f"{name} is not in the switch fingerprint at all; nothing is compared"
    monkeypatch.setenv(name, "1")
    assert unset == engine_switches(host="eager")
