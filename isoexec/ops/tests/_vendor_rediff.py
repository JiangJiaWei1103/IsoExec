"""The machinery the three vendored-copy re-diffs share.

kernel-ownership.md §4: *"the copy must carry provenance (upstream commit) and a scheduled re-diff,
or it rots the way every fork does. Assign that re-diff an owner and a trigger [...] otherwise
'scheduled' means 'never'."*

``ops/mm`` (vLLM's batch-invariant kernels), ``ops/attention/rope_sm90`` (mcore's stock RoPE) and
``ops/attention`` (mcore's output gate) each vendor upstream source, and each re-diff asks the same
three questions in the same way: is the copy still a copy, has upstream moved, is every recorded
substitution still faithful. Three transcriptions of one AST slicer, one pytest shim and one script
runner is three places for the slicer to drift -- and a re-diff whose two sides are sliced
differently compares nothing.

WHY THE PYTEST SHIM. The environment that HAS the wheel to diff against (the GPU runtime venv) is
not the one that has pytest. Each re-diff is therefore runnable as a plain script -- ``python -m
isoexec.ops.mm.tests.test_mm_vendor_provenance_cpu`` -- and ``run_as_script`` below is that runner.
One copy of each check, two ways to run it.

WHAT A FAILURE MEANS. Never that anything is broken: our bits are frozen and gated by the
``*_biteq_gpu.py`` batteries. It means upstream changed something we froze, and somebody must
decide whether to take the change or record why we are staying put. Editing the recorded digests
alone is never the fix.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import pathlib

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover -- the runtime venv has the wheels but no pytest

    class _PytestShim:
        class _Skipped(Exception):
            pass

        Skipped = _Skipped

        @staticmethod
        def skip(reason):
            raise _PytestShim._Skipped(reason)

        @staticmethod
        def importorskip(name):
            try:
                return importlib.import_module(name)
            except Exception as e:  # noqa: BLE001
                raise _PytestShim._Skipped(f"{name}: {e}") from e

    pytest = _PytestShim()  # type: ignore[assignment]


def _digest(lines, node) -> str:
    """sha256 of a def's DECORATED source text.

    Decorators are included on purpose: ``@triton.jit(launch_metadata=...)`` and ``@jit_fuser`` are
    part of the function, not commentary -- the second is what makes the schedule inductor's rather
    than ATen's.
    """
    first = min([d.lineno for d in node.decorator_list] + [node.lineno])
    return hashlib.sha256(("\n".join(lines[first - 1 : node.end_lineno]) + "\n").encode()).hexdigest()


def function_digests(path: pathlib.Path, names) -> dict:
    """``{name: digest}`` for each named top-level function of ``path``."""
    text = path.read_text()
    lines = text.split("\n")
    return {
        node.name: _digest(lines, node)
        for node in ast.parse(text).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names
    }


def method_digests(path: pathlib.Path, dotted_names) -> dict:
    """``{"Class.method": digest}`` for each named method of ``path``.

    Both sides are sliced at the SAME indentation, which is why a vendored method is held on a shim
    class instead of being lifted to module level.
    """
    text = path.read_text()
    lines = text.split("\n")
    want = {tuple(n.split(".", 1)) for n in dotted_names}
    out = {}
    for node in ast.parse(text).body:
        if not isinstance(node, ast.ClassDef):
            continue
        for sub in node.body:
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and (node.name, sub.name) in want:
                out[f"{node.name}.{sub.name}"] = _digest(lines, sub)
    return out


def skip_without(project: str, exc: BaseException) -> None:
    """The standard skip. It says what went unchecked, because a skip here is not a pass."""
    pytest.skip(
        f"{project} not importable ({type(exc).__name__}: {exc}); the re-diff needs the installed "
        f"wheel. This SKIP is not a pass -- it must run wherever {project} is installed."
    )


def assert_provenance_record_is_complete(V, *, upstream_module, keys, holder_key=None) -> None:
    """A copy that cannot name its origin cannot be re-diffed."""
    p = V.provenance()
    for key in keys:
        assert p.get(key), f"provenance is missing {key!r}"
    assert p["module"] == upstream_module
    assert p["symbols"], "no symbols recorded"
    holder = V if holder_key is None else getattr(V, p[holder_key])
    for dotted in p["symbols"]:
        # A method is recorded as "Class.method"; the holder is the class in that case.
        assert hasattr(holder, dotted.split(".", 1)[-1]), f"{dotted} is recorded as vendored but is not defined"


def assert_copy_matches_recorded_digests(V, *, battery: str) -> None:
    """Nobody has edited the copy.

    This is the leg the other two cannot see, and the one that needs no wheel: an edit applied to
    OUR copy would look like agreement to a check that only asks whether upstream moved.
    """
    recorded = V.provenance()["symbols"]
    actual = V.source_digests()
    assert set(actual) == set(recorded), (
        f"vendored symbol set changed: missing={sorted(set(recorded) - set(actual))} "
        f"extra={sorted(set(actual) - set(recorded))}"
    )
    moved = sorted(k for k in recorded if recorded[k] != actual[k])
    assert not moved, (
        f"the vendored copy no longer matches its recorded digests -- somebody edited a VERBATIM "
        f"copy: {moved}. If the edit is intended it is no longer a copy; re-derive the provenance "
        f"and re-run {battery} before recording new digests."
    )


def assert_upstream_has_not_moved(V, *, upstream, actual, what: str, installed: str, rerun: str) -> None:
    """The re-diff proper: upstream's source is still what we froze.

    ``actual`` is the caller's slice of the installed file, taken with ``function_digests`` or
    ``method_digests`` so both sides are sliced the same way. It fails LOUDLY and names the symbols
    and both commits, because upstream moving is an event somebody has to look at rather than a
    silent divergence.
    """
    p = V.provenance()
    recorded = p["symbols"]

    missing = sorted(set(recorded) - set(actual))
    assert not missing, (
        f"upstream {upstream.__name__} no longer defines {missing}. The vendored copy is unaffected "
        f"-- that is what vendoring bought -- but what we froze has been renamed or removed "
        f"upstream, and the binding's provenance should be re-read. Recorded commit {p['commit']}."
    )

    moved = sorted(k for k in recorded if actual[k] != recorded[k])
    assert not moved, (
        f"UPSTREAM MOVED. {len(moved)} of {len(recorded)} {what} changed since the copy was taken: "
        f"{moved}.\n"
        f"  vendored from : {p['version']} ({p['commit']})\n"
        f"  installed now : {installed}\n"
        f"  {p['url']}\n"
        "Nothing is broken -- our bits are frozen and gated. This is the decision point vendoring "
        f"exists to create: take the change (re-extract, bump _VENDORED_FROM, re-run {rerun}), or "
        "record in kernel-ownership.md why we are staying put. Editing the digests alone is never "
        "the fix."
    )


def installed_version(distribution: str) -> str:
    import importlib.metadata

    try:
        return importlib.metadata.version(distribution)
    except Exception:  # noqa: BLE001
        return "?"


def run_as_script(namespace: dict) -> int:
    """Run every ``test_*`` in ``namespace`` without pytest, and return a process exit code."""
    import traceback

    tests = [v for k, v in sorted(namespace.items()) if k.startswith("test_") and callable(v)]
    failed = []
    for fn in tests:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            name = type(e).__name__
            if name in ("Skipped", "_Skipped", "OutcomeException") or "skip" in name.lower():
                print(f"SKIP  {fn.__name__}: {e}")
                continue
            failed.append(fn.__name__)
            print(f"FAIL  {fn.__name__}")
            traceback.print_exc()
    print(f"\nRESULT: {'FAIL ' + str(failed) if failed else 'PASS'}")
    return 1 if failed else 0
