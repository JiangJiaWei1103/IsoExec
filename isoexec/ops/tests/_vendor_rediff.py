"""Shared source slicing, pytest compatibility and script execution for vendored MM, RoPE and gate re-diffs.
Checks compare local copies, upstream symbols and substitutions; failures require review of the source change,
not a digest-only update."""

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
    assert_reviewed_upstreams_are_complete(p)


#: What a reviewed-upstream record must carry: which build was reviewed, what its source hashed to,
#: what was decided and why. ``decision`` is "stay" -- the only decision that leaves a record
#: behind (taking the change re-vendors and replaces the provenance instead).
REVIEWED_UPSTREAM_KEYS = ("version", "commit", "symbols", "decision", "reviewed_on", "reason")


def assert_reviewed_upstreams_are_complete(p: dict) -> None:
    """Each recorded stay-put decision names its build, its digests for every vendored symbol, and a reason."""
    for entry in p.get("reviewed_upstreams", ()):
        for key in REVIEWED_UPSTREAM_KEYS:
            assert entry.get(key), f"reviewed upstream {entry.get('version')!r} is missing {key!r}"
        assert entry["decision"] == "stay", f"reviewed upstream {entry['version']!r}: decision must be 'stay'"
        assert set(entry["symbols"]) == set(p["symbols"]), (
            f"reviewed upstream {entry['version']!r} covers {sorted(entry['symbols'])}, but the copy "
            f"vendors {sorted(p['symbols'])}: a review must cover every vendored symbol"
        )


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
    if not moved:
        return
    # A build somebody already reviewed and declined: the decision is recorded beside the copy, with
    # the digests that build had. Any OTHER upstream -- including a later build of the same
    # version -- still fails below.
    for entry in p.get("reviewed_upstreams", ()):
        if entry["version"] == installed and all(actual[k] == entry["symbols"].get(k) for k in recorded):
            return
    reviewed = ", ".join(e["version"] for e in p.get("reviewed_upstreams", ())) or "none"
    raise AssertionError(
        f"UPSTREAM MOVED. {len(moved)} of {len(recorded)} {what} changed since the copy was taken: "
        f"{moved}.\n"
        f"  vendored from : {p['version']} ({p['commit']})\n"
        f"  installed now : {installed}\n"
        f"  reviewed (stay): {reviewed}\n"
        f"  {p['url']}\n"
        "Nothing is broken -- our bits are frozen and gated. This is the decision point vendoring "
        f"exists to create: take the change (re-extract, bump _VENDORED_FROM, re-run {rerun}), or "
        "stay put: record the reviewed build in the provenance's `reviewed_upstreams` (its version, "
        "commit and these digests, with the reason). Editing the vendored digests is never the "
        "fix."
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
