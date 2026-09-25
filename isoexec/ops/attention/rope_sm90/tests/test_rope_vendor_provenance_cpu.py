"""The scheduled re-diff for the vendored stock RoPE. THIS is the trigger §4 asks for.

kernel-ownership.md §4: *"the copy must carry provenance (upstream commit) and a scheduled re-diff,
or it rots the way every fork does. Assign that re-diff an owner and a trigger [...] otherwise
'scheduled' means 'never'."*

OWNER: the IsoExec numerics owner (whoever owns ``ops/attention/rope_sm90/spec.py``'s ``rope.apply`` OpSpec).
TRIGGER: every CI run of the isoexec suite, and therefore every `pinned-wheels/` bump, since a new
megatron-core wheel is the only thing that can move the upstream side.

Three comparisons, and all three have to agree:

  1. THE COPY IS STILL A COPY -- re-hash the vendored functions out of `rope_reference.py` and
     compare with `_VENDORED_FROM["symbols"]`. This is the leg the other two cannot see: an edit
     applied to our copy would look like agreement to a check that only asks whether upstream moved.
  2. UPSTREAM HAS NOT MOVED -- re-slice the same two symbols out of whatever megatron-core is
     installed and compare with the same recorded digests.
  3. THE VENDORING CLAIMS NO SUBSTITUTION, AND THERE IS NONE -- this copy is verbatim with an empty
     substitution table, so the table is asserted empty rather than left to be assumed.

WHAT A FAILURE MEANS. Not that anything is broken: our bits are frozen and gated
(`rope_vendor_biteq_gpu.py`). It means mcore changed a function we froze, and somebody must decide
whether to take the change (re-extract, bump `_VENDORED_FROM`, re-run the bitwise gate and
`gate_eager_oracle.py`, since the M0 oracle trace was recorded through mcore's own model) or record
why we are staying put. Editing the recorded digests alone is never the fix.

CPU-only. Skips -- does not pass -- when megatron-core is absent, because a green tick on a machine
that cannot see upstream is exactly the "scheduled means never" outcome. Check 1 always runs.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.metadata
import pathlib

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover -- the runtime venv has megatron but no pytest
    # The __main__ runner below exists precisely so this re-diff can execute in the environment
    # that has the wheel it must diff against. One copy of each check, two ways to run it.
    class _PytestShim:
        class _Skipped(Exception):
            pass

        Skipped = _Skipped

        @staticmethod
        def skip(reason):
            raise _PytestShim._Skipped(reason)

    pytest = _PytestShim()  # type: ignore[assignment]

V = importlib.import_module("isoexec.ops.attention.rope_sm90.rope_reference")

#: Upstream module the copy came from. Recorded here as well as in the vendored file so a rename on
#: either side is a failure rather than a silent skip.
UPSTREAM_MODULE = "megatron.core.models.common.embeddings.rope_utils"


def _digests_of_file(path: pathlib.Path, names) -> dict:
    """sha256 of each named top-level function's decorated source text, sliced by `ast`.

    The same slicing on both sides, so the digests are comparable across files.
    """
    text = path.read_text()
    lines = text.split("\n")
    out = {}
    for node in ast.parse(text).body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name not in names:
            continue
        first = min([d.lineno for d in node.decorator_list] + [node.lineno])
        out[node.name] = hashlib.sha256(("\n".join(lines[first - 1 : node.end_lineno]) + "\n").encode()).hexdigest()
    return out


def test_provenance_record_is_complete():
    """A copy that cannot name its origin cannot be re-diffed."""
    p = V.provenance()
    for key in ("project", "module", "version", "commit", "url", "vendored_on", "symbols"):
        assert p.get(key), f"provenance is missing {key!r}"
    assert p["module"] == UPSTREAM_MODULE
    for name in p["symbols"]:
        assert hasattr(V, name), f"{name} is recorded as vendored but is not defined in rope_reference.py"


def test_vendored_copy_matches_its_own_recorded_digests():
    """(1) Nobody has edited the copy."""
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
        "and re-run rope_vendor_biteq_gpu.py before recording new digests."
    )


def test_the_copy_declares_no_substitution_and_has_none():
    """(3) The verbatim claim, asserted rather than assumed.

    ``ops/mm`` and ``ops/gdn`` both needed substitution rules (import redirects, a re-expressed
    constant). This copy needs none, which is a stronger property and therefore worth pinning: if
    somebody later has to substitute something, the rule must be recorded before the code changes.
    """
    assert V.provenance()["substitutions"] == [], (
        "rope_reference.py claims to be verbatim; a substitution appeared without being recorded. "
        "Record it in _VENDORED_FROM['substitutions'] with its justification, and pin whatever "
        "upstream text it re-expresses (see ops/attention/attention_gate.py's jit_fuser rule)."
    )


def test_upstream_has_not_moved_under_the_vendored_copy():
    """(2) The re-diff proper: mcore's rope is still the function we froze."""
    try:
        # Spelled as a STATIC import on purpose. `importlib.import_module(UPSTREAM_MODULE)` would
        # read the same but be INVISIBLE to checks/lint.py, which resolves a dynamic
        # import only down to the constant head of a literal -- and a runtime binding the ledger
        # cannot see is the exact failure the ledger exists to prevent (§22.3).
        from megatron.core.models.common.embeddings import rope_utils as upstream
    except Exception as e:  # noqa: BLE001
        pytest.skip(
            f"megatron-core not importable ({type(e).__name__}: {e}); the re-diff needs the installed "
            "wheel. This SKIP is not a pass -- it must run wherever megatron-core is installed."
        )
    assert upstream.__name__ == UPSTREAM_MODULE

    p = V.provenance()
    recorded = p["symbols"]
    actual = _digests_of_file(pathlib.Path(upstream.__file__), set(recorded))

    missing = sorted(set(recorded) - set(actual))
    assert not missing, (
        f"upstream {UPSTREAM_MODULE} no longer defines {missing}. The vendored copy is unaffected -- "
        "that is what vendoring bought -- but the function we froze has been renamed or removed "
        f"upstream, and `rope.apply`'s reference twin should be re-read. Recorded commit {p['commit']}."
    )

    moved = sorted(k for k in recorded if actual[k] != recorded[k])
    try:
        installed = importlib.metadata.version("megatron-core")
    except Exception:  # noqa: BLE001
        installed = "?"
    assert not moved, (
        f"UPSTREAM MOVED. {len(moved)} of {len(recorded)} vendored rope functions changed since the "
        f"copy was taken: {moved}.\n"
        f"  vendored from : {p['version']} ({p['commit']})\n"
        f"  installed now : {installed}\n"
        f"  {p['url']}\n"
        "Nothing is broken -- our bits are frozen and gated. This is the decision point vendoring "
        "exists to create: take the change (re-extract, bump _VENDORED_FROM, re-run "
        "ops/attention/rope_sm90/tests/rope_vendor_biteq_gpu.py AND debug branch: examples/validation/gate_eager_oracle.py, "
        "because the M0 oracle trace was recorded through mcore's own model), or record in "
        "kernel-ownership.md why we are staying put. Editing the digests alone is never the fix."
    )


if __name__ == "__main__":  # pragma: no cover
    # Runnable as a plain script: the environment that HAS megatron-core (the GPU runtime venv) is
    # not the one that has pytest. A re-diff that can only run where it always skips is not a
    # re-diff.
    import sys
    import traceback

    _tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = []
    for fn in _tests:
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
    sys.exit(1 if failed else 0)
