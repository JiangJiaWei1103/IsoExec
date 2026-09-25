"""The scheduled re-diff for the vendored ``mm`` kernels. THIS is the trigger §4 asks for.

kernel-ownership.md §4: *"the copy must carry provenance (upstream commit) and a scheduled re-diff,
or it rots the way every fork does. Assign that re-diff an owner and a trigger -- CI compares the
vendored copy against its recorded upstream commit on a schedule and opens an issue when upstream
moved -- otherwise 'scheduled' means 'never'."*

OWNER: the IsoExec numerics owner (whoever owns `ops/mm/spec.py`'s `mm` declarations).
TRIGGER: every CI run of the isoexec suite, and therefore every `pinned-wheels/` bump, since a new
wheel is the only thing that can move the upstream side. That is deliberately more often than "on a
schedule": a scheduled job nobody watches is the failure mode the design note names.

Three comparisons, and all three have to agree:

  1. THE COPY IS STILL A COPY. Re-hash each vendored function out of `mm_batch_invariant.py` and
     compare to the digests recorded in `_VENDORED_FROM["symbols"]`. Catches an edit to our copy --
     which is the failure the other two checks cannot see, because a "fix" applied to both sides
     would still look like agreement.
  2. UPSTREAM HAS NOT MOVED. Re-extract the same eight symbols from whatever vLLM is installed and
     compare to the same recorded digests. This is the re-diff. It fails LOUDLY, naming the symbols
     that moved and the two commits, because the whole point of vendoring is that upstream moving is
     an event somebody has to look at rather than a silent divergence.
  3. THE THREE SUBSTITUTIONS ARE STILL FAITHFUL. The copy is verbatim except for three module-level
     departures (see `_VENDORED_FROM["substitutions"]`), and the one with real content -- the
     `_fp16_block_size_n` rule -- is asserted to still exist verbatim in the upstream file, so the
     one hand-written line in the vendoring cannot drift unnoticed either.

WHAT A FAILURE MEANS. Not that anything is broken: it means upstream changed a kernel we froze, and
somebody must decide whether to take the change (re-extract, bump `_VENDORED_FROM`, re-run
`mm_vendor_biteq_gpu.py` and `mm_vendor_throughput_gpu.py`) or to record why we are staying put. It
is never correct to silence this by editing the recorded digests alone.

CPU-only. Skips -- does not pass -- when vLLM is absent, because a green tick on a machine that
cannot see upstream would be exactly the "scheduled means never" outcome. Check 1 always runs.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import pathlib

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover -- the runtime venv has vLLM but no pytest
    # The __main__ runner below exists precisely so this re-diff can execute in the environment
    # that has the wheel it must diff against. A tiny shim keeps ONE copy of each check rather
    # than a pytest version and a script version that can disagree.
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

V = importlib.import_module("isoexec.ops.mm.mm_batch_invariant")

#: Upstream module the copy came from. Kept here as well as in the vendored file so a rename on
#: either side is a test failure rather than a silent skip.
UPSTREAM_MODULE = "vllm.model_executor.layers.batch_invariant"


def _digests_of_file(path: pathlib.Path, names) -> dict:
    """sha256 of each named top-level function's decorated source text, sliced by `ast`.

    The same slicing both sides, so the digests are comparable across files. Decorators are
    included: `@triton.jit(launch_metadata=...)` is part of the kernel, not commentary.
    """
    text = path.read_text()
    lines = text.split("\n")
    out = {}
    for node in ast.parse(text).body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name not in names:
            continue
        first = min([d.lineno for d in node.decorator_list] + [node.lineno])
        body = "\n".join(lines[first - 1 : node.end_lineno]) + "\n"
        out[node.name] = hashlib.sha256(body.encode()).hexdigest()
    return out


def test_provenance_record_is_complete():
    """The record must name its upstream precisely enough to re-fetch it by hand."""
    p = V.provenance()
    for key in ("project", "module", "version", "commit", "wheel", "url", "vendored_on", "symbols"):
        assert p.get(key), f"provenance is missing {key!r} -- a copy that cannot name its origin cannot be re-diffed"
    assert p["module"] == UPSTREAM_MODULE
    assert p["symbols"], "no symbols recorded"
    # Every vendored symbol must actually be defined here, or the record over-claims.
    for name in p["symbols"]:
        assert hasattr(V, name), f"{name} is recorded as vendored but is not defined in mm_batch_invariant.py"


def test_vendored_copy_matches_its_own_recorded_digests():
    """(1) Nobody has edited the copy.

    This is the check that does not need vLLM, and the one that catches the subtlest failure: an
    edit made to the vendored kernel would be invisible to a comparison that only asks whether
    upstream moved.
    """
    recorded = V.provenance()["symbols"]
    actual = V.source_digests()
    assert set(actual) == set(recorded), (
        f"vendored symbol set changed: missing={sorted(set(recorded) - set(actual))} "
        f"extra={sorted(set(actual) - set(recorded))}"
    )
    moved = {k: (recorded[k], actual[k]) for k in recorded if recorded[k] != actual[k]}
    assert not moved, (
        "the vendored copy no longer matches its recorded digests -- somebody edited a VERBATIM "
        f"copy: {sorted(moved)}. If the edit is intended it is no longer a copy; re-derive the "
        "provenance and re-run mm_vendor_biteq_gpu.py before recording new digests."
    )


def test_upstream_has_not_moved_under_the_vendored_copy():
    """(2) The re-diff proper: upstream's kernels are still the ones we froze."""
    try:
        upstream = importlib.import_module(UPSTREAM_MODULE)
    except Exception as e:  # noqa: BLE001
        pytest.skip(
            f"vLLM not importable ({type(e).__name__}: {e}); the re-diff needs the installed wheel. "
            "This SKIP is not a pass -- it must run wherever vLLM is installed."
        )

    p = V.provenance()
    recorded = p["symbols"]
    actual = _digests_of_file(pathlib.Path(upstream.__file__), set(recorded))

    missing = sorted(set(recorded) - set(actual))
    assert not missing, (
        f"upstream {UPSTREAM_MODULE} no longer defines {missing}. The vendored copy is unaffected "
        f"(that is what vendoring bought), but the function we bind has been renamed or removed "
        f"upstream and the binding sites in ops/mm/ should be re-read. Recorded commit "
        f"{p['commit']}."
    )

    moved = sorted(k for k in recorded if actual[k] != recorded[k])
    installed_version = getattr(importlib.import_module("vllm"), "__version__", "?")
    assert not moved, (
        f"UPSTREAM MOVED. {len(moved)} of {len(recorded)} vendored `mm` kernels changed since the "
        f"copy was taken: {moved}.\n"
        f"  vendored from : {p['version']} ({p['commit']})\n"
        f"  installed now : {installed_version}\n"
        f"  {p['url']}\n"
        "Nothing is broken -- our bits are frozen and gated. This is the decision point the "
        "vendoring exists to create: either take the change (re-extract, bump _VENDORED_FROM, then "
        "re-run ops/mm/tests/mm_vendor_biteq_gpu.py AND mm_vendor_throughput_gpu.py, since a "
        "vendored kernel that no longer tracks upstream tuning is the one cost §4 names), or record "
        "in kernel-ownership.md why we are staying put. Editing the digests alone is never the fix."
    )


def test_the_one_hand_written_substitution_still_matches_upstream():
    """(3) The `_fp16_block_size_n` rule is re-expressed, not copied -- so pin it by text."""
    try:
        upstream = importlib.import_module(UPSTREAM_MODULE)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"vLLM not importable ({type(e).__name__}: {e})")

    text = pathlib.Path(upstream.__file__).read_text()
    stmt = V._FP16_BLOCK_SIZE_N_UPSTREAM_STMT.strip()
    assert stmt in text, (
        f"upstream no longer contains {stmt!r}. `configure_fp16_block_size_n()` re-expresses that "
        "exact rule in torch terms; if the rule changed, the re-expression is now wrong. (fp16 "
        "only -- both models on this branch are bf16/fp32 -- but a silently-wrong constant is worse "
        "than an unused one.)"
    )
    # And the substitution table must still describe what the code does, not what it used to do.
    subs = {a for a, _b, _why in V.provenance()["substitutions"]}
    assert stmt in subs, "the substitution table no longer records the _fp16_block_size_n rule"


def test_num_compute_units_matches_upstream_definition():
    """The second substitution, checked by behaviour rather than by text.

    `NUM_SMS` is a `tl.constexpr`: launch geometry. If our value ever differed from vLLM's the two
    copies would launch different grids for the same problem, and while that alone does not reorder
    a K-reduction it does invalidate the claim that this is a copy.
    """
    try:
        from vllm.utils.platform_utils import num_compute_units as upstream_ncu
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"vLLM not importable ({type(e).__name__}: {e})")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("num_compute_units is a device query")
    assert V.num_compute_units(0) == upstream_ncu(0)


if __name__ == "__main__":  # pragma: no cover
    # Runnable as a plain script, because the environment that HAS vLLM (the GPU venv) is not the
    # one that has pytest. A re-diff that can only run where it always skips is not a re-diff, so
    # `python -m ...ops.mm.tests.test_mm_vendor_provenance_cpu` is the form CI should invoke under
    # the runtime venv, alongside the pytest form under the dev venv.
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
