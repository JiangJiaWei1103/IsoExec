"""The scheduled re-diff for the vendored output gate. THIS is the trigger §4 asks for.

kernel-ownership.md §4: *"the copy must carry provenance (upstream commit) and a scheduled re-diff,
or it rots the way every fork does."*

OWNER: the IsoExec numerics owner (whoever owns `ops/attention/spec.py`'s `attention.gate`
declarations). TRIGGER: every CI run of the isoexec suite, and therefore every `pinned-wheels/` bump.

Four comparisons, and all four have to agree:

  1. THE COPY IS STILL A COPY -- re-hash `_McoreAttention._apply_output_gate` out of
     `attention_gate.py` and compare with `_VENDORED_FROM["symbols"]`.
  2. UPSTREAM HAS NOT MOVED -- re-slice `Attention._apply_output_gate` out of whatever
     megatron-core is installed and compare with the same recorded digest. The two slices are
     compared at the SAME indentation, which is why the vendored copy is held on a shim class
     instead of being lifted to module level.
  3. THE ONE SUBSTITUTION IS STILL FAITHFUL -- `jit_fuser`. Upstream picks it in
     `megatron/core/jit.py`; the exact statement it picks it with is pinned by text, and the object
     mcore actually resolved to is compared with ours by identity when megatron is importable.
  4. THE DECORATION IS LOAD-BEARING AND STILL APPLIED -- the vendored method must not be a plain
     function. This is the check that would have caught the mistake this vendoring nearly made:
     an undecorated transcription is a DIFFERENT rounding schedule (see the module docstring's
     measurement), and nothing else in the suite would have said so except the GPU bitwise gate.

CPU-only. Skips -- does not pass -- when megatron-core is absent. Checks 1 and 4 always run.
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

    class _PytestShim:
        class _Skipped(Exception):
            pass

        Skipped = _Skipped

        @staticmethod
        def skip(reason):
            raise _PytestShim._Skipped(reason)

    pytest = _PytestShim()  # type: ignore[assignment]

V = importlib.import_module("isoexec.ops.attention.attention_gate")

UPSTREAM_MODULE = "megatron.core.transformer.attention"
UPSTREAM_JIT_MODULE = "megatron.core.jit"


def _method_digests_of_file(path: pathlib.Path, dotted_names) -> dict:
    """sha256 of each named ``Class.method``'s decorated source text, sliced by `ast`.

    Decorators are included on purpose: `@jit_fuser` is part of the function here, not commentary --
    it is what makes the schedule inductor's rather than ATen's.
    """
    text = path.read_text()
    lines = text.split("\n")
    want = {tuple(n.split(".", 1)) for n in dotted_names}
    out = {}
    for node in ast.parse(text).body:
        if not isinstance(node, ast.ClassDef):
            continue
        for sub in node.body:
            if not isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if (node.name, sub.name) not in want:
                continue
            first = min([d.lineno for d in sub.decorator_list] + [sub.lineno])
            body = "\n".join(lines[first - 1 : sub.end_lineno]) + "\n"
            out[f"{node.name}.{sub.name}"] = hashlib.sha256(body.encode()).hexdigest()
    return out


def test_provenance_record_is_complete():
    p = V.provenance()
    for key in ("project", "module", "version", "commit", "url", "vendored_on", "symbols", "substitutions"):
        assert p.get(key), f"provenance is missing {key!r}"
    assert p["module"] == UPSTREAM_MODULE
    holder = getattr(V, p["vendored_symbol_holder"])
    for dotted in p["symbols"]:
        assert hasattr(holder, dotted.split(".", 1)[1]), f"{dotted} is recorded as vendored but is not defined"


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
        f"copy: {moved}. Re-derive the provenance and re-run attention_gate_biteq_gpu.py before "
        "recording new digests."
    )


def test_the_decoration_is_still_applied():
    """(4) An undecorated copy is a different function, and only a GPU gate would notice.

    `torch.compile` returns a wrapper carrying `_torchdynamo_orig_callable` (older torch:
    `_torchdynamo_inline`); a plain `def` carries neither. The check is deliberately structural
    rather than behavioural so it runs on a CPU box with no GPU and no megatron.
    """
    holder = V.provenance()["vendored_symbol_holder"]
    fn = getattr(getattr(V, holder), "_apply_output_gate")
    marks = ("_torchdynamo_orig_callable", "_torchdynamo_inline", "get_compiler_config", "_torchdynamo_disable")
    assert any(hasattr(fn, m) for m in marks), (
        "the vendored `_apply_output_gate` is no longer torch.compile-decorated. That is a "
        "ROUNDING CHANGE, not a packaging change: inductor's sigmoid and ATen's disagree by one "
        "ulp on some inputs, so the undecorated function is a different impl and `attention.gate`'s "
        "recorded evidence no longer describes it. See the module docstring's measurement."
    )
    assert V.jit_fuser is __import__("torch").compile, "jit_fuser is no longer torch.compile"


def test_upstream_has_not_moved_under_the_vendored_copy():
    """(2) The re-diff proper."""
    try:
        # Static, not `importlib.import_module(UPSTREAM_MODULE)`: a dynamic name built from a
        # variable is invisible to checks/lint.py, and a runtime binding the ledger cannot
        # see is the failure the ledger exists to prevent (§22.3).
        from megatron.core.transformer import attention as upstream
    except Exception as e:  # noqa: BLE001
        pytest.skip(
            f"megatron-core not importable ({type(e).__name__}: {e}); the re-diff needs the installed "
            "wheel. This SKIP is not a pass -- it must run wherever megatron-core is installed."
        )
    assert upstream.__name__ == UPSTREAM_MODULE

    p = V.provenance()
    recorded = p["symbols"]
    actual = _method_digests_of_file(pathlib.Path(upstream.__file__), set(recorded))

    missing = sorted(set(recorded) - set(actual))
    assert not missing, (
        f"upstream {UPSTREAM_MODULE} no longer defines {missing}. The vendored copy is unaffected, "
        "but the method we froze has been renamed, moved or removed upstream and `attention.gate`'s "
        f"provenance should be re-read. Recorded commit {p['commit']}."
    )

    moved = sorted(k for k in recorded if actual[k] != recorded[k])
    try:
        installed = importlib.metadata.version("megatron-core")
    except Exception:  # noqa: BLE001
        installed = "?"
    assert not moved, (
        f"UPSTREAM MOVED: {moved}.\n"
        f"  vendored from : {p['version']} ({p['commit']})\n"
        f"  installed now : {installed}\n"
        f"  {p['url']}\n"
        "Nothing is broken -- our bits are frozen and gated. Take the change (re-extract, bump "
        "_VENDORED_FROM, re-run ops/attention/tests/attention_gate_biteq_gpu.py AND "
        "debug branch: examples/validation/gate_eager_oracle.py, whose M0 trace was recorded through mcore's "
        "own model) or record why we are staying put. Editing the digest alone is never the fix."
    )


def test_the_one_substitution_still_matches_upstream():
    """(3) `jit_fuser` is re-expressed, not copied -- so pin the upstream text AND the object."""
    try:
        from megatron.core import jit  # static: see the note in the re-diff test above
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"megatron-core not importable ({type(e).__name__}: {e})")
    assert jit.__name__ == UPSTREAM_JIT_MODULE

    text = pathlib.Path(jit.__file__).read_text()
    assert V._JIT_FUSER_UPSTREAM_STMT in text, (
        f"upstream {UPSTREAM_JIT_MODULE} no longer contains the statement this vendoring "
        f"re-expresses:\n{V._JIT_FUSER_UPSTREAM_STMT}\n"
        "`jit_fuser = torch.compile` here reproduces that exact rule. If the rule changed, the "
        "re-expression is now wrong and the vendored gate may be a different function."
    )
    # Stronger than the text: what did mcore actually resolve it to in THIS process?
    assert jit.jit_fuser is V.jit_fuser, (
        f"megatron resolved jit_fuser to {jit.jit_fuser!r} but the vendored copy uses {V.jit_fuser!r}. "
        "Those are different rounding schedules for `attention.gate`."
    )
    # And the substitution table must still describe what the code does.
    assert V.provenance()["substitutions"], "the substitution table no longer records the jit_fuser rule"


if __name__ == "__main__":  # pragma: no cover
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
