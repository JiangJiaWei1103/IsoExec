"""The scheduled re-diff for the vendored output gate. THIS is the trigger kernel-ownership.md §4 asks for.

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

The slicer, the pytest shim and the script runner are in ``ops/tests/_vendor_rediff.py``, shared
with the ``mm`` and rope re-diffs: two sides sliced differently compare nothing.
"""

from __future__ import annotations

import importlib
import pathlib

from isoexec.ops.tests._vendor_rediff import (
    assert_copy_matches_recorded_digests,
    assert_provenance_record_is_complete,
    assert_upstream_has_not_moved,
    installed_version,
    method_digests,
    skip_without,
)

V = importlib.import_module("isoexec.ops.attention.attention_gate")

UPSTREAM_MODULE = "megatron.core.transformer.attention"
UPSTREAM_JIT_MODULE = "megatron.core.jit"

RERUN = (
    "ops/attention/tests/attention_gate_biteq_gpu.py AND debug branch: "
    "examples/validation/gate_eager_oracle.py, whose M0 trace was recorded through mcore's own model"
)


def test_provenance_record_is_complete():
    assert_provenance_record_is_complete(
        V,
        upstream_module=UPSTREAM_MODULE,
        keys=("project", "module", "version", "commit", "url", "vendored_on", "symbols", "substitutions"),
        holder_key="vendored_symbol_holder",
    )


def test_vendored_copy_matches_its_own_recorded_digests():
    assert_copy_matches_recorded_digests(V, battery="attention_gate_biteq_gpu.py")


def test_the_decoration_is_still_applied():
    """An undecorated copy is a different function, and only a GPU gate would notice.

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
    try:
        # Static, not `importlib.import_module(UPSTREAM_MODULE)`: a dynamic name built from a
        # variable is invisible to checks/lint.py, and a runtime binding the ledger cannot
        # see is the failure the ledger exists to prevent (§22.3).
        from megatron.core.transformer import attention as upstream
    except Exception as e:  # noqa: BLE001
        skip_without("megatron-core", e)
    assert upstream.__name__ == UPSTREAM_MODULE

    assert_upstream_has_not_moved(
        V,
        upstream=upstream,
        actual=method_digests(pathlib.Path(upstream.__file__), set(V.provenance()["symbols"])),
        what="vendored output-gate methods",
        installed=installed_version("megatron-core"),
        rerun=RERUN,
    )


def test_the_one_substitution_still_matches_upstream():
    """`jit_fuser` is re-expressed, not copied -- so pin the upstream text AND the object."""
    try:
        from megatron.core import jit  # static: see the note in the re-diff test above
    except Exception as e:  # noqa: BLE001
        skip_without("megatron-core", e)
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

    from isoexec.ops.tests._vendor_rediff import run_as_script

    sys.exit(run_as_script(globals()))
