"""Check the vendored gate's digest, upstream source, jit_fuser substitution and compile decoration.
The IsoExec numerics owner maintains this CI/wheel-bump re-diff; local hash and decoration checks always run,
while upstream checks skip when Megatron is absent."""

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
    # Keep the upstream import static so checks/lint.py can record it.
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
