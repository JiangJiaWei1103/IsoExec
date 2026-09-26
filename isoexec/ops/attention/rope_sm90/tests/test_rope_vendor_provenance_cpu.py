"""The scheduled re-diff for the vendored stock RoPE. THIS is the trigger kernel-ownership.md §4 asks for.

OWNER: the IsoExec numerics owner (whoever owns ``ops/attention/rope_sm90/spec.py``'s ``rope.apply`` OpSpec).
TRIGGER: every CI run of the isoexec suite, and therefore every `pinned-wheels/` bump, since a new
megatron-core wheel is the only thing that can move the upstream side.

Three comparisons, and all three have to agree:

  1. THE COPY IS STILL A COPY -- re-hash the vendored functions out of `rope_reference.py` and
     compare with `_VENDORED_FROM["symbols"]`.
  2. UPSTREAM HAS NOT MOVED -- re-slice the same two symbols out of whatever megatron-core is
     installed and compare with the same recorded digests.
  3. THE VENDORING CLAIMS NO SUBSTITUTION, AND THERE IS NONE -- this copy is verbatim with an empty
     substitution table, so the table is asserted empty rather than left to be assumed.

CPU-only. Skips -- does not pass -- when megatron-core is absent, because a green tick on a machine
that cannot see upstream is exactly the "scheduled means never" outcome. Check 1 always runs.

The slicer, the pytest shim and the script runner are in ``ops/tests/_vendor_rediff.py``, shared
with the ``mm`` and ``attention.gate`` re-diffs: two sides sliced differently compare nothing.
"""

from __future__ import annotations

import importlib
import pathlib

from isoexec.ops.tests._vendor_rediff import (
    assert_copy_matches_recorded_digests,
    assert_provenance_record_is_complete,
    assert_upstream_has_not_moved,
    function_digests,
    installed_version,
    skip_without,
)

V = importlib.import_module("isoexec.ops.attention.rope_sm90.rope_reference")

#: Upstream module the copy came from. Recorded here as well as in the vendored file so a rename on
#: either side is a failure rather than a silent skip.
UPSTREAM_MODULE = "megatron.core.models.common.embeddings.rope_utils"

RERUN = "ops/attention/rope_sm90/tests/rope_vendor_biteq_gpu.py AND debug branch: examples/validation/gate_eager_oracle.py, because the M0 oracle trace was recorded through mcore's own model"


def test_provenance_record_is_complete():
    assert_provenance_record_is_complete(
        V,
        upstream_module=UPSTREAM_MODULE,
        keys=("project", "module", "version", "commit", "url", "vendored_on", "symbols"),
    )


def test_vendored_copy_matches_its_own_recorded_digests():
    assert_copy_matches_recorded_digests(V, battery="rope_vendor_biteq_gpu.py")


def test_the_copy_declares_no_substitution_and_has_none():
    """The verbatim claim, asserted rather than assumed.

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
    try:
        # Spelled as a STATIC import on purpose. `importlib.import_module(UPSTREAM_MODULE)` would
        # read the same but be INVISIBLE to checks/lint.py, which resolves a dynamic
        # import only down to the constant head of a literal -- and a runtime binding the ledger
        # cannot see is the exact failure the ledger exists to prevent (§22.3).
        from megatron.core.models.common.embeddings import rope_utils as upstream
    except Exception as e:  # noqa: BLE001
        skip_without("megatron-core", e)
    assert upstream.__name__ == UPSTREAM_MODULE

    assert_upstream_has_not_moved(
        V,
        upstream=upstream,
        actual=function_digests(pathlib.Path(upstream.__file__), set(V.provenance()["symbols"])),
        what="vendored rope functions",
        installed=installed_version("megatron-core"),
        rerun=RERUN,
    )


if __name__ == "__main__":  # pragma: no cover
    import sys

    from isoexec.ops.tests._vendor_rediff import run_as_script

    sys.exit(run_as_script(globals()))
