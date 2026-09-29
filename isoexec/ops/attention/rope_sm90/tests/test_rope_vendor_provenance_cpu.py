"""Re-hash the RoPE copy and installed Megatron symbols and require an empty substitution table.
The IsoExec numerics owner maintains this CI/wheel-bump check; upstream checks skip when Megatron is absent,
while the local copy check always runs."""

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
    # Keep the upstream import static so checks/lint.py can record it.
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
