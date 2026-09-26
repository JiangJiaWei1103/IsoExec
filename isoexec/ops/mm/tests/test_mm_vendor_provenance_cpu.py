"""The scheduled re-diff for the vendored ``mm`` kernels. THIS is the trigger kernel-ownership.md §4 asks for.

OWNER: the IsoExec numerics owner (whoever owns `ops/mm/spec.py`'s `mm` declarations).
TRIGGER: every CI run of the isoexec suite, and therefore every `pinned-wheels/` bump, since a new
wheel is the only thing that can move the upstream side. That is deliberately more often than "on a
schedule": a scheduled job nobody watches is the failure mode the design note names.

Three comparisons, and all three have to agree:

  1. THE COPY IS STILL A COPY. Re-hash each vendored function out of `mm_batch_invariant.py` and
     compare to the digests recorded in `_VENDORED_FROM["symbols"]`.
  2. UPSTREAM HAS NOT MOVED. Re-extract the same eight symbols from whatever vLLM is installed and
     compare to the same recorded digests. This is the re-diff.
  3. THE THREE SUBSTITUTIONS ARE STILL FAITHFUL. The copy is verbatim except for three module-level
     departures (see `_VENDORED_FROM["substitutions"]`), and the one with real content -- the
     `_fp16_block_size_n` rule -- is asserted to still exist verbatim in the upstream file, so the
     one hand-written line in the vendoring cannot drift unnoticed either.

CPU-only. Skips -- does not pass -- when vLLM is absent, because a green tick on a machine that
cannot see upstream would be exactly the "scheduled means never" outcome. Check 1 always runs.

The slicer, the pytest shim and the script runner are in ``ops/tests/_vendor_rediff.py``, shared
with the rope and ``attention.gate`` re-diffs: two sides sliced differently compare nothing.
"""

from __future__ import annotations

import importlib
import pathlib

from isoexec.ops.tests._vendor_rediff import (
    assert_copy_matches_recorded_digests,
    assert_provenance_record_is_complete,
    assert_upstream_has_not_moved,
    function_digests,
    pytest,
    skip_without,
)

V = importlib.import_module("isoexec.ops.mm.mm_batch_invariant")

#: Upstream module the copy came from. Kept here as well as in the vendored file so a rename on
#: either side is a test failure rather than a silent skip.
UPSTREAM_MODULE = "vllm.model_executor.layers.batch_invariant"

RERUN = (
    "ops/mm/tests/mm_vendor_biteq_gpu.py AND mm_vendor_throughput_gpu.py, since a vendored kernel "
    "that no longer tracks upstream tuning is the one cost §4 names"
)


def test_provenance_record_is_complete():
    assert_provenance_record_is_complete(
        V,
        upstream_module=UPSTREAM_MODULE,
        keys=("project", "module", "version", "commit", "wheel", "url", "vendored_on", "symbols"),
    )


def test_vendored_copy_matches_its_own_recorded_digests():
    assert_copy_matches_recorded_digests(V, battery="mm_vendor_biteq_gpu.py")


def test_upstream_has_not_moved_under_the_vendored_copy():
    try:
        upstream = importlib.import_module(UPSTREAM_MODULE)
    except Exception as e:  # noqa: BLE001
        skip_without("vLLM", e)

    assert_upstream_has_not_moved(
        V,
        upstream=upstream,
        actual=function_digests(pathlib.Path(upstream.__file__), set(V.provenance()["symbols"])),
        what="vendored `mm` kernels",
        installed=getattr(importlib.import_module("vllm"), "__version__", "?"),
        rerun=RERUN,
    )


def test_the_one_hand_written_substitution_still_matches_upstream():
    """The `_fp16_block_size_n` rule is re-expressed, not copied -- so pin it by text."""
    try:
        upstream = importlib.import_module(UPSTREAM_MODULE)
    except Exception as e:  # noqa: BLE001
        skip_without("vLLM", e)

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
        skip_without("vLLM", e)
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("num_compute_units is a device query")
    assert V.num_compute_units(0) == upstream_ncu(0)


if __name__ == "__main__":  # pragma: no cover
    # The environment that HAS vLLM (the GPU venv) is not the one that has pytest, so
    # `python -m isoexec.ops.mm.tests.test_mm_vendor_provenance_cpu` is the form CI should invoke
    # under the runtime venv, alongside the pytest form under the dev venv.
    import sys

    from isoexec.ops.tests._vendor_rediff import run_as_script

    sys.exit(run_as_script(globals()))
