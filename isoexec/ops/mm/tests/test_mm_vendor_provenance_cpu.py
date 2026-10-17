"""Check the 0.22 source copy separately from assumptions about installed vLLM 0.30.

The IsoExec functions remain copied from the recorded vLLM 0.22 revision. Their local source
hashes must still match that record. Installed vLLM 0.30 has different source: this CPU file only
checks that it still defines the referenced functions and retains the two re-expressed device
rules. ``mm_vendor_biteq_gpu.py`` is the separate test of exact output bits between the IsoExec
copy and installed vLLM 0.30.
"""

from __future__ import annotations

import ast
import importlib
import pathlib

from isoexec.ops.tests._vendor_rediff import (
    assert_copy_matches_recorded_digests,
    assert_provenance_record_is_complete,
    pytest,
    skip_without,
)

V = importlib.import_module("isoexec.ops.mm.mm_batch_invariant")

#: Module from which the IsoExec copy was taken.
SOURCE_MODULE = "vllm.model_executor.layers.batch_invariant"

#: Module provided by the installed vLLM 0.30 package.
INSTALLED_MODULE = "vllm.model_executor.determinism.batch_invariant"


def test_provenance_record_is_complete():
    assert_provenance_record_is_complete(
        V,
        upstream_module=SOURCE_MODULE,
        keys=("project", "module", "version", "commit", "wheel", "url", "vendored_on", "symbols"),
    )


def test_isoexec_copy_matches_recorded_vllm_022_source_hashes():
    assert_copy_matches_recorded_digests(V, battery="mm_vendor_biteq_gpu.py")


def test_installed_vllm_030_still_defines_every_recorded_function():
    """Check names only; ``mm_vendor_biteq_gpu.py`` checks numerical equality."""
    try:
        installed = importlib.import_module(INSTALLED_MODULE)
    except Exception as e:  # noqa: BLE001
        skip_without("vLLM", e)

    recorded = set(V.provenance()["symbols"])
    tree = ast.parse(pathlib.Path(installed.__file__).read_text())
    defined = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    missing = sorted(recorded - defined)
    assert not missing, f"{INSTALLED_MODULE} no longer defines {missing}"


def test_vllm_030_fp16_block_size_rule_matches_isoexec_substitution():
    """vLLM 0.30 expanded the old one-line rule into an if/else; its condition and values remain."""
    try:
        installed = importlib.import_module(INSTALLED_MODULE)
    except Exception as e:  # noqa: BLE001
        skip_without("vLLM", e)

    source = pathlib.Path(installed.__file__).read_text()
    assert ("if get_max_shared_memory_bytes() > 106496:\n            _fp16_block_size_n = 256") in source
    assert ("else:\n            _fp16_block_size_n = 128") in source

    recorded_sources = {recorded_source for recorded_source, _replacement, _why in V.provenance()["substitutions"]}
    assert V._FP16_BLOCK_SIZE_N_UPSTREAM_STMT in recorded_sources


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
