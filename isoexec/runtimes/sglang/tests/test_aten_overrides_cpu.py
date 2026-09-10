"""L0 (CPU): SGLang's aten override library is refused, and the refusal is a RECORDED fact (M7-S4).

SGLang's deterministic mode registers a process-wide ``torch.library.Library("aten", "IMPL")`` over
``mm / addmm / _log_softmax / mean.dim / rms_norm / mm.dtype / bmm`` (plus a ``torch.bmm`` python
rebind) from ``ModelRunner.initialize``, at a point that is **after** ``load_model`` -- so after this
host's ``__init__`` has already installed the pinned trainer kernels. Whichever library registers last
wins the dispatch key, and the op table cannot see any of it: it would name one kernel while the
dispatcher ran another.

The host's answer is to replace SGLang's entry point with a recorded no-op before the runner reaches
it. Two things then have to be true, and only one of them is about code:

* the library must be ABSENT after the point it would have been installed --- checked at runtime from
  the attention backend's constructor, which is the first of this host's code to run after
  ``maybe_enable_batch_invariant_mode``;
* the ops list this host publishes must be the ops upstream actually registers, or the record is a
  reassuring string rather than a fact. That is checked here, against upstream's own function body.
"""

from __future__ import annotations

import ast
import inspect
import sys
from types import SimpleNamespace

import pytest

from isoexec.checks.toolchain import aten_override_owner
from isoexec.runtimes.sglang import install as sgl_install

MOD = sgl_install._SGLANG_BI_MODULE


# ------------------------------------------------------------------------------------------------------
# the ops list is upstream's, not a paraphrase
# ------------------------------------------------------------------------------------------------------


def test_the_pinned_op_list_is_what_upstream_registers():
    impl = pytest.importorskip(MOD)
    src = inspect.getsource(impl.enable_batch_invariant_mode)
    tree = ast.parse(src.lstrip())
    registered = {
        n.args[0].value
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "impl"
        and n.args
        and isinstance(n.args[0], ast.Constant)
        and isinstance(n.args[0].value, str)
        and n.args[0].value.startswith("aten::")
    }
    npu_only = {"aten::matmul"}  # the `_is_npu` branch; this host is CUDA-only
    assert set(sgl_install.SGLANG_BATCH_INVARIANT_ATEN_OPS) == registered - npu_only, (
        "install.SGLANG_BATCH_INVARIANT_ATEN_OPS has drifted from what "
        "sglang enable_batch_invariant_mode registers; the record this host publishes would name the "
        "wrong ops"
    )


def test_upstream_also_rebinds_torch_bmm_which_the_record_reports():
    impl = pytest.importorskip(MOD)
    src = inspect.getsource(impl.enable_batch_invariant_mode)
    assert "torch.bmm = bmm_batch_invariant" in src
    assert "torch_bmm_rebound" in sgl_install.aten_override_report()


# ------------------------------------------------------------------------------------------------------
# live evidence, and the None that means "no evidence"
# ------------------------------------------------------------------------------------------------------


def test_live_is_none_when_sglang_is_not_loaded(monkeypatch):
    monkeypatch.delitem(sys.modules, MOD, raising=False)
    assert sgl_install.sglang_batch_invariant_library_live() is None
    rec = sgl_install.aten_override_report()
    assert rec["library_live"] is None and rec["refusal_installed"] is None


def test_live_is_false_when_the_module_is_loaded_and_the_mode_is_off(monkeypatch):
    monkeypatch.setitem(sys.modules, MOD, SimpleNamespace(is_batch_invariant_mode_enabled=lambda: False))
    assert sgl_install.sglang_batch_invariant_library_live() is False


def test_a_live_library_is_a_refusal_naming_the_ops(monkeypatch):
    monkeypatch.setitem(sys.modules, MOD, SimpleNamespace(is_batch_invariant_mode_enabled=lambda: True))
    with pytest.raises(RuntimeError, match=r"batch-invariant aten library IS INSTALLED"):
        sgl_install.assert_batch_invariant_library_absent("unit test")
    try:
        sgl_install.assert_batch_invariant_library_absent("unit test")
    except RuntimeError as e:
        for op in sgl_install.SGLANG_BATCH_INVARIANT_ATEN_OPS:
            assert op in str(e)


def test_an_absent_library_returns_the_record_and_does_not_raise(monkeypatch):
    monkeypatch.setitem(sys.modules, MOD, SimpleNamespace(is_batch_invariant_mode_enabled=lambda: False))
    rec = sgl_install.assert_batch_invariant_library_absent("unit test")
    assert rec["library_live"] is False
    assert rec["ops"] == list(sgl_install.SGLANG_BATCH_INVARIANT_ATEN_OPS)


# ------------------------------------------------------------------------------------------------------
# the refusal itself, against SGLang's real module
# ------------------------------------------------------------------------------------------------------


def test_the_refusal_replaces_the_entry_point_and_leaves_no_library():
    pytest.importorskip("sglang")
    import sglang.srt.batch_invariant_ops as pkg
    import sglang.srt.batch_invariant_ops.batch_invariant_ops as impl

    sgl_install.refuse_sglang_batch_invariant_library()
    assert getattr(impl.enable_batch_invariant_mode, "_isoexec_refused", False)
    # `maybe_enable_batch_invariant_mode` does `from sglang.srt.batch_invariant_ops import
    # enable_batch_invariant_mode` at CALL time, so the PACKAGE attribute is the one it reads.
    assert getattr(pkg.enable_batch_invariant_mode, "_isoexec_refused", False)

    before = sgl_install.aten_override_report()["refusal_calls"]
    pkg.enable_batch_invariant_mode()  # what ModelRunner.maybe_enable_batch_invariant_mode does
    rec = sgl_install.aten_override_report()
    assert rec["refusal_calls"] == before + 1, "the refusal must COUNT its calls: a zero count is a "
    assert rec["library_live"] is False, "no aten library after the call SGLang would have installed it in"
    sgl_install.assert_batch_invariant_library_absent("after the runner's call")


# ------------------------------------------------------------------------------------------------------
# checks/toolchain reports the evidence, not the deployment flag
# ------------------------------------------------------------------------------------------------------


def _deterministic_sa():
    return SimpleNamespace(enable_deterministic_inference=True)


def test_owner_is_the_declaration_only_when_there_is_no_library_to_ask(monkeypatch):
    monkeypatch.delitem(sys.modules, MOD, raising=False)
    monkeypatch.setattr(
        "isoexec.ops.mm.mm_runtime_seam.runtime_batch_invariant_mode_on",
        lambda: False,
    )
    assert aten_override_owner(server_args=_deterministic_sa()) == "sglang_deterministic"


def test_a_deterministic_deployment_whose_library_is_refused_is_not_reported_as_owning_aten(monkeypatch):
    """The bug S4 fixes: our SGLang host sets --enable-deterministic-inference AND refuses the
    library, so the declared answer named a library that is not there."""
    monkeypatch.setitem(sys.modules, MOD, SimpleNamespace(is_batch_invariant_mode_enabled=lambda: False))
    monkeypatch.setattr(
        "isoexec.ops.mm.mm_runtime_seam.runtime_batch_invariant_mode_on",
        lambda: False,
    )
    assert aten_override_owner(server_args=_deterministic_sa()) == "none"
    monkeypatch.setattr(
        "isoexec.ops.mm.mm_runtime_seam.runtime_batch_invariant_mode_on",
        lambda: True,
    )
    assert aten_override_owner(server_args=_deterministic_sa()) == "vllm_batch_invariant"


def test_both_libraries_live_is_reported_as_a_compound_no_peer_can_match(monkeypatch):
    monkeypatch.setitem(sys.modules, MOD, SimpleNamespace(is_batch_invariant_mode_enabled=lambda: True))
    monkeypatch.setattr(
        "isoexec.ops.mm.mm_runtime_seam.runtime_batch_invariant_mode_on",
        lambda: True,
    )
    got = aten_override_owner(server_args=_deterministic_sa())
    assert got == "vllm_batch_invariant+sglang_deterministic"
    assert got not in ("vllm_batch_invariant", "sglang_deterministic", "none")
