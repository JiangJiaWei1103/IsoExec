"""L0 (CPU): registering this package with SGLang must be VERIFIED, not assumed (S2).

SGLang resolves an architecture through ``srt/models/registry.py``. Two properties of that code make
an unverified registration dangerous rather than merely unlucky:

* ``import_model_classes(package, strict=False)`` imports every module of the external package inside a
  ``try/except Exception`` and, on failure, emits ``logger.warning("Ignore import error ...")`` and moves
  on (``registry.py:100-107``). The architecture is then simply absent.
* ``_normalize_archs`` appends ``TransformersForCausalLM`` whenever a requested architecture is not in
  the registry (``registry.py:71-76``), so ``resolve_model_cls`` serves the checkpoint on the HF
  Transformers backend instead of raising.

Together: one broken import anywhere in this package silently swaps the model the engine runs, and every
logprob the deployment produces is some other model's. ``entry.assert_registered`` closes that.

Most cases here run against a registry stub (sglang is never imported); the last one drives SGLang's own
``import_model_classes`` over a deliberately broken package and needs the pinned SGLang venv.
"""

from types import SimpleNamespace

import pytest

from isoexec.runtimes.sglang import entry


def _stub(models: dict):
    return SimpleNamespace(models=dict(models))


def test_both_architectures_are_verified_by_identity():
    got = entry.assert_registered(_stub(entry.ARCH_CLASSES))
    assert set(got) == {entry.DENSE_ARCH, entry.HYBRID_ARCH}
    assert set(got.values()) == {"registered"}


def test_a_missing_architecture_refuses_and_names_the_silent_fallback():
    with pytest.raises(entry.RegistrationError) as excinfo:
        entry.assert_registered(_stub({}))
    msg = str(excinfo.value)
    assert "TransformersForCausalLM" in msg
    assert entry.HYBRID_ARCH in msg or entry.DENSE_ARCH in msg


def test_one_registered_architecture_is_not_enough():
    """The hybrid and the dense arch come from the same module; a registry holding only one of them is
    a half-import, and the missing one is the checkpoint that would fall back."""
    with pytest.raises(entry.RegistrationError):
        entry.assert_registered(_stub({entry.DENSE_ARCH: entry.ARCH_CLASSES[entry.DENSE_ARCH]}))


def test_a_look_alike_class_refuses_on_identity_not_on_name():
    """Two copies of this package on sys.path give two distinct classes with the SAME __name__; the
    engine would build the other one. Only an identity check sees that."""
    impostor = type(entry.HYBRID_ARCH, (object,), {"ARCH": entry.HYBRID_ARCH})
    models = dict(entry.ARCH_CLASSES)
    models[entry.HYBRID_ARCH] = impostor
    with pytest.raises(entry.RegistrationError) as excinfo:
        entry.assert_registered(_stub(models))
    assert "sys.path" in str(excinfo.value)


def test_register_sets_the_env_and_can_skip_verification():
    env: dict = {}
    assert entry._register_model_to_sglang(env, verify=False) == entry.SGLANG_EXTERNAL_MODEL_PACKAGE
    assert env["SGLANG_EXTERNAL_MODEL_PACKAGE"] == entry.SGLANG_EXTERNAL_MODEL_PACKAGE


def test_a_broken_import_is_swallowed_by_sglang_and_caught_by_us(tmp_path, monkeypatch):
    """The end-to-end shape of the hazard, against SGLang's real registry code: break an import inside
    the external package and observe (1) SGLang returns an EMPTY arch map without raising, and (2) our
    assertion turns that into a refusal."""
    registry = pytest.importorskip(
        "sglang.srt.models.registry", reason="needs the pinned SGLang venv (/mnt/local_store/venvs/sglang-core_model)"
    )
    pkg = tmp_path / "isoexec_broken_external_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "entry.py").write_text("raise ImportError('deliberate: a dependency this package needs is missing')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    registry.import_model_classes.cache_clear()
    try:
        found = registry.import_model_classes("isoexec_broken_external_pkg", strict=False)
    finally:
        registry.import_model_classes.cache_clear()
    assert found == {}, "SGLang stopped swallowing import errors; re-read registry.py:100-107"

    with pytest.raises(entry.RegistrationError):
        entry.assert_registered(_stub(found))
