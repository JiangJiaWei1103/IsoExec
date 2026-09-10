"""L0 (CPU): the registered ``isoexec`` vLLM model loader (M7 V5).

The GPU half of this item -- that no safetensors file is opened after ``shard()`` returns -- is
measured by ``gate_vllm_engine.py`` (``count_checkpoint_reads``, reported as
``gate.json:checkpoint_reads`` and on the RESULT line), because it needs a real engine build. What is
pinned here is everything that can be answered without one: the load format is registered and
dispatches to our class, the loader reads nothing, and it refuses a model that did not load itself.
"""

from types import SimpleNamespace

import pytest

from isoexec.runtimes.vllm.loader import (
    LOAD_FORMAT,
    install_loader,
)

pytest.importorskip("vllm", reason="the loader subclasses vLLM's BaseModelLoader")


def test_the_load_format_is_registered_and_dispatches_to_our_loader():
    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader import get_model_loader

    cls = install_loader()
    loader = get_model_loader(LoadConfig(load_format=LOAD_FORMAT))
    assert isinstance(loader, cls)


def test_the_load_format_survives_LoadConfig_validation():
    """``LoadConfig`` is a pydantic dataclass with ``extra="forbid"``, so a name vLLM's ``LoadFormats``
    literal does not list would be a real risk. It is not: the field is ``str | LoadFormats`` and
    ``LoadFormats`` is ``Any`` outside TYPE_CHECKING (``config/load.py:15-29``)."""
    from vllm.config.load import LoadConfig

    assert LoadConfig(load_format=LOAD_FORMAT).load_format == LOAD_FORMAT


def test_installation_is_idempotent():
    assert install_loader() is install_loader()


def test_it_subclasses_BaseModelLoader_and_inherits_load_model_unchanged():
    """``load_model`` is what puts the build inside ``set_default_torch_dtype`` and the target device
    context -- which is what lands every allocation in vLLM's ``weights`` memory pool for sleep/wake.
    Overriding it would be the way to lose that silently."""
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader

    cls = install_loader()
    assert issubclass(cls, BaseModelLoader)
    assert "load_model" not in vars(cls)
    assert cls.load_model is BaseModelLoader.load_model


def test_load_weights_reads_nothing_for_a_model_that_loaded_itself(monkeypatch):
    import safetensors
    import safetensors.torch
    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader import weight_utils

    opened = []
    for mod, attr in (
        (safetensors, "safe_open"),
        (safetensors.torch, "load_file"),
        (weight_utils, "safe_open"),
        (weight_utils, "load_file"),
    ):
        if hasattr(mod, attr):
            monkeypatch.setattr(mod, attr, lambda *a, **k: opened.append((a, k)))

    from isoexec.runtimes.vllm.wrapper import (
        UnifiedModelVLLMWrapper,
    )

    loader = install_loader()(LoadConfig(load_format=LOAD_FORMAT))
    # A real instance of the wrapper type, with __init__ (which builds a whole model) bypassed: the
    # loader identifies its model by TYPE, so the stand-in has to have the type.
    model = UnifiedModelVLLMWrapper.__new__(UnifiedModelVLLMWrapper)
    model._materialized = True
    model.load_report = {"loaded": 167}
    assert loader.load_weights(model, SimpleNamespace(model="/nonexistent")) is None
    assert loader.download_model(SimpleNamespace(model="/nonexistent")) is None
    assert opened == []


def test_load_weights_refuses_a_foreign_model_by_type():
    """``load_format="isoexec"`` on someone else's architecture would otherwise skip weight loading in
    silence and serve random weights -- which reads as a bad checkpoint, not a misconfiguration.

    The identification is ``isinstance``, not a duck-typed attribute: a model that happens to carry
    ``_materialized`` for its own reasons must not be mistaken for ours."""
    from vllm.config.load import LoadConfig

    loader = install_loader()(LoadConfig(load_format=LOAD_FORMAT))
    for impostor in (SimpleNamespace(), SimpleNamespace(_materialized=True, load_report={"loaded": 1})):
        with pytest.raises(RuntimeError, match="is not a UnifiedModelVLLMWrapper"):
            loader.load_weights(impostor, SimpleNamespace(model="/nonexistent"))


def test_load_weights_refuses_our_own_model_if_shard_did_not_run():
    from vllm.config.load import LoadConfig

    from isoexec.runtimes.vllm.wrapper import (
        UnifiedModelVLLMWrapper,
    )

    loader = install_loader()(LoadConfig(load_format=LOAD_FORMAT))
    model = UnifiedModelVLLMWrapper.__new__(UnifiedModelVLLMWrapper)
    model._materialized = False
    with pytest.raises(RuntimeError, match="shard\\(\\) did not run"):
        loader.load_weights(model, SimpleNamespace(model="/nonexistent"))


def test_the_hybrid_wrapper_is_accepted_by_the_same_check():
    """One ``isinstance`` covers both capability tuples because the hybrid class subclasses the dense
    one; if that inheritance were ever flattened, the hybrid model would start being refused."""
    from isoexec.runtimes.vllm.wrapper import (
        UnifiedModelVLLMHybridWrapper,
        UnifiedModelVLLMWrapper,
    )

    assert issubclass(UnifiedModelVLLMHybridWrapper, UnifiedModelVLLMWrapper)


def test_engine_kwargs_ask_for_this_load_format():
    from isoexec.runtimes.vllm.registration import (
        _engine_kwargs_for_model,
    )

    cfg = SimpleNamespace(layers=(), mtp=None)
    assert _engine_kwargs_for_model({}, cfg)["load_format"] == LOAD_FORMAT


def test_the_plugin_installs_the_loader_in_every_process():
    """`get_model_loader` resolves the format WORKER-side, so registering it only where the kwargs
    were built would fail exactly at TP>1 / multiprocessing."""
    import inspect

    from isoexec.runtimes.vllm import registration

    src = inspect.getsource(registration.register_plugin)
    assert "install_loader()" in src
