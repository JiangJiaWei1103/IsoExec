"""The ``isoexec`` vLLM model loader: instantiate, then load NOTHING (design 04 section 3.1).

vLLM's model build is two steps behind one interface (``BaseModelLoader.load_model``,
``base_loader.py:43-82``): ``initialize_model(...)`` under ``set_default_torch_dtype`` and the target
device context, then ``self.load_weights(model, model_config)``. For us the first step is the WHOLE
build -- ``UnifiedModelVLLMWrapper.__init__`` runs ``shard()``, which materializes every parameter
and loads the checkpoint through the dialect map on this rank's shard. By the time the second step
is reached there is nothing left to load.

Before this loader existed, vLLM ran its DEFAULT loader, which opens the checkpoint's safetensors
files and hands the model an iterator of HF-named tensors (``default_loader.py:427``); the wrapper's
``load_weights`` sniffed the first name, recognized the HF dialect and abandoned the iterator with a
print. That is a whole checkpoint's worth of file opens and mmaps -- and, when the loader's own
progress bar is on, a read of every tensor's bytes -- performed so the result can be discarded. It
also left ``load_weights`` with two callers of different shapes, only one of which was real.

Registering a loader removes the step instead of discarding its output. ``register_model_loader``
(``model_executor/model_loader/__init__.py:72-122``) puts this class in
``_LOAD_FORMAT_TO_MODEL_LOADER`` under the name ``isoexec``; ``LoadConfig.load_format`` is typed
``str | LoadFormats`` where ``LoadFormats`` is ``Any`` at runtime (``config/load.py:15-29``), so the
name passes validation, and ``get_model_loader`` dispatches on it (``__init__.py:125-130``).
``_engine_kwargs_for_model`` returns ``load_format="isoexec"`` so a caller that asks for the
unified model gets the loader that matches it.

Registration is an import side effect, so this module is imported by ``register_plugin``,
which runs in the driver and in every worker.
"""

from __future__ import annotations

import logging
from importlib import import_module
from typing import Any

from torch import nn

logger = logging.getLogger(__name__)

#: The ``LoadConfig.load_format`` value that selects this loader.
LOAD_FORMAT = "isoexec"


def _loader_base():
    """vLLM's ``BaseModelLoader``, imported at call time so this module has no vLLM import cost."""
    module: Any = import_module("vllm.model_executor.model_loader.base_loader")
    return module.BaseModelLoader


def _build_loader_cls() -> type:
    module: Any = import_module("vllm.model_executor.model_loader")
    register_model_loader = module.register_model_loader

    BaseModelLoader = _loader_base()

    @register_model_loader(LOAD_FORMAT)
    class IsoExecModelLoader(BaseModelLoader):
        """Loads nothing: ``shard()`` inside the model's ``__init__`` already did.

        ``load_model`` is inherited unchanged, so the model is still instantiated inside
        ``set_default_torch_dtype(model_config.dtype)`` and the target device context (which is what
        puts every allocation in vLLM's ``weights`` memory pool, for sleep/wake), and
        ``process_weights_after_loading`` still runs after it.
        """

        def download_model(self, model_config) -> None:
            """Nothing to fetch: ``shard()`` reads the checkpoint itself, from the path
            ``model_config.model`` names, at the moment it materializes each parameter."""

        def load_weights(self, model: nn.Module, model_config) -> None:
            """A no-op -- but only for a model that really did load itself.

            Identified by TYPE, not by duck-typing an attribute: ``load_format="isoexec"`` on any
            other architecture would skip weight loading silently and serve a randomly-initialized
            model, which reads as a bad checkpoint rather than as a misconfiguration.
            ``UnifiedModelVLLMHybridWrapper`` subclasses ``UnifiedModelVLLMWrapper``, so one check
            covers both capability tuples. Imported here rather than at module scope so registering
            the load format costs no wrapper import.
            """
            from .wrapper import UnifiedModelVLLMWrapper
            from .v2 import V2VLLMWrapper

            if not isinstance(model, (UnifiedModelVLLMWrapper, V2VLLMWrapper)):
                raise RuntimeError(
                    f"[isoexec-vllm] load_format={LOAD_FORMAT!r} selected the IsoExec loader, which loads "
                    f"nothing because the unified-model wrapper loads itself in __init__ -- but "
                    f"{type(model).__name__} is not a {UnifiedModelVLLMWrapper.__name__}. Use "
                    "load_format='auto' for this model, or hf_overrides={'architectures': "
                    "['IsoExecUnifiedModelForCausalLM']} for this loader."
                )
            if not model._materialized:
                raise RuntimeError(
                    f"[isoexec-vllm] load_format={LOAD_FORMAT!r}: {type(model).__name__} exists but its "
                    "shard() did not run, so nothing is loaded and this loader would leave it that way. "
                    "The wrapper's __init__ runs shard() itself; a model that reached "
                    "here unmaterialized means that install was skipped or swallowed."
                )
            logger.info(
                "[isoexec-vllm] load_format=%s: no checkpoint read here; shard() loaded %s at construction",
                LOAD_FORMAT,
                model.load_report,
            )

    return IsoExecModelLoader


_LOADER_CLS: type | None = None


def install_loader() -> type:
    """Register the ``isoexec`` load format in this process and return the loader class. Idempotent."""
    global _LOADER_CLS
    if _LOADER_CLS is None:
        _LOADER_CLS = _build_loader_cls()
    return _LOADER_CLS


__all__ = ["LOAD_FORMAT", "install_loader"]
