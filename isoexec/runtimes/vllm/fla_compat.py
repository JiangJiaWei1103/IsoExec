"""Compatibility alias for vLLM's relocated Flash Linear Attention package."""

from __future__ import annotations

import importlib
import logging
import sys
from collections.abc import Callable, MutableMapping
from types import ModuleType

logger = logging.getLogger(__name__)

_OLD_ROOT = "vllm.model_executor.layers.fla"
_OLD_OPS = f"{_OLD_ROOT}.ops"
_NEW_ROOT = "vllm.third_party.flash_linear_attention"
_NEW_OPS = f"{_NEW_ROOT}.ops"

_OP_MODULES = (
    "chunk",
    "chunk_delta_h",
    "chunk_o",
    "chunk_scaled_dot_kkt",
    "cumsum",
    "fused_recurrent",
    "fused_sigmoid_gating",
    "index",
    "l2norm",
    "layernorm_guard",
    "op",
    "solve_tril",
    "utils",
    "wy_fast",
)


def _is_missing_namespace(error: ModuleNotFoundError, namespace: str) -> bool:
    missing = error.name or ""
    return missing == namespace or namespace.startswith(missing + ".")


def install_fla_namespace_compat(
    *,
    import_module: Callable[[str], ModuleType] = importlib.import_module,
    modules: MutableMapping[str, ModuleType] | None = None,
) -> bool:
    """Alias vLLM 0.28's FLA package onto the pre-0.28 import path.

    Older supported vLLM builds keep ``model_executor.layers.fla`` and are left
    untouched. Newer builds moved the same internal package under
    ``third_party.flash_linear_attention``. IsoExec's established imports and
    compatibility inventory continue to name the old path, so one process-local
    alias preserves both versions without changing either runtime package.

    This must run only after vLLM has selected the worker CUDA device: importing
    FLA leaf modules can initialize Triton.
    """
    target_modules = sys.modules if modules is None else modules
    try:
        import_module(_OLD_OPS)
    except ModuleNotFoundError as error:
        if not _is_missing_namespace(error, _OLD_OPS):
            raise
    else:
        return False

    try:
        layers = import_module("vllm.model_executor.layers")
        new_root = import_module(_NEW_ROOT)
        new_ops = import_module(_NEW_OPS)
    except ModuleNotFoundError as error:
        if _is_missing_namespace(error, _NEW_OPS):
            return False
        raise

    target_modules.setdefault(_OLD_ROOT, new_root)
    target_modules.setdefault(_OLD_OPS, new_ops)
    setattr(layers, "fla", new_root)
    setattr(new_root, "ops", new_ops)

    for name in _OP_MODULES:
        module = import_module(f"{_NEW_OPS}.{name}")
        target_modules.setdefault(f"{_OLD_OPS}.{name}", module)
        setattr(new_ops, name, module)

    logger.info("[isoexec-vllm] aliased %s onto relocated %s", _OLD_OPS, _NEW_OPS)
    return True


__all__ = ["install_fla_namespace_compat"]
