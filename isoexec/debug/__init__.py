"""Tracing, refusal diagnostics, replay, and investigation tools.

Per-region output tracing is enabled by ``ISOEXEC_DEBUG_TRACE``. Refusal capture
and trainer checks use their own integration hooks and settings. The exports
below are lazy tracing helpers; importing this package loads no runtime, Torch,
or CUDA modules, so standalone comparison tools remain stdlib-only.
"""

_LAZY = {
    "install_debug_hooks": (".install", "install_debug_hooks"),
    "install_gdn_layer_hooks": (".install", "install_gdn_layer_hooks"),
    "install_layer_context_hooks": (".install", "install_layer_context_hooks"),
    "hooks_coverage": (".install", "coverage"),
    "digest_backend": (".thash", "digest_backend"),
    "preload_digest": (".thash", "preload"),
    "segment_axis": (".thash", "segment_axis"),
    "layer_context": (".trace", "layer_context"),
    "tensor_digest": (".thash", "tensor_digest"),
    "digest_ladder": (".thash", "digest_ladder"),
    "ladder_for": (".thash", "ladder_for"),
    "segment_digests": (".thash", "segment_digests"),
    "wrap_region": (".trace", "wrap_region"),
    "set_step": (".trace", "set_step"),
    "flush": (".trace", "flush"),
}

__all__ = sorted(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        import importlib

        mod, attr = _LAZY[name]
        return getattr(importlib.import_module(mod, __name__), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
