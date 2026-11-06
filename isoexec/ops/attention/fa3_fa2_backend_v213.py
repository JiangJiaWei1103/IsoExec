"""Opt-in packed BF16 FA3 forward with native FA2 deterministic backward.

This adapter is qualified against one pinned SDK. It registers only the trainable
THD forward overload at quiescent worker startup. Stock CUDA backward remains
installed; no dispatcher, algorithm or SDK choice changes inside a forward or
backward call. Other attention profiles require their own qualification.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import inspect
from pathlib import Path
from threading import RLock
from typing import Any, Protocol, cast

import torch
from torch.library import Library

from isoexec.ops.attention.fa3_dims import require_fa3_forward


RECIPE = "isoexec_fa3_fwd_fa2_bwd_thd_bf16_v213"
FA3_SOURCE_SHA256 = "4d6fda24a42030da863c9765a173028be1fa3fb6d75b7f0fea492a7603af8cdd"
_FORWARD_ARGUMENTS = (
    "query", "key", "value", "cum_seq_q", "cum_seq_k", "max_q", "max_k",
    "dropout_p", "is_causal", "return_debug_mask", "scale", "window_size_left",
    "window_size_right", "seqused_k", "alibi_slopes", "block_table", "out", "num_splits",
)
# The SDK helper also serves its separate inplace adapter; the trainable ATen
# default overload itself has no ``out`` argument.
_SCHEMA_ARGUMENTS = tuple(name for name in _FORWARD_ARGUMENTS if name != "out")
_LOCK = RLock()


class _Forward(Protocol):
    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
        cum_seq_q: torch.Tensor | None, cum_seq_k: torch.Tensor | None,
        max_q: int, max_k: int, dropout_p: float, is_causal: bool, return_debug_mask: bool,
        *, scale: float | None = None, window_size_left: int = -1, window_size_right: int = -1,
        seqused_k: torch.Tensor | None = None, alibi_slopes: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None, out: torch.Tensor | None = None,
        num_splits: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]: ...


def _cpp_setter() -> Callable[[bool], None]:
    setter = getattr(torch._C, "_set_sdp_use_fa3", None)
    if not callable(setter):
        raise RuntimeError(f"{RECIPE}: pinned C++ FA3 admission setter is unavailable")
    return cast(Callable[[bool], None], setter)


def sdk_forward() -> tuple[_Forward, Callable[[], None]]:
    """Inspect the real SDK before a kernel import or dispatcher registration.

    This helper is also the native CPU ABI preflight. Loading the native FA3
    extension is returned separately and runs only at CUDA worker activation.
    """
    if str(torch.__version__) != "2.13.0+cu130" or torch.version.cuda != "13.0":
        raise RuntimeError(f"{RECIPE}: requires qualified Torch 2.13.0+cu130; got {torch.__version__}")
    from torch.nn.attention import _fa3, varlen

    source = Path(inspect.getfile(_fa3))
    if hashlib.sha256(source.read_bytes()).hexdigest() != FA3_SOURCE_SHA256:
        raise RuntimeError(f"{RECIPE}: FA3 source changed; qualify this SDK before activation")
    forward = getattr(_fa3, "_fa3_flash_attention_forward_impl_default", None)
    loader = getattr(_fa3, "_fa3_import_module", None)
    if not callable(forward) or not callable(loader) or tuple(inspect.signature(forward).parameters) != _FORWARD_ARGUMENTS:
        raise RuntimeError(f"{RECIPE}: FA3 forward callable ABI changed")
    schema = torch.ops.aten._flash_attention_forward.default._schema
    if tuple(argument.name for argument in schema.arguments) != _SCHEMA_ARGUMENTS or len(schema.returns) != 5:
        raise RuntimeError(f"{RECIPE}: trainable flash forward operator ABI changed")
    if not {"num_splits", "enable_gqa"}.issubset(inspect.signature(varlen.varlen_attn).parameters):
        raise RuntimeError(f"{RECIPE}: public varlen caller lacks the qualified split/GQA settings")
    _cpp_setter()
    return cast(_Forward, forward), lambda: cast(Callable[[str], None], loader)("flash_attn_interface")


def validate_forward(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
    cum_seq_q: torch.Tensor | None, cum_seq_k: torch.Tensor | None,
    max_q: int, max_k: int, dropout_p: float, is_causal: bool, return_debug_mask: bool,
    *, window_size_left: int = -1, window_size_right: int = -1,
    seqused_k: torch.Tensor | None = None, alibi_slopes: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None, out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> None:
    """Refuse unqualified metadata before dispatch; no Tensor data or CUDA reads.

    Actual cumulative-offset values and packed lengths remain the native caller's
    validated input contract. This does not copy offsets to the host or infer a
    different sequence layout.
    """
    if any(tensor.ndim != 3 for tensor in (query, key, value)) or cum_seq_q is None or cum_seq_k is None:
        raise RuntimeError(f"{RECIPE}: requires packed 3D THD Q/K/V and explicit cumulative offsets; dense SDPA is unqualified")
    if any(tensor.device.type != "cuda" or tensor.device != query.device or tensor.dtype != torch.bfloat16
           for tensor in (query, key, value)):
        raise RuntimeError(f"{RECIPE}: requires same-device CUDA BF16 Q/K/V; FP8/FP16/CPU profiles are unqualified")
    width = query.shape[-1]
    if (not 0 < width <= 256 or width % 8 or key.shape[-1] != width or value.shape[-1] != width
            or key.shape != value.shape or min(query.shape[0], key.shape[0], query.shape[1], key.shape[1]) < 1
            or query.shape[1] % key.shape[1] or any(tensor.stride(-1) != 1 for tensor in (query, key, value))):
        raise RuntimeError(f"{RECIPE}: requires nonempty matching Q/K/V widths <=256, aligned by 8, and native GQA geometry")
    if (any(offsets.ndim != 1 or offsets.dtype != torch.int32 or offsets.device != query.device
            or offsets.numel() < 2 or not offsets.is_contiguous() for offsets in (cum_seq_q, cum_seq_k))
            or cum_seq_q.shape != cum_seq_k.shape
            or type(max_q) is not int or type(max_k) is not int
            or not 1 <= max_q <= query.shape[0] or not 1 <= max_k <= key.shape[0]):
        raise RuntimeError(f"{RECIPE}: requires contiguous CUDA int32 cumulative offsets and valid host maximum lengths")
    if (dropout_p != 0.0 or is_causal is not True or return_debug_mask is not False
            or window_size_left != -1 or window_size_right not in (-1, 0)
            or type(num_splits) is not int or num_splits != 1
            or any(item is not None for item in (seqused_k, alibi_slopes, block_table, out))):
        raise RuntimeError(f"{RECIPE}: only causal dropout=0, num_splits=1, nonpaged out-of-place attention is qualified")


@dataclass
class _Handle:
    library: Library | None

    def remove(self) -> None:
        # Releasing this fragment restores the original CUDA forward. The
        # profile never enables FA3's broad C++ FP8 admission flag.
        self.library = None


_HANDLE: _Handle | None = None


def _require_owner() -> None:
    from torch.nn import attention

    if _HANDLE is None or _HANDLE.library is None or attention.current_flash_attention_impl() != RECIPE:
        raise RuntimeError(f"{RECIPE}: worker attention registration changed or was retired")


def require_active() -> None:
    """Check the live owner and fixed algorithm policy before native forward."""
    _require_owner()
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError(f"{RECIPE}: requires deterministic algorithms with warn_only=False")


def _wrap(forward: _Forward) -> _Forward:
    def run(
        query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
        cum_seq_q: torch.Tensor | None, cum_seq_k: torch.Tensor | None,
        max_q: int, max_k: int, dropout_p: float, is_causal: bool, return_debug_mask: bool,
        *, scale: float | None = None, window_size_left: int = -1, window_size_right: int = -1,
        seqused_k: torch.Tensor | None = None, alibi_slopes: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None, out: torch.Tensor | None = None,
        num_splits: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        validate_forward(query, key, value, cum_seq_q, cum_seq_k, max_q, max_k,
                         dropout_p, is_causal, return_debug_mask, window_size_left=window_size_left,
                         window_size_right=window_size_right, seqused_k=seqused_k, alibi_slopes=alibi_slopes,
                         block_table=block_table, out=out, num_splits=num_splits)
        require_fa3_forward(query.shape[-1], value.shape[-1], where=RECIPE)
        require_active()
        result = forward(query, key, value, cum_seq_q, cum_seq_k, max_q, max_k,
                         dropout_p, is_causal, return_debug_mask, scale=scale,
                         window_size_left=window_size_left, window_size_right=window_size_right,
                         seqused_k=seqused_k, alibi_slopes=alibi_slopes, block_table=block_table,
                         out=out, num_splits=num_splits)
        output, lse, seed, offset, debug = result
        if (output.shape != query.shape or output.dtype != query.dtype or output.device != query.device
                or lse.shape != (query.shape[1], query.shape[0]) or lse.dtype != torch.float32
                or lse.device != query.device or not lse.is_contiguous()
                or seed is None or offset is None or debug is None
                or seed.dtype != torch.uint64 or seed.shape != (2,) or seed.device != query.device
                or offset.dtype != torch.uint64 or offset.ndim != 0 or offset.device != query.device
                or debug.dtype != query.dtype or debug.numel() != 0 or debug.device != query.device):
            raise RuntimeError(f"{RECIPE}: saved FA3 output/auxiliary metadata differs from the qualified FA2 backward ABI")
        return result
    return run


def _receipt() -> dict[str, Any]:
    return {"recipe": RECIPE, "forward": "FA3", "backward": "stock_FA2",
            "torch_version": str(torch.__version__), "fa3_source_sha256": FA3_SOURCE_SHA256,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            # The SDK has a setter but no getter. Report policy separately from
            # measured public algorithm flags; do not fabricate a C++ readback.
            "cpp_fa3_flag_policy": False, "cpp_fa3_flag_readback": None}


def activate() -> dict[str, Any]:
    """Install once before model execution; re-enter only the same owned profile."""
    global _HANDLE
    from torch.nn import attention

    with _LOCK:
        if _HANDLE is not None:
            _require_owner()
            torch.use_deterministic_algorithms(True, warn_only=False)
            return _receipt()
        forward, load = sdk_forward()
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
            raise RuntimeError(f"{RECIPE}: requires a qualified SM90 CUDA worker")
        load()
        previous = attention.current_flash_attention_impl()
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

        def register() -> _Handle:
            global _HANDLE
            _cpp_setter()(False)
            library = Library("aten", "IMPL", "CUDA")
            library.impl("_flash_attention_forward", _wrap(forward), "CUDA")
            _HANDLE = _Handle(library)
            return _HANDLE

        attention.register_flash_attention_impl(RECIPE, register_fn=register)
        try:
            attention.activate_flash_attention_impl(RECIPE)
            torch.use_deterministic_algorithms(True, warn_only=False)
            require_active()
            return _receipt()
        except BaseException:
            if attention.current_flash_attention_impl() == RECIPE:
                attention.restore_flash_attention_impl()
            if _HANDLE is not None:
                _HANDLE.remove()
                _HANDLE = None
            if previous is not None:
                attention.activate_flash_attention_impl(previous)
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
            raise


__all__ = ["RECIPE", "FA3_SOURCE_SHA256", "activate", "require_active", "sdk_forward", "validate_forward"]
