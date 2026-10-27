"""Process-local facts for native class queries, never executable artifacts.

Author definitions, dependencies and construction-affecting process setup must
remain fixed while the process lives. Clear this private cache or restart after
changing them. The declaration digest
is not a source-code fingerprint or a cross-worker compatibility receipt.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass, replace
import json
import os
from threading import RLock
from types import MappingProxyType
from typing import Any, Literal, cast

import torch

from isoexec.model.contract import ModelContract
from isoexec.model.v2.capture import capture
from isoexec.model.v2.capture_context import CAPTURE_DEFAULT_DTYPE
from isoexec.model.v2.metadata import prepare_metadata
from isoexec.model.v2.source import ModelSource
from isoexec.model.v2.text import text_inputs


@dataclass(frozen=True)
class CaptureProfile:
    input_profile: Literal["trainer", "engine"]
    max_tokens: int
    tokens: int
    device: str
    training: bool
    default_dtype: str
    default_device: str | None
    grad_enabled: bool
    inference_mode: bool
    autocast: tuple[tuple[str, bool, str], ...]


@dataclass(frozen=True)
class PreInstanceFacts:
    contract: ModelContract
    layer_count: int
    declaration_digest: str
    capture_profile: CaptureProfile

    @property
    def has_gdn(self) -> bool:
        from .state_providers import contract_providers

        return any(provider.gdn_cache_projection is not None for _ref, provider in contract_providers(self.contract))


_LIMIT = 8
_CACHE: OrderedDict[tuple[Any, ...], PreInstanceFacts] = OrderedDict()
_LOCK = RLock()


def _clear_cache() -> None:
    """Clear facts at a quiescent source-reload or test boundary."""
    with _LOCK:
        _CACHE.clear()


def _after_fork() -> None:
    # A child must inherit neither facts captured in another process nor a lock
    # held by a parent thread that no longer exists in the child.
    global _CACHE, _LOCK
    _CACHE = OrderedDict()
    _LOCK = RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _default_device() -> str | None:
    # In pinned PyTorch 2.11, get_default_device() allocates for an unindexed
    # device. Read its DeviceContext metadata without initializing CUDA instead.
    try:
        from torch.overrides import _get_current_function_mode_stack
        from torch.utils._device import DeviceContext
    except ImportError:
        return None  # An unsupported PyTorch context must bypass cache reuse.

    modes = _get_current_function_mode_stack()
    device = next((mode.device for mode in reversed(modes) if isinstance(mode, DeviceContext)),
                  torch.device("cpu"))
    if not isinstance(device, torch.device):
        return None
    if device.type == "cuda" and device.index is None and torch.cuda.is_initialized():
        device = torch.device("cuda", torch.cuda.current_device())
    return str(device)


def _profile(max_tokens: int, input_profile: Literal["trainer", "engine"]) -> CaptureProfile:
    if type(max_tokens) is not int or max_tokens < 4:
        raise ValueError("V2 pre-instance capture requires max_tokens >= 4")
    if input_profile not in ("trainer", "engine"):
        raise ValueError("V2 pre-instance input profile must be trainer or engine")
    return CaptureProfile(input_profile, max_tokens, 4, "cpu", False,
                          str(CAPTURE_DEFAULT_DTYPE), _default_device(),
                          torch.is_grad_enabled(), torch.is_inference_mode_enabled(),
                          tuple((device, torch.is_autocast_enabled(device), str(torch.get_autocast_dtype(device)))
                                for device in ("cpu", "cuda")))


def _ordered_key(value: Any) -> tuple[Any, ...]:
    """Preserve JSON-compatible Python types and author-visible mapping order."""
    if type(value) is dict:
        return (type(value), tuple((_ordered_key(key), _ordered_key(item)) for key, item in value.items()))
    if type(value) in (list, tuple):
        return (type(value), tuple(_ordered_key(item) for item in value))
    if type(value) is float:
        return (type(value), value.hex())  # Distinguish -0.0 from +0.0 as well.
    if type(value) in (str, int, bool, type(None)):
        return (type(value), value)
    # JSON encoding accepts some Python subclasses whose extra attributes an
    # author parser can observe. Preserve their existing behavior without reuse.
    raise TypeError("JSON-compatible Python subclasses need an uncached metadata capture")


def _immutable(value: Any) -> Any:
    """Copy only value records; refuse hidden mutable/executable state."""
    if type(value) in (str, int, float, bool, type(None)):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({_immutable(key): _immutable(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_immutable(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type) and getattr(value, "__dataclass_params__").frozen:
        return replace(value, **{field.name: _immutable(getattr(value, field.name)) for field in fields(value)})
    raise TypeError(f"V2 pre-instance facts cannot retain {type(value).__name__}; provide immutable value records")


def preinstance_facts(
    source: ModelSource, raw_config: Mapping[str, Any], *, max_tokens: int,
    input_profile: Literal["trainer", "engine"] = "engine",
) -> PreInstanceFacts:
    """Share one validated metadata capture among this process's native queries.

    The key describes construction and capture inputs, not verified source code.
    Native ranks/groups and cache projection policies are applied after lookup.
    Misses serialize because export and author callbacks need not be thread-safe.
    Exceptions publish nothing; a later call may retry the same configuration.
    """
    raw = deepcopy(dict(raw_config))
    # Match the existing engine JSON contract without changing tuples, Python
    # scalar types, or mapping order passed to the author's config parser.
    json.dumps(raw, allow_nan=False)
    profile = _profile(max_tokens, input_profile)
    try:
        ordered_raw = _ordered_key(raw)
    except TypeError:
        ordered_raw = None
    cacheable = profile.default_device is not None and ordered_raw is not None
    key = (source.package, source.api_version, ordered_raw, profile)
    with _LOCK:
        found = _CACHE.get(key) if cacheable else None
        if found is not None:
            _CACHE.move_to_end(key)
            return found
        model = source.build_meta(raw).eval()
        examples = text_inputs(model, device=profile.device, tokens=profile.tokens,
                               max_tokens=profile.max_tokens, profile=profile.input_profile)
        captured = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes,
                           root_layouts=examples.root_layouts, seq=examples.seq)
        metadata = prepare_metadata(model, captured)
        result = PreInstanceFacts(cast(ModelContract, _immutable(metadata.contract)), metadata.layer_count,
                                  metadata.config.digest, profile)
        if cacheable:
            _CACHE[key] = result
            if len(_CACHE) > _LIMIT:
                _CACHE.popitem(last=False)
        return result


__all__ = ["CaptureProfile", "PreInstanceFacts", "preinstance_facts"]
