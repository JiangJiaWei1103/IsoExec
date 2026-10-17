"""Realize projected GDN state with vLLM's native recurrent-pool layer."""

from __future__ import annotations

import logging
from typing import Any, Protocol
from importlib import import_module

import torch
from torch import nn

from isoexec.runtimes.engine_ops import BindingError
from isoexec.runtimes.projection import ProjectedGDNState

logger = logging.getLogger(__name__)


class LiveGDN(Protocol):
    """Live storage and local geometry supplied by either authored model API."""

    @property
    def key_heads(self) -> int: ...

    @property
    def value_heads(self) -> int: ...

    @property
    def key_head_dim(self) -> int: ...

    @property
    def value_head_dim(self) -> int: ...

    def conv_weight(self) -> torch.Tensor: ...
    def a_log(self) -> torch.Tensor: ...
    def dt_bias(self) -> torch.Tensor: ...


def _state_layer_base():
    """``(nn.Module, MambaBase)`` imported only after vLLM selects the worker device."""
    module: Any = import_module("vllm.model_executor.layers.mamba.abstract")
    return module.MambaBase


_STATE_CLS: type[Any] | None = None


def state_layer_cls() -> type[Any]:
    """Build the concrete MambaBase subclass once without importing vLLM at module import time."""
    global _STATE_CLS
    if _STATE_CLS is not None:
        return _STATE_CLS
    MambaBase = _state_layer_base()
    backend: Any = import_module("vllm.v1.attention.backends.registry")
    MambaAttentionBackendEnum = backend.MambaAttentionBackendEnum

    class GDNStateLayer(nn.Module, MambaBase):
        """Own one recurrent pool and vLLM cache-slot mapping."""

        def __init__(
            self,
            *,
            vllm_config,
            prefix: str,
            live: LiveGDN,
            projection: ProjectedGDNState,
            chunk_size: int,
            min_pages: bool,
        ):
            super().__init__()
            self.prefix = prefix
            # a list, not a submodule: the mixer's params must not be double-registered
            self._live = [live]
            self.projection = projection
            self.min_pages = bool(min_pages)
            self.chunk_size = int(chunk_size)
            self.max_num_seqs = int(vllm_config.scheduler_config.max_num_seqs)
            self.kv_cache = (torch.tensor([]), torch.tensor([]))
            ctx = vllm_config.compilation_config.static_forward_context
            if prefix in ctx:
                raise ValueError(f"duplicate layer name {prefix!r} in vLLM's static forward context")
            ctx[prefix] = self
            self._pool_buffers: dict[str, str] = {}
            self._cc = self._build_pool()

        @property
        def mamba_type(self):
            return MambaAttentionBackendEnum.GDN_ATTN

        def get_state_shape(self):
            if self.min_pages:
                from isoexec.ops.gdn import GDN_CPR_MIN_STATE_SHAPES

                return GDN_CPR_MIN_STATE_SHAPES
            return (self.projection.conv_shape, self.projection.ssm_shape)

        def get_state_dtype(self):
            from isoexec.schema import torch_dtype

            return (torch_dtype(self.projection.conv_dtype), torch_dtype(self.projection.ssm_dtype))

        def pool(self):
            return self._cc

        def _build_pool(self):
            """Allocate the layer's recurrent pool from live shard dimensions and sequence capacity."""
            utils: Any = import_module("vllm.third_party.flash_linear_attention.ops.utils")
            FLA_CHUNK_SIZE = utils.FLA_CHUNK_SIZE
            gdn: Any = import_module("isoexec.ops.gdn")
            build_pool = gdn.build_state_pool

            if int(FLA_CHUNK_SIZE) != self.chunk_size:
                raise BindingError(
                    f"{self.prefix}: selected gdn.core chunk_size {self.chunk_size} "
                    f"!= vLLM's pinned chunk {FLA_CHUNK_SIZE}"
                )
            live = self._live[0]
            conv_weight = live.conv_weight()
            if conv_weight.is_meta:
                raise BindingError(
                    f"{self.prefix}: the pool is allocated in __init__ and sized off the LIVE parameters, "
                    "so the state layer must be constructed after shard()"
                )
            dk, dv = live.key_head_dim, live.value_head_dim
            hk_local, hv_local = live.key_heads, live.value_heads
            cc = build_pool(
                max_num_seqs=self.max_num_seqs,
                chunk_size=self.chunk_size,
                on_alloc=self._register_pool_tensor,
                conv_weight=conv_weight,
                conv_bias=None,
                A_log=live.a_log(),
                dt_bias=live.dt_bias(),
                num_k_heads=hk_local,
                head_k_dim=dk,
                num_v_heads=hv_local,
                head_v_dim=dv,
                activation="silu",
                dtype=conv_weight.dtype,
                device=conv_weight.device,
            )
            cc.lazy_resync = True
            logger.info(
                "[isoexec-vllm] %s: %s pool built in __init__ (C=%d, capacity=%d, slot_map=%d)",
                self.prefix,
                type(cc).__name__,
                self.chunk_size,
                self.max_num_seqs,
                int(getattr(cc, "slot2row").numel()),
            )
            return cc

        def _register_pool_tensor(self, name: str, tensor: torch.Tensor) -> None:
            """Register each newly allocated recurrent-state tensor as a module buffer."""
            buf = "cpr_" + name.lstrip("_")
            self.register_buffer(buf, tensor, persistent=False)
            self._pool_buffers[name] = buf

        def assert_pool_buffers_current(self) -> None:
            """Verify that registered buffers still reference the recurrent pool's current tensors."""
            for name, buf in self._pool_buffers.items():
                if getattr(self._cc, name) is not self._buffers[buf]:
                    raise BindingError(
                        f"{self.prefix}: the cpr pool's {name!r} is no longer the tensor registered as "
                        f"buffer {buf!r}. Something assigned it without going through "
                        "RecurrentGDN._publish, so sleep/wake would export and restore the wrong tensor"
                    )

        def pool_bytes(self) -> int:
            """Device bytes this layer's pool holds."""
            seen, total = set(), 0
            for name in self._pool_buffers:
                tensor = getattr(self._cc, name)
                key = (tensor.untyped_storage().data_ptr(), tensor.untyped_storage().nbytes())
                if key in seen:
                    continue
                seen.add(key)
                total += tensor.numel() * tensor.element_size()
            return total

        def _state(self):
            """Return recurrent state with current weights rebound after synchronization."""
            self.assert_pool_buffers_current()
            live = self._live[0]
            self._cc.conv_weight, self._cc.conv_bias = live.conv_weight(), None
            self._cc.A_log, self._cc.dt_bias = live.a_log(), live.dt_bias()
            return self._cc

        @torch.no_grad()
        def core(self, mixed_qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
            from isoexec.runtimes.vllm.gdn_engine_patch import gdn_layer_core, gdn_metadata

            metadata = gdn_metadata(self.prefix)
            if metadata is None:
                return None
            return gdn_layer_core(self._state(), metadata, mixed_qkv, a, b)

    _STATE_CLS = GDNStateLayer
    return _STATE_CLS


def realize_gdn_state(
    *,
    vllm_config,
    prefix: str,
    live: LiveGDN,
    projection: ProjectedGDNState,
    min_pages: bool,
):
    """Validate selected-implementation requirements and allocate one vLLM GDN state layer."""
    from isoexec.schema import torch_dtype
    gdn: Any = import_module("isoexec.ops.gdn")

    local = projection.local
    live_geometry = {
        "num_key_heads": live.key_heads,
        "num_value_heads": live.value_heads,
        "key_head_dim": live.key_head_dim,
        "value_head_dim": live.value_head_dim,
    }
    for field, value in live_geometry.items():
        if local[field] != value:
            raise BindingError(f"{prefix}: projected {field} {local[field]} != placed module {value}")
    conv_weight = live.conv_weight()
    if conv_weight.dtype != torch_dtype(projection.conv_dtype):
        raise BindingError(
            f"{prefix}: projected convolution state dtype {projection.conv_dtype!r} "
            f"!= live convolution dtype {conv_weight.dtype}"
        )
    if torch_dtype(projection.ssm_dtype) != torch.float32:
        raise BindingError(f"{prefix}: selected gdn.core requires fp32 recurrent state, got {projection.ssm_dtype!r}")
    return state_layer_cls()(
        vllm_config=vllm_config,
        prefix=prefix,
        live=live,
        projection=projection,
        chunk_size=int(gdn.fla_chunk_size()),
        min_pages=min_pages,
    )


__all__ = ["realize_gdn_state", "state_layer_cls"]
