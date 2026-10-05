"""V2 native state providers, registered before class queries or worker construction.

Providers return real native modules and OP bindings. The resource owner retains
their registrations and lifetime; this registry caches no live execution state.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import torch
from torch import nn

from isoexec.core.bindings import BoundOp
from isoexec.model.contract import ModelContract
from isoexec.nn.gdn import GDN
from isoexec.runtimes.engine_ops import BindingError, engine_resolution, gdn_core_resolution, mla_core_resolution
from isoexec.runtimes.projection import ProjectedGDNState, project_gdn_state
from isoexec.runtimes.vllm.bindings import CprStatePoolBinding, PagedAttentionBinding
from isoexec.runtimes.vllm.projection import gqa_constructor_kwargs, mla_constructor_kwargs
from isoexec.state.contract import StateRef


@dataclass(frozen=True)
class StateResourceContext:
    contract: ModelContract
    ref: StateRef
    module: nn.Module
    vllm_config: Any
    name: str
    tp: int
    conv_layout: str
    min_pages: bool
    attention: PagedAttentionBinding
    recurrent: CprStatePoolBinding
    native: Callable[[str], Any]
    binding_provider: str


class GDNCacheProjection(Protocol):
    def __call__(self, contract: ModelContract, module_path: str, *, tp: int,
                 conv_layout: str = "DS") -> ProjectedGDNState: ...


@dataclass(frozen=True)
class NativeStateProvider:
    op_id: str
    resource_suffix: str
    realize: Callable[[StateResourceContext], tuple[nn.Module, BoundOp]]
    paged_attention: bool = False
    # The current native hybrid class exposes the GDN conv/SSM cache and copy
    # ABI. A different recurrent backend requires its own native class contract.
    gdn_cache_projection: GDNCacheProjection | None = None
    sleep_levels: tuple[int, ...] = (1, 2)


_PROVIDERS: dict[str, NativeStateProvider] = {}


def register_state_provider(provider: NativeStateProvider) -> None:
    """Install once in both drivers and workers; never replace an active provider."""
    if not provider.op_id or not provider.resource_suffix or not callable(provider.realize):
        raise ValueError("A native state provider requires an OP ID, resource suffix and realization")
    if (type(provider.sleep_levels) is not tuple or not provider.sleep_levels
            or len(set(provider.sleep_levels)) != len(provider.sleep_levels)
            or any(type(level) is not int or level not in (1, 2) for level in provider.sleep_levels)):
        raise ValueError("A native state provider requires explicit supported sleep levels")
    if provider.op_id in _PROVIDERS:
        raise ValueError(f"Native state provider {provider.op_id!r} is already registered")
    _PROVIDERS[provider.op_id] = provider


def state_provider(ref: StateRef) -> NativeStateProvider:
    provider = _PROVIDERS.get(ref.op_id)
    if provider is None:
        raise BindingError(f"{ref.module_path}: vLLM V2 has no native resource provider for {ref.op_id!r}")
    return provider


def contract_providers(contract: ModelContract) -> tuple[tuple[StateRef, NativeStateProvider], ...]:
    """Validate every reference before allocating any native cache resource."""
    return tuple((ref, state_provider(ref)) for ref in contract.state_refs)


def sleep_levels(contract: ModelContract) -> tuple[int, ...]:
    """Intersect provider-authoritative native residency capabilities."""
    supported = {1, 2}
    for _ref, provider in contract_providers(contract):
        supported.intersection_update(provider.sleep_levels)
    if not supported:
        raise BindingError("Native state providers have no common supported sleep level")
    return tuple(sorted(supported))


@dataclass(frozen=True)
class _GDNLive:
    """Read current component storage whenever the native pool uses weights."""

    mixer: GDN

    @property
    def key_heads(self) -> int:
        return self.mixer.key_heads_local

    @property
    def value_heads(self) -> int:
        return self.mixer.value_heads_local

    @property
    def key_head_dim(self) -> int:
        return self.mixer.key_head_dim

    @property
    def value_head_dim(self) -> int:
        return self.mixer.value_head_dim

    def conv_weight(self) -> torch.Tensor:
        return self.mixer.get_parameter("conv_w").squeeze(1)

    def a_log(self) -> torch.Tensor:
        return self.mixer.get_parameter("A_log")

    def dt_bias(self) -> torch.Tensor:
        return self.mixer.get_parameter("dt_bias")


def _paged_core(binding: PagedAttentionBinding, path: str):
    def core(q, k, v, cu_seqlens, max_seqlen, scale):
        del cu_seqlens, max_seqlen, scale
        result = q.new_empty((q.shape[0], q.shape[1], v.shape[-1]))
        binding(q, k, v, layer_ref=path, seq=None, out=result)
        return result
    return core


def _recurrent_core(layer: Any):
    def core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size=None, *, cu_seqlens_cpu=None):
        del A_log, dt_bias, cu_seqlens, chunk_size, cu_seqlens_cpu
        tokens, heads, width = v.shape
        mixed = torch.cat((q.reshape(tokens, -1), k.reshape(tokens, -1), v.reshape(tokens, -1)), dim=-1)
        output = layer.core(mixed, alpha, beta)
        if output is None:
            return q.new_zeros((tokens, heads, width))
        if output.shape[0] == tokens:
            return output
        result = q.new_zeros((tokens, heads, width))
        result[:output.shape[0]].copy_(output)
        return result
    return core


def _gqa(context: StateResourceContext) -> tuple[nn.Module, BoundOp]:
    projected = gqa_constructor_kwargs(context.contract, context.ref.module_path, tp=context.tp)
    if (context.module.heads_local, context.module.kv_heads_local) != (projected["num_heads"], projected["num_kv_heads"]):
        raise BindingError(f"{context.ref.module_path}: local GQA geometry differs from the ModelContract projection")
    Attention = context.native("vllm.model_executor.layers.attention").Attention
    layer = Attention(**projected, cache_config=context.vllm_config.cache_config, quant_config=None, prefix=context.name)
    context.attention.bind(context.ref.module_path, layer)
    bound = engine_resolution(context.ref.op_id, PagedAttentionBinding.impl_id,
                              _paged_core(context.attention, context.ref.module_path), provider=context.binding_provider)
    return layer, bound


def _mla(context: StateResourceContext) -> tuple[nn.Module, BoundOp]:
    from isoexec.runtimes.vllm.mla import install_kv_wake_reset, make_attention, stage

    if context.vllm_config.model_config.enable_sleep_mode:
        install_kv_wake_reset()
    projected = mla_constructor_kwargs(context.contract, context.ref.module_path, tp=context.tp)
    if context.module.heads_local != projected["num_heads"]:
        raise BindingError(f"{context.ref.module_path}: local MLA geometry differs from the ModelContract projection")
    layer = make_attention(**projected, cache_config=context.vllm_config.cache_config, prefix=context.name)
    context.attention.bind(context.ref.module_path, layer)
    bound = mla_core_resolution(context.ref.module_path, stage(layer), table=context.module._op_table,
                                provider=context.binding_provider)
    return layer, bound


def _gdn(context: StateResourceContext) -> tuple[nn.Module, BoundOp]:
    from isoexec.runtimes.vllm.realization import realize_gdn_state
    from isoexec.runtimes.vllm.gdn_engine_patch import install_cpr_lazy_driver, lift_gdn_batch_invariance_veto

    if not isinstance(context.module, GDN):
        raise BindingError(f"{context.ref.module_path}: gdn.core resource requires a GDN component")
    gdn = context.native("isoexec.ops.gdn")
    gdn.pin_fla_autotune_configs()
    gdn.pin_gdn_rmsnorm_rows_per_block()
    lift_gdn_batch_invariance_veto()
    install_cpr_lazy_driver()
    projection = project_gdn_state(context.contract, context.ref.module_path, tp=context.tp,
                                   conv_layout=context.conv_layout)
    layer = realize_gdn_state(vllm_config=context.vllm_config, prefix=context.name, live=_GDNLive(context.module),
                              projection=projection, min_pages=context.min_pages)
    context.recurrent.bind(context.ref.module_path, layer)
    bound = gdn_core_resolution(context.ref.module_path, _recurrent_core(layer), table=context.module._op_table,
                                provider=context.binding_provider)
    return layer, bound


register_state_provider(NativeStateProvider("attention.core.gqa", "core", _gqa, paged_attention=True))
register_state_provider(NativeStateProvider("attention.core.mla", "core", _mla, paged_attention=True, sleep_levels=(1,)))
register_state_provider(NativeStateProvider("gdn.core", "state", _gdn, gdn_cache_projection=project_gdn_state))


__all__ = ["NativeStateProvider", "StateResourceContext", "register_state_provider", "state_provider", "contract_providers", "sleep_levels"]
