"""Bind component operations for native vLLM calls."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from torch import distributed as dist
from torch import fx

from isoexec.nn import GDN, Attention, LMHead
from isoexec.nn.inspect import executed_modules
from isoexec.ops.table import OpTable
from isoexec.runtimes import engine_binding
from isoexec.runtimes.engine_binding import bind_body_ops, placement_from_groups
from isoexec.runtimes.engine_ops import engine_resolution, gdn_core_resolution

from .bindings import PagedAttentionBinding

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def cudagraph_mode(vllm_config: VllmConfig) -> str:
    """Return the CUDA graph mode name vLLM resolved; ``enforce_eager`` resolves to NONE."""
    mode = getattr(vllm_config.compilation_config, "cudagraph_mode", None)
    return "NONE" if mode is None else getattr(mode, "name", str(mode))


def bind_attention_cores(body: fx.GraphModule, *, vllm_config: VllmConfig, prefix: str = "") -> None:
    """Bind Attention cores to registered native vLLM layers.

    The caller supplies an allocated body in vLLM's configuration and allocation
    context. Native layers are registered as ``core`` children; vLLM owns their KV
    storage. Failure may leave the body and native registrations partially modified.
    """
    for site, module in executed_modules(body, prefix="body"):
        if isinstance(module, Attention):
            _bind_attention_core(module, site, vllm_config=vllm_config, prefix=prefix)


def _bind_attention_core(module: Attention, site: str, *, vllm_config: VllmConfig, prefix: str) -> None:
    """Bind Attention core to one registered native vLLM layer."""
    from vllm.model_executor.layers.attention import Attention as NativeAttention

    from isoexec.ops.attention.varlen_backend import PyTorchVarlenAttentionBackend

    layer_name = f"{prefix}.{site}.core" if prefix else f"{site}.core"
    layer = NativeAttention(num_heads=module.heads_local, head_size=module.head_dim,
                            scale=module.scale, num_kv_heads=module.kv_heads_local,
                            cache_config=vllm_config.cache_config, quant_config=None,
                            prefix=layer_name, attn_backend=PyTorchVarlenAttentionBackend)
    module.add_module("core", layer)

    def core(q, k, v, cu_seqlens, max_seqlen, scale):
        del cu_seqlens, max_seqlen, scale  # Native layer and ForwardContext supply these fields.
        output = q.new_empty((q.shape[0], q.shape[1], v.shape[-1]))
        PagedAttentionBinding.run(layer, q, k, v, out=output)
        return output

    module.slots.core = engine_resolution("attention.core.gqa", PagedAttentionBinding.impl_id(),
                                         core, provider="runtimes.vllm")


def bind_gdn_cores(body: fx.GraphModule, *, vllm_config: VllmConfig, prefix: str = "") -> None:
    """Bind GDN cores and convolution ownership to registered native state layers.

    The caller supplies allocated GDN weights in the native allocation context.
    Pool tensors retain the selected kernel's shapes and dtypes. Failure may leave
    the body and native registrations partially modified.
    """
    table = OpTable()
    for site, module in executed_modules(body, prefix="body"):
        if isinstance(module, GDN):
            _bind_gdn_core(module, site, table, vllm_config=vllm_config, prefix=prefix)


def _bind_gdn_core(module: GDN, site: str, table: OpTable, *, vllm_config: VllmConfig, prefix: str) -> None:
    """Bind one GDN layer using the existing CPR request lifecycle."""
    from ._gdn import GDNStateLayer
    from .gdn_engine_patch import (
        assert_engine_args_compatible,
        install_cpr_lazy_driver,
        lift_gdn_batch_invariance_veto,
    )

    assert_engine_args_compatible({
        "enable_prefix_caching": vllm_config.cache_config.enable_prefix_caching,
        "enable_chunked_prefill": vllm_config.scheduler_config.enable_chunked_prefill,
        "speculative_config": vllm_config.speculative_config,
    }, capturing=cudagraph_mode(vllm_config) != "NONE")
    lift_gdn_batch_invariance_veto()
    install_cpr_lazy_driver()
    layer_name = f"{prefix}.{site}.core" if prefix else f"{site}.core"
    layer = GDNStateLayer(module, vllm_config=vllm_config, prefix=layer_name)
    module.add_module("core", layer)
    module.attach_core(gdn_core_resolution(site, partial(layer, conv_weight=module.conv_w),
                                          table=table, provider="runtimes.vllm"))


def bind_head_ops(head: LMHead, *, tp_group: dist.ProcessGroup) -> None:
    """Bind head operations for rows already selected by the native vLLM runner."""
    engine_binding.bind_head_ops(head, tp_group=tp_group, provider="runtimes.vllm")


__all__ = ["bind_attention_cores", "bind_body_ops", "bind_gdn_cores", "bind_head_ops", "cudagraph_mode",
           "placement_from_groups"]
