"""Native scheduler and DDP configuration from captured components."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from isoexec.nn import MLP, Attention, LMHead

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig

    from isoexec.model.v2.graph import ExecutionGraph


def make_transformer_config(execution_graph: ExecutionGraph, **options: Any) -> TransformerConfig:
    """Return a native configuration using the captured model's component dimensions."""
    from megatron.core.transformer.transformer_config import TransformerConfig

    graph_module = execution_graph.program
    head = next(module for module in graph_module.modules() if isinstance(module, LMHead))
    attention = next((module for module in graph_module.modules() if isinstance(module, Attention)), None)
    mlp = next((module for module in graph_module.modules() if isinstance(module, MLP)), None)
    # MCore requires attention dimensions even when the graph has no Attention.
    return TransformerConfig(
        num_layers=len(execution_graph.layers), hidden_size=head.hidden,
        num_attention_heads=attention.heads if attention is not None else 1,
        num_query_groups=attention.kv_heads if attention is not None else None,
        kv_channels=attention.head_dim if attention is not None else None,
        ffn_hidden_size=mlp.intermediate if mlp is not None else None,
        **options,
    )
