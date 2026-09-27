"""Derive concrete engine-cache requirements from model configuration before allocation. Prefix
reuse is unrestricted, chunk-aligned, or disabled according to each state declaration.
"""

from __future__ import annotations

from isoexec.schema.model import GDN as GdnSpec
from isoexec.schema.model import MLA, Attn, ModelConfig, Row, layer_ns
from isoexec.schema.params import StateSpec, col, replicated


def attention_state_specs(spec: Attn) -> tuple[StateSpec, ...]:
    """The paged KV of one softmax-GQA row. ONE spec: the key and the value entry have the same
    ``(kv heads, head dim)`` geometry on every shipped model, and vLLM's ``FullAttentionSpec`` is one
    page shape, so a second declaration could only ever restate the first."""
    return (
        StateSpec(
            "kv",
            (spec.num_kv_heads, spec.head_dim),
            "bf16",
            "per_token",
            "all",
            shard=col(units=spec.num_kv_heads),
        ),
    )


def gdn_state_specs(spec: GdnSpec) -> tuple[StateSpec, ...]:
    """The cpr per-request state of one GDN row: the conv tails of the q | k | v channel segments
    (``weights.py`` CONV_W_SEGMENTS) plus the fp32 recurrent state. ``reuse="align"``: a resume point
    must be a chunk boundary."""
    hk, hv, dk, dv, w = (
        spec.num_key_heads,
        spec.num_value_heads,
        spec.key_head_dim,
        spec.value_head_dim,
        spec.conv_kernel,
    )
    colk, colv = col(units=hk), col(units=hv)
    return (
        StateSpec("conv_q", (hk, dk, w), "bf16", "per_request", "align", shard=colk),
        StateSpec("conv_k", (hk, dk, w), "bf16", "per_request", "align", shard=colk),
        StateSpec("conv_v", (hv, dv, w), "bf16", "per_request", "align", shard=colv),
        StateSpec("ssm", (hv, dk, dv), "fp32", "per_request", "align", shard=colv),
    )


def row_state_specs(layer: Row) -> tuple[StateSpec, ...]:
    """Every ``StateSpec`` one row declares; ``()`` for a stateless row."""
    m = layer[0]
    if isinstance(m, MLA):
        return (StateSpec("kv_latent", (m.kv_lora_rank + m.qk_rope_head_dim,), "bf16",
                          "per_token", "all", shard=replicated()),)
    if isinstance(m, Attn):
        return attention_state_specs(m)
    if isinstance(m, GdnSpec):
        return gdn_state_specs(m)
    return ()


def state_specs(cfg: ModelConfig) -> dict[str, tuple[StateSpec, ...]]:
    """``{layer namespace: declared StateSpecs}`` for every stateful row of the table.

    A fold over the layer table, not a walk of a live module tree: cache planning needs the answer at
    meta stage, before a model exists. Rows that declare no state are omitted, never present-and-empty.
    """
    out: dict[str, tuple[StateSpec, ...]] = {}
    for i, layer in enumerate(cfg.layers):
        specs = row_state_specs(layer)
        if specs:
            out[layer_ns(cfg, i)] = specs
    return out


__all__ = [
    "attention_state_specs",
    "gdn_state_specs",
    "row_state_specs",
    "state_specs",
]
