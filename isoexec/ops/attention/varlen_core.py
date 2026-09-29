"""Trainer GQA binding to FA3 varlen attention with num_splits=1 in thd layout.
The module cache is keyed by head geometry and scale."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class _VarlenCache:
    mods: dict = field(default_factory=dict)


_VARLEN = _VarlenCache()


def attention_core_varlen(q, k, v, cu_seqlens, max_seqlen: int, scale: float) -> torch.Tensor:
    """``ops/attention/megatron_varlen_attn.TorchVarlenCoreAttn`` (the CUSTOM varlen core the
    trainer swaps in; ``torch.nn.attention.varlen.varlen_attn`` on the FA3 impl, ``num_splits=1``),
    called in its thd layout. -> [T, hq, dv]."""
    from types import SimpleNamespace

    from isoexec.ops.attention.megatron_varlen_attn import TorchVarlenCoreAttn

    T, hq, d = q.shape
    hk = k.shape[1]
    key = (hq, hk, d, float(scale))
    mod = _VARLEN.mods.get(key)
    if mod is None:
        mod = TorchVarlenCoreAttn(num_heads=hq, num_kv_heads=hk, head_dim=d, scale=float(scale))
        _VARLEN.mods[key] = mod
    cu = cu_seqlens.to(device=q.device, dtype=torch.int32)
    psp = SimpleNamespace(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=max_seqlen, max_seqlen_kv=max_seqlen
    )
    out = mod(q.contiguous(), k.contiguous(), v.contiguous(), packed_seq_params=psp)  # [T, hq*dv]
    return out.reshape(T, hq, -1)


__all__ = ["attention_core_varlen"]
