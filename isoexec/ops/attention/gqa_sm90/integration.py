"""The op-table face of gqa_sm90: implementation identities and the two host cores.

``trainer_core`` is what ``attention.core.gqa`` resolves to on the trainer (packed THD rows, FA3
forward and backward). ``paged_core`` is the engine's call over its paged KV cache; the vLLM
adapter (runtimes/vllm/bindings.py) supplies the cache views and metadata. ``install`` builds and
loads the library once per process and returns the receipt the trainer records.
"""

from __future__ import annotations

from typing import Any

import torch

from isoexec.ops.attention.gqa_sm90 import spec
from isoexec.ops.attention.gqa_sm90.spec import PAGED_IMPL, TRAINER_IMPL

__all__ = ["PAGED_IMPL", "TRAINER_IMPL", "install", "paged_core", "trainer_core"]


def trainer_core(q, k, v, cu_seqlens, max_seqlen: int, scale: float) -> torch.Tensor:
    """Packed causal self-attention over ``cu_seqlens``: ``q`` [T, Hq, D], ``k``/``v`` [T, Hk, D] -> [T, Hq, Dv]."""
    from isoexec.ops.attention.gqa_sm90.ops import varlen_attention

    cu = cu_seqlens.to(device=q.device, dtype=torch.int32)
    return varlen_attention(q.contiguous(), k.contiguous(), v.contiguous(), cu, cu, max_seqlen, max_seqlen, scale)


def paged_core(q, k_cache, v_cache, *, cu_seqlens_q, seqused_k, block_table, max_seqlen_q: int, max_seqlen_k: int,
               scale: float, out: torch.Tensor) -> None:
    """Write causal attention of ``q`` [T, Hq, D] over the paged cache into ``out`` [T, Hq, Dv]."""
    from isoexec.ops.attention.gqa_sm90.ops import paged_fwd

    paged_fwd(q, k_cache, v_cache, cu_seqlens_q, seqused_k, block_table, max_seqlen_q, max_seqlen_k, scale, out=out)


def install(*, deterministic_backward: bool = False) -> dict[str, Any]:
    """Build/load the library on this SM90 worker and set the backward policy; return the receipt."""
    from isoexec.ops.attention.gqa_sm90 import _extension, ops

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("gqa_sm90 attention requires an SM90 CUDA device")
    _extension.extension()
    ops.require_deterministic_backward(deterministic_backward)
    return {
        "package": "attention.gqa_sm90",
        "impl": TRAINER_IMPL,
        "forward": "FA3",
        "backward": {h: ("FA3-deterministic" if h <= spec.DETERMINISTIC_BWD_MAX_HEAD_DIM
                         else "FA2-deterministic" if deterministic_backward else "FA3-atomic")
                     for h in spec.HEAD_DIMS},
        "fa3_commit": spec.FA3_COMMIT,
        "num_splits": spec.NUM_SPLITS,
        "deterministic_backward_required": deterministic_backward,
    }
