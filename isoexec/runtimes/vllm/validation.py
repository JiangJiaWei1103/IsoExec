"""Configuration checks shared by vLLM construction entry points."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isoexec.ops.attention.spec import KV_DTYPE

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def structured_outputs_refusal(vllm_config: VllmConfig) -> str | None:
    """Return a refusal when a structured-output backend is explicitly selected."""
    backend = vllm_config.structured_outputs_config.backend
    if backend != "auto":
        return (
            f"structured outputs are pinned to the {backend!r} grammar backend; the grammar bitmask is "
            "applied to `logits` IN PLACE in the runner (gpu_model_runner.py:4410 -> "
            "structured_output/utils.apply_grammar_bitmask) BEFORE the sampler computes raw_logprobs, "
            "so the returned logprob would carry the mask. Lift path: return the mask with the rollout"
        )
    return None


def kv_cache_refusal(vllm_config: VllmConfig) -> str | None:
    """Return a refusal unless the model and KV cache use BF16."""
    cache_config = vllm_config.cache_config
    model_config = vllm_config.model_config
    kv_dtype = str(cache_config.cache_dtype)
    model_dtype = model_config.dtype
    if kv_dtype not in ("auto", "bfloat16") or model_dtype != torch.bfloat16:
        return (
            f"A36: attention.core kv_dtype is pinned {KV_DTYPE} (this refuses every fp8/nvfp4 KV cache); "
            f"cache_dtype={kv_dtype!r} model dtype={model_dtype}"
        )
    return None
