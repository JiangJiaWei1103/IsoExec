"""SGLang server settings and process environment for the native model.

``server_settings`` returns ServerArgs field values; a host passes them however it builds ServerArgs
(slime: ``args.sglang_<field>``; the SGLang CLI: ``--<field>``). Importing this module does not import
SGLang.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from .entry import NATIVE_ARCH

#: What ``SGLANG_EXTERNAL_MODEL_PACKAGE`` must name for SGLang's registry to find ``EntryClass``.
EXTERNAL_MODEL_PACKAGE = "isoexec.runtimes.sglang"
#: The only paged-KV page size this host passes; the bound kernel reads ``page_size``-row pages.
PAGE_SIZE = 16


def server_settings(
    source: Any,
    raw_config: Mapping[str, Any],
    *,
    max_running_requests: int,
    capture_max_tokens: int,
    score_temperature: float = 1.0,
    full_logprobs: bool = False,
    verify_weight_updates: bool = False,
    dcp_size: int = 1,
    prefill_cp_size: int = 1,
    cuda_graph: bool = True,
) -> dict[str, Any]:
    """ServerArgs values for an eager, prefix-free deployment of the native model.

    ``raw_config`` is the checkpoint's config.json before architecture overrides. GDN state is keyed
    by request-pool rows, so the pool is sized from the pinned ``max_running_requests``; radix cache,
    chunked prefill, overlap scheduling and speculative decoding stay off. ``cuda_graph`` captures full
    decode graphs up to the request bound; prefill stays eager, and decode CP (whose key gather plan is
    built on the host each step) runs decode eagerly too. Full logprob
    rows and the applied-byte verification pass are observation switches: they add work but change
    no arithmetic of the served model.

    Context parallelism: ``dcp_size`` shards stored KV by token inside the TP group (the model
    gathers the step's keys back in global order); ``prefill_cp_size`` splits extend tokens zigzag
    across attention-CP ranks (the model's attention and GDN cores gather the global stream). Both
    keep the bound kernels' inputs equal to a single rank's, so outputs match CP=1. SGLang refuses the
    two together.
    """
    from isoexec.compiler.source import ModelSource

    source = source if isinstance(source, ModelSource) else ModelSource.from_dict(source)
    if type(max_running_requests) is not int or max_running_requests < 1:
        raise ValueError("max_running_requests must be a positive integer")
    if type(capture_max_tokens) is not int or capture_max_tokens < 2:
        raise ValueError("capture_max_tokens must be an integer of at least 2")
    # Request-pool rows run 1..size; row 0 is SGLang's padding row and never a live request.
    slots = max_running_requests + 1
    settings = {
        "model_source": source.to_dict(),
        "raw_model_config": dict(raw_config),
        "capture_max_tokens": capture_max_tokens,
        "capacity": slots,
        "slot_space": slots,
        "page_size": PAGE_SIZE,
        "score_temperature": float(score_temperature),
        "full_logprobs": bool(full_logprobs),
        "verify_weight_updates": bool(verify_weight_updates),
    }
    json.dumps(settings, allow_nan=False)  # the override travels as JSON
    if dcp_size > 1 and prefill_cp_size > 1:
        raise ValueError("SGLang does not combine decode CP with prefill CP")
    parallel: dict[str, Any] = {}
    if dcp_size > 1:
        parallel["dcp_size"] = dcp_size
    if prefill_cp_size > 1:
        parallel.update(attn_cp_size=prefill_cp_size, enable_prefill_cp=True, cp_strategy="zigzag")
    return {
        **parallel,
        "json_model_override_args": json.dumps({"architectures": [NATIVE_ARCH], "isoexec": settings}),
        # Author packages serve text. Qwen3.5 keeps its multimodal HF config (a text_config), which
        # SGLang reads as multimodal and then requires a SglangModel processor in TokenizerManager.
        # language_model_only would refuse SglangModel (its architecture allowlist).
        "enable_multimodal": False,
        "dtype": "bfloat16",
        "kv_cache_dtype": "auto",
        "load_format": "auto",
        "page_size": PAGE_SIZE,
        "max_running_requests": max_running_requests,
        # Hybrid GDN configs make SGLang allocate a mamba pool for its scheduler; the native model
        # never reads it, so it is held at the request bound and reported by the gate.
        "max_mamba_cache_size": max_running_requests,
        "max_prefill_tokens": capture_max_tokens,
        "disable_radix_cache": True,
        "chunked_prefill_size": -1,
        "disable_overlap_schedule": True,
        "cuda_graph_backend_decode": "full" if cuda_graph and dcp_size == 1 else "disabled",
        "cuda_graph_backend_prefill": "disabled",
        "cuda_graph_max_bs_decode": max_running_requests,
        "enable_deterministic_inference": False,
        "sampling_backend": "pytorch",
        # Metadata only: the native model runs its own kernels. Zigzag prefill CP admits FA backends.
        "attention_backend": "fa3" if prefill_cp_size > 1 else "triton",
        "skip_server_warmup": True,
    }


def engine_environment(model_path: str) -> dict[str, str]:
    """Environment for every SGLang process: the trainer's kernel flags plus the external-model package."""
    from isoexec.runtimes.environment import resolved_environment

    env = resolved_environment(model_path)
    # vLLM's plugin opt-in has no meaning here; the function flags shared with the trainer stay.
    for name in ("VLLM_PLUGINS", "VLLM_ISOEXEC_REGISTERED", "VLLM_USE_AOT_COMPILE", "VLLM_USE_V2_MODEL_RUNNER"):
        env.pop(name, None)
    env.update(
        SGLANG_EXTERNAL_MODEL_PACKAGE=EXTERNAL_MODEL_PACKAGE,
        # The CPR discard-at-sleep arena rides vLLM's CuMem allocator, which SGLang does not run.
        ISOEXEC_GDN_CPR_SLEEP="0",
    )
    return env


__all__ = ["EXTERNAL_MODEL_PACKAGE", "NATIVE_ARCH", "PAGE_SIZE", "engine_environment", "server_settings"]
