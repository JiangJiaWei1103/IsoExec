"""vLLM general plugin that installs the IsoExec engine stack in every vLLM process.

Each TP rank is its own process, so everything must be installed per worker. vLLM may load plugins
several times per process, so installs are idempotent and require either explicit API registration
(``VLLM_ISOEXEC_REGISTERED=1``) or the legacy ``ISOEXEC=1`` job flag.
"""

from __future__ import annotations

import logging
import os
from importlib import import_module
from typing import Any, Callable, cast

logger = logging.getLogger(__name__)

_installed = False


def alloc_sleepable(shape, dtype, device):
    """Allocate an aliased-parameter buffer inside vLLM's sleepable CuMem pool when sleep mode is live.

    A plain ``torch.empty`` lands outside the sleepable pool, so level-1 sleep cannot offload it and
    the expert weights stay resident through the whole training window. ``use_memory_pool`` also gives
    the virtual-address stability vLLM's graph-captured weights rely on. ``CuMemAllocator.instance`` is
    read without ``get_instance()`` on purpose: the getter would create the singleton (and its
    free-callback hooks) in processes that never enabled sleep mode.

    Injected through the neutral family's buffer allocator before any model is built.
    """
    import torch

    try:
        CuMemAllocator = import_module("vllm.device_allocator.cumem").CuMemAllocator

        alloc = CuMemAllocator.instance
        if alloc is not None:
            with alloc.use_memory_pool(tag="weights"):
                return torch.empty(shape, dtype=dtype, device=device)
    except Exception as e:  # pragma: no cover - vLLM absent or pool unavailable
        logger.info("[isoexec-moe-fw] sleepable-pool alloc unavailable (%s); plain alloc", e)
    return torch.empty(shape, dtype=dtype, device=device)


def register() -> None:
    """vLLM general-plugin entry point: register the unified-model host in this worker process.

    Idempotent; a non-IsoExec job is untouched. The bridge-built branch this used to carry (the
    `AutoBridge` GPTModel registration, the shared-owner memory-profile scope, the MoE/GDN/autofuse
    installers that the foreign builder needed) is deleted with the bridge: the unified host declares
    what it binds and installs it itself in `registration` / `wrapper`.
    """
    global _installed

    if _installed:
        return
    if os.environ.get("ISOEXEC") != "1" and os.environ.get("VLLM_ISOEXEC_REGISTERED") != "1":
        return
    # Aliased expert-weight buffers (ops/moe/moe_sm90/packed_experts.py)
    # must come from vLLM's sleepable CuMem pool: a plain torch.empty lands outside it, so level-1
    # sleep cannot offload the expert weights and they stay resident through the whole training
    # window. That policy needs `vllm.device_allocator.cumem`, which `common/` may not import, so it
    # is injected here rather than called -- and here rather than at either module's import, because
    # a layer packs on its first forward.
    from ...ops.moe import set_buffer_allocator

    cast(Callable[[Any], None], set_buffer_allocator)(alloc_sleepable)

    # vLLM re-pins NCCL_MIN/MAX_NCHANNELS=1 inside each worker before its communicator exists.
    # Default ON where Placement owns the row-parallel reduce (ISOEXEC_PIK=1);
    # ISOEXEC_ENGINE_NCCL_UNPIN still overrides in both directions. See
    # ops/collectives/nccl_identity.engine_channel_pin_neutralized.
    from .vllm_patches import neutralize_vllm_nccl_channel_pin

    neutralize_vllm_nccl_channel_pin()

    from .registration import register_plugin

    register_plugin()
    # A failed nested installation must not poison this worker's retry path.
    _installed = True
    print(f"[ISOEXEC-PLUGIN] unified-model host registered in pid {os.getpid()}", flush=True)
