"""vLLM general plugin that installs the IsoExec engine stack in every vLLM process.

Each TP rank is its own process, so everything must be installed per worker. vLLM may load plugins
several times per process, so installs are idempotent and require either explicit API registration
(``VLLM_ISOEXEC_REGISTERED=1``) or the legacy ``ISOEXEC=1`` job flag.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_installed = False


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
    _installed = True

    # Aliased expert-weight buffers (ops/moe_sm90/moe_fused_weights.py and ops/moe_sm90/packed_experts.py)
    # must come from vLLM's sleepable CuMem pool: a plain torch.empty lands outside it, so level-1
    # sleep cannot offload the expert weights and they stay resident through the whole training
    # window. That policy needs `vllm.device_allocator.cumem`, which `common/` may not import, so it
    # is injected here rather than called -- and here rather than at either module's import, because
    # a layer packs on its FIRST forward and neither module is guaranteed to be imported by then.
    from ...ops.moe_sm90.moe_fused_weights import alloc_sleepable
    from ...ops.moe_sm90.param_storage import set_buffer_allocator

    set_buffer_allocator(alloc_sleepable)

    # vLLM re-pins NCCL_MIN/MAX_NCHANNELS=1 inside each worker before its communicator exists.
    # Default ON where Placement owns the row-parallel reduce (ISOEXEC_PIK=1);
    # ISOEXEC_ENGINE_NCCL_UNPIN still overrides in both directions. See
    # ops/collectives/nccl_identity.engine_channel_pin_neutralized.
    from .vllm_patches import neutralize_vllm_nccl_channel_pin

    neutralize_vllm_nccl_channel_pin()

    from .registration import register_plugin

    register_plugin()
    print(f"[ISOEXEC-PLUGIN] unified-model host registered in pid {os.getpid()}", flush=True)
