"""The trainer's PROCESS-WIDE installs: the flag set, the kernel installs, and the plan they build.

Every one of these is a fact about the PROCESS, not about a host: an aten override is global, an
env var is read at import by the shim that acts on it, and the pik reduction plan is built once and
folded by every collective afterwards. Five callers need them and only one of the five is a trainer
host: both engine wrappers install the same kernels so that an engine forward runs the arithmetic
the trainer's backward was recorded against (``runtimes/vllm/wrapper.py``,
``runtimes/sglang/wrapper.py``), the SkyRL launcher stamps the env onto its actors before they
import torch (``integrations/skyrl/config.py``), the verl adapters read ``PIK_LEAVES`` to build a
Placement (``integrations/verl/{megatron,fsdp}.py``), and ``api.register`` installs before it
answers an engine's questions.

WHY IT IS ITS OWN MODULE
========================

Because it was ``runtimes/eager/host.py``, and every one of those callers reached for the trainer's
installs through a module named after one host -- the smallest of the four, and the one none of them
were using. That is a name describing history rather than content, and the cost of it is not
aesthetic: an engine wrapper importing ``runtimes.eager.host`` reads as an engine depending on a
trainer host, which is exactly the edge a reader would then go looking for and not find.

What stayed behind in ``eager/host.py`` is the eager host: ``_build_eager_model``, and
``trainer_op_table``, which is that host's own composition.

THE ENV IS ``setdefault``, AND THAT IS THE CONTRACT
===================================================

:func:`apply_trainer_env` never overwrites. A deployment that pins ``ISOEXEC_PIK_LEAVES`` or
``ISOEXEC_GDN_KERNEL`` keeps its value and the composition digest records what was actually read, so
a run that differs from the recorded oracle says so in its receipt rather than being silently
forced back into agreement. :func:`pik_leaves` reads the LIVE plan for the same reason -- a
placement is compared against what the process built, not against the default this module ships.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from ..ops.logprobs.temperature import temperature_divide

TRAINER_ENV: dict[str, str] = {
    # ATen caches these on first native GEMM, including the installer's self-check.
    # Fresh framework actors must inherit them before importing numerical runtimes.
    "CUBLAS_WORKSPACE_CONFIG": ":16:8",
    "CUBLASLT_WORKSPACE_SIZE": "1",
    "ISOEXEC": "1",
    "ISOEXEC_PIK": "1",
    "ISOEXEC_PIK_FASTLAUNCH": "1",
    "ISOEXEC_MM_CUBLASLT": "1",
    "ISOEXEC_MM_TILES": "1",
    "ISOEXEC_MM_TILES_DECODE_BUCKET": "1",
    "ISOEXEC_MM_FWD_ONLY": "1",
    "ISOEXEC_MM_FWD_ONLY_BMM": "1",
    "ISOEXEC_NATIVE_NORM_MEMO": "1",
    "ISOEXEC_GDN": "1",
    "ISOEXEC_GDN_KERNEL": "cpr",
    "ISOEXEC_GDN_NATIVE_KERNELS": "1",
    "ISOEXEC_GDN_CHUNKED_PREFILL": "1",
    "ISOEXEC_GDN_CPR_MIN_PAGES": "1",
    "ISOEXEC_GDN_CPR_SLEEP": "1",
    "ISOEXEC_GDN_FLA_BACKWARD": "1",
    "ISOEXEC_GDN_ANALYTIC_CONV_BWD": "1",
    "ISOEXEC_MOE_ROUTER_O2": "1",
    "ISOEXEC_MOE_SHARED_OWNER_FUSION": "1",
    "ISOEXEC_MOE_PIK_OWNER_COMBINE": "1",
    "ISOEXEC_MOE_COMBINE_SORT": "1",
    "ISOEXEC_MOE_COMBINE_FOLD_ROUND": "1",
    "ISOEXEC_LOGPROB_GATHER_BF16_WIRE": "1",
    "VLLM_BATCH_INVARIANT": "1",
}
PIK_LEAVES = 8  # ISOEXEC_PIK_LEAVES default; the fc2 leaf count at ETP=1 (== leaves // etp)


def pik_leaves() -> int:
    """G, read off the plan the forward actually folds with (``pik_tp_invariant.get_plan()``).

    The bindings below used to declare the CONSTANT :data:`PIK_LEAVES` while
    ``row_parallel_trainer`` ran ``get_plan()``, which is built from ``ISOEXEC_PIK_LEAVES``. Set
    that variable to 16 and both peers' ``collectives.row_parallel`` / ``collectives.tree_all_reduce``
    inputs still said ``leaves=8`` while the arithmetic was G=16 -- a handshake that matched on a
    number neither side was using, which is the one failure mode the declared-input mechanism exists
    to make impossible. ``leaves`` is an input because the CALLER chooses it, so the caller has to
    read it back from the object it chose with, not from the default it usually leaves alone.

    Digest-neutral in the default environment: with ``ISOEXEC_PIK_LEAVES`` unset ``get_plan()``
    builds ``num_leaves == PIK_LEAVES == 8`` and every pin keeps the value it had.
    """
    from ..ops.collectives.pik_tp_invariant import get_plan

    return int(get_plan().num_leaves)
_INSTALLED: dict[str, Any] = {}

# Install the trainer's process-wide kernel bindings.


def apply_trainer_env(model_path: str | None) -> dict[str, str]:
    """``setdefault`` the production flag set (import-time readers such as the fla shim and
    the kernels consult it) and the model path the mm census derives shapes from."""
    applied = {}
    for k, v in TRAINER_ENV.items():
        os.environ.setdefault(k, v)
        applied[k] = os.environ[k]
    if model_path is not None:
        os.environ.setdefault("ISOEXEC_MODEL_PATH", model_path)
        applied["ISOEXEC_MODEL_PATH"] = os.environ["ISOEXEC_MODEL_PATH"]
    return applied


def install_trainer_kernels(model_path: str | None = None) -> dict[str, Any]:
    """Perform the trainer's process-wide kernel installs once and return what was installed."""
    if _INSTALLED:
        return dict(_INSTALLED)
    if not torch.cuda.is_available():
        raise RuntimeError("the eager host binds CUDA kernels; no CUDA device is available")
    from ..checks.toolchain import require_native_rmsnorm_toolchain

    # Pass the model so the CUTLASS requirement applies to deployments that actually run
    # ``F.rms_norm``. A model whose norm sites all bind a fused sm90 recipe never reaches that
    # reduction. Anything unreadable here stays None, and None KEEPS the requirement.
    cfg = None
    if model_path is not None:
        try:
            from ..models import config_for

            cfg = config_for(model_path)
        except BaseException:  # noqa: BLE001 -- an unroutable checkpoint keeps the requirement
            cfg = None
    require_native_rmsnorm_toolchain(cfg)
    applied = apply_trainer_env(model_path)
    from ..ops.attention.megatron_varlen_attn import (
        activate_trainer_flash_attention_impl,
        enable_trainer_batch_invariant,
    )
    from ..ops.collectives.pik_bootstrap import ensure_pik
    from ..ops.mm import mm_shapes
    from ..ops.mm.mm_cublaslt import install_mm_cublaslt
    rec: dict[str, Any] = {"env": applied}
    # Memoize only the device-derived part of normalization admission; preserve kernel selection.
    from ..ops.norms import install_native_rmsnorm_memo

    rec["native_norm_memo"] = bool(install_native_rmsnorm_memo())
    from ..ops.moe import moe_batch_invariant as _mbi

    _mbi._install_moe_matmul_invariance()  # aten::mm / aten::addmm -> mm_fwd_scope (returns None)
    rec["moe_matmul_invariance"] = getattr(_mbi, "_matmul_invariance_lib", None) is not None
    rec["trainer_batch_invariant"] = bool(enable_trainer_batch_invariant())
    if model_path is not None:
        mm_shapes.set_live_context(model_path=model_path, tp=1, etp=1, side="TRAINER")
    rec["mm_cublaslt"] = bool(install_mm_cublaslt())
    rec["fa3"] = activate_trainer_flash_attention_impl()
    ensure_pik()
    rec["pik"] = True
    # Install architecture-specific families that bind through module attributes.
    from ..ops._dispatch import install_arch_impls, resolved

    rec["arch_impls"] = resolved()  # the whole resolution, in the launch receipt
    rec.update(install_arch_impls())
    _INSTALLED.update(rec)
    return dict(rec)
@torch.no_grad()
def compute_full_logprobs_for_check(
    logits_fp32: torch.Tensor, temperature: float | torch.Tensor = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the trainer's full `[N, V]` logprob rows and exact fp32 temperature scalar."""
    temperature_fp32 = torch.as_tensor(temperature, dtype=torch.float32, device=logits_fp32.device)
    if temperature_fp32.ndim != 0:
        raise ValueError(f"temperature must be a scalar, got shape={tuple(temperature_fp32.shape)}")
    if not bool(torch.isfinite(temperature_fp32).item()) or not bool((temperature_fp32 > 0.0).item()):
        raise ValueError(f"temperature must be finite and positive, got {float(temperature_fp32.item())!r}")
    tempered = temperature_divide(logits_fp32, temperature_fp32).contiguous()

    from ..ops.logprobs import full_logprobs_for_check

    return full_logprobs_for_check(tempered), temperature_fp32


def compute_full_logprobs_for_check_shard(
    logits_fp32: torch.Tensor,
    temperature: float | torch.Tensor = 1.0,
    *,
    vocab_start_index: int,
    vocab_end_index: int,
    group,
) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's `[N, V_local]` slice of the full logprob rows, plus the exact temperature scalar."""
    temperature_fp32 = torch.as_tensor(temperature, dtype=torch.float32, device=logits_fp32.device)
    if temperature_fp32.ndim != 0:
        raise ValueError(f"temperature must be a scalar, got shape={tuple(temperature_fp32.shape)}")
    if not bool(torch.isfinite(temperature_fp32).item()) or not bool((temperature_fp32 > 0.0).item()):
        raise ValueError(f"temperature must be finite and positive, got {float(temperature_fp32.item())!r}")
    tempered = temperature_divide(logits_fp32, temperature_fp32).contiguous()
    from ..ops.logprobs import full_logprobs_for_check_sharded

    rows = full_logprobs_for_check_sharded(
        tempered, vocab_start_index=vocab_start_index, vocab_end_index=vocab_end_index, group=group
    )
    return rows, temperature_fp32


__all__ = [
    "PIK_LEAVES",
    "TRAINER_ENV",
    "apply_trainer_env",
    "compute_full_logprobs_for_check",
    "compute_full_logprobs_for_check_shard",
    "install_trainer_kernels",
    "pik_leaves",
]
