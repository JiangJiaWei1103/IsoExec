"""Host adapters for the SM90 logprobs kernels, selected by ``ops/_dispatch`` (arch ``sm90``).

The v1 recipe is a different fp32 function than ``ops/logprobs/rowinv`` (and ATen), so both runtimes
must switch together. ``install()`` rebinds ``rowinv.rowinv_full_logprobs`` and
``rowinv.rowinv_sampled_logprobs`` to same-signature adapters, so every call site that resolves those
names at call time (the trainer host binding, ``runtimes/vllm/wrapper.py``, SGLang) follows. The vLLM V1
sampler hook binds the name when it is INSTALLED, so ``install()`` must run before
``patch_vllm_sampler_logprobs_rowinv`` (e.g. at worker import). Unsupported layouts return ``None``
(caller keeps the incumbent), exactly like rowinv's decline.

WHERE IT IS CALLED, and why the order is satisfied. ``runtimes/eager/host.install_trainer_kernels`` --
the one per-process install point both sides reach. In the engine worker that call is
``UnifiedModelVLLMWrapper.__init__``'s FIRST install, several lines BEFORE
``patch_vllm_sampler_logprobs_rowinv()``, which captures ``rowinv_full_logprobs`` BY VALUE into its
closure (``runtimes/vllm/vllm_patches.py``). So the live V1 producer -- ``Sampler.compute_logprobs``,
the single site that makes both sampled and prompt logprobs -- gets the SM90 adapter. Reversing that
order would leave the hook on the Kahan fold while the table attested the SM90 recipe.

:func:`bind` is the table half: it retags ``logprobs.log_softmax`` on BOTH hosts so the execution
digest names the recipe that runs, so a pair that resolved it differently refuses.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from . import ops

_S = {"full_calls": 0, "full_rows": 0, "sampled_calls": 0, "tokens": 0, "declined": 0, "decline_reason": ""}
_ORIG = {}


def stats() -> dict:
    return dict(_S)


def _decline(reason: str):
    _S["declined"] += 1
    _S["decline_reason"] = reason
    return None


def full_logprobs(logits, *, src_dtype=None, reference=None, temperature=None):
    """``rowinv_full_logprobs`` signature: full ``[N, V]`` fp32 rows, or ``None`` to decline."""
    # No arch re-check: these adapters are installed only where ops/_dispatch selected this package.
    if logits.ndim != 2 or not logits.is_cuda:
        return _decline("layout/device")
    if logits.dtype not in (torch.float32, torch.bfloat16) or not ops.supports(logits.shape[-1]):
        return _decline(f"dtype {logits.dtype} / vocab {logits.shape[-1]}")
    _S["full_calls"] += 1
    _S["full_rows"] += logits.shape[0]
    with torch.no_grad():
        return ops.full_logprobs(logits, temperature=temperature)


def sampled_logprobs(logits, target, *, vocab_start_index, vocab_end_index, group, src_dtype=None, reference=None):
    """``rowinv_sampled_logprobs`` signature (TP shard + group), differentiable; ``None`` declines."""
    world = 1 if group is None else dist.get_world_size(group=group)
    V_local = logits.shape[-1]
    if not logits.is_cuda or logits.dtype not in (torch.float32, torch.bfloat16):
        return _decline("device/dtype")
    if not ops.supports(V_local * world, world) or vocab_end_index - vocab_start_index != V_local:
        return _decline(f"vocab {V_local}x{world} / partition")
    _S["sampled_calls"] += 1
    _S["tokens"] += target.numel()
    return ops.sampled_logprobs(logits, target, vocab_start_index=vocab_start_index, group=group)


#: The registered impl id on BOTH ``logprobs_sm90.log_softmax`` and the table seam
#: ``logprobs.log_softmax`` (``_register.py``), and the pins that impl declares.
IMPL = "sm90_online_leaf8_v1"
PINS = {"leaves": ops.LEAVES, "strip": ops.STRIP, "lanes": ops.LANES, "accum": "fp32"}


def bind(entries: dict, cfg=None) -> None:
    """Retag ``logprobs.log_softmax`` on a host table IN PLACE (call through ``ops/_dispatch``).

    The CALLABLE is deliberately left alone. Both hosts' bindings resolve
    ``rowinv.rowinv_{full,sampled}_logprobs`` at call time (a function-local import), so
    :func:`install` has already redirected the kernel on both sides; what this adds is the LEDGER --
    ``OpBinding.impl_id`` is the string ``record_installs`` attests and ``checks/execution`` digests,
    so leaving it at ``rowinv_leaftree`` would attest a Kahan BLOCK=4096 fold in a process running
    the online leaf-8 recipe. Binding it here also makes the switch a CROSS-HOST one: the trainer
    and the engine both reach this through ``bind_arch_impls``, so the execution digest REFUSES a pair
    that resolved the family differently.

    ``cfg`` is accepted and unused, so the seam calls every family's ``bind`` the same way.

    Vocabulary support is NOT checked here: the head width is ``cfg.padded_vocab`` but the operand a
    rank actually hands the kernel depends on the placement (``shard()`` has not run yet at bind
    time) and on whether the caller gathered first. ``ops.supports`` is enforced per call by the
    adapters above, which DECLINE rather than serve different bits.
    """
    from ...common.bindings import OpBinding

    b = entries.get("logprobs.log_softmax")
    if b is None:
        return
    entries["logprobs.log_softmax"] = OpBinding(b.fn, IMPL, subsumes=b.subsumes, pins=dict(PINS))


def install() -> bool:
    """Point ``rowinv``'s two entry points at the SM90 adapters. Idempotent; True once active."""
    if _ORIG:
        return True
    from ..logprobs import rowinv

    _ORIG["full"] = rowinv.rowinv_full_logprobs
    _ORIG["sampled"] = rowinv.rowinv_sampled_logprobs
    rowinv.rowinv_full_logprobs = full_logprobs
    rowinv.rowinv_sampled_logprobs = sampled_logprobs
    print("[ISOEXEC-LOGPROBS-SM90] rowinv full/sampled entries -> logprobs_sm90 v1 (online leaf8/256 lanes)", flush=True)
    return True


def uninstall() -> None:
    if not _ORIG:
        return
    from ..logprobs import rowinv

    rowinv.rowinv_full_logprobs = _ORIG.pop("full")
    rowinv.rowinv_sampled_logprobs = _ORIG.pop("sampled")
