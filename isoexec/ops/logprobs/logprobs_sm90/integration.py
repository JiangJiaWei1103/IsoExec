"""Host adapters for the SM90 logprobs kernels, selected by ``ops/_dispatch`` (arch ``sm90``).

The v1 recipe is a different fp32 function than ATen, so both runtimes switch together. Every host
call site -- the trainer binding, ``runtimes/vllm/wrapper.py``, the vLLM sampler hooks and SGLang --
calls :func:`full_logprobs` / :func:`sampled_logprobs` directly. Both return ``None`` to DECLINE a
layout they do not serve. The optional ``reference`` argument is not evaluated: adapter calls add
no comparison, collective or latch. Callers retain their existing decline handling. A non-CUDA tensor
declines, and a CUDA host whose arch is not ``sm90`` refused at the arch seam.

:func:`bind` is the table half: it retags ``logprobs.log_softmax`` on BOTH hosts so the execution
digest names the recipe that runs, so a pair that resolved it differently refuses.

"""

from __future__ import annotations

import torch
import torch.distributed as dist

from . import ops

#: How the temperature divide composes with the row reduction; part of the peer handshake's scoring
#: digest (``checks/handshake``).
TEMPERATURE_FUSION_POLICY = "rowinv_temperature_v1:full_rows>=128|vocab<=2048;otherwise=div_then_rowinv"

_S = {"full_calls": 0, "full_rows": 0, "sampled_calls": 0, "tokens": 0, "declined": 0, "decline_reason": ""}


def stats() -> dict:
    return dict(_S)


def _decline(reason: str):
    _S["declined"] += 1
    _S["decline_reason"] = reason
    return None


def full_logprobs(logits, *, src_dtype=None, reference=None, temperature=None):
    """Full ``[N, V]`` fp32 rows, or ``None`` to decline."""
    if logits.ndim != 2 or not logits.is_cuda:
        return _decline("layout/device")
    if logits.dtype not in (torch.float32, torch.bfloat16) or not ops.supports(logits.shape[-1]):
        return _decline(f"dtype {logits.dtype} / vocab {logits.shape[-1]}")
    _S["full_calls"] += 1
    _S["full_rows"] += logits.shape[0]
    with torch.no_grad():
        return ops.full_logprobs(logits, temperature=temperature)


def sampled_logprobs(logits, target, *, vocab_start_index, vocab_end_index, group, src_dtype=None, reference=None):
    """Sampled logprobs over a TP vocab shard + group, differentiable; ``None`` declines."""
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

    The CALLABLE is left alone: both hosts' bindings already call this module's adapters. What this
    adds is the LEDGER --
    ``OpBinding.impl_id`` is the string ``record_installs`` attests and ``checks/execution`` digests,
    so leaving it at ``aten_reference`` would attest ATen in a process running the online leaf-8
    recipe. Binding it here also makes the switch a CROSS-HOST one: the trainer
    and the engine both reach this through ``bind_arch_impls``, so the execution digest REFUSES a pair
    that resolved the family differently.

    ``cfg`` is accepted and unused, so the seam calls every family's ``bind`` the same way.

    Vocabulary support is NOT checked here: the head width is ``cfg.padded_vocab`` but the operand a
    rank actually hands the kernel depends on the placement (``shard()`` has not run yet at bind
    time) and on whether the caller gathered first. ``ops.supports`` is enforced per call by the
    adapters above, which DECLINE rather than serve different bits.
    """
    from ....common.bindings import OpBinding

    b = entries.get("logprobs.log_softmax")
    if b is None:
        return
    entries["logprobs.log_softmax"] = OpBinding(b.fn, IMPL, subsumes=b.subsumes, pins=dict(PINS))
