"""Host adapters for the SM90 conv, selected by ``ops/_dispatch`` (arch ``sm90``).

The recipe differs from the vendored vLLM Triton pair, so both hosts switch together. :func:`install`
rebinds the module attributes every IsoExec call site resolves at call time
(``ops.conv.vendored.causal_conv1d.causal_conv1d_fn/update`` for the engine's CprGDN, and
``ops.gdn.gdn_ops.gdn_native_conv`` for the trainer binding ``host.conv_short_native``); it is
idempotent and runs from the one per-process install point both runtimes reach,
``runtimes/eager/host.install_trainer_kernels``.

WHY THERE IS NO OpTable BINDING (unlike ``norms_sm90`` / ``rope_sm90`` / ``logprobs_sm90``). The engine
table has no ``conv.short`` entry at all: ``runtimes/vllm/wrapper.engine_op_table`` drops it and
``gdn.core`` SUBSUMES it, because the cpr state machine owns the conv, its window and the core in one
binding. So there is no engine binding for a ``conv.short`` impl id to be attested by, and
``checks/execution.execution_view`` gives the engine's subsumed ``conv.short`` the OWNER's twin class
(``gdn.cpr``). Retagging the trainer's ``conv.short`` to a class of one would make the two execution
digests DISAGREE on a pair running the same kernel. Putting ``sm90_cuda_v1`` INSIDE ``gdn.cpr`` is not
available either: that class's claim is bitwise equality, and this recipe is explicitly not bitwise
equal to the Triton pair (README).

What guards the pair instead is check 3: ``ops/_dispatch.resolved()`` reports the RESOLVED selection
and ``checks/toolchain`` compares it, so two hosts that resolve ``conv`` differently -- by override or
by revision -- refuse at the handshake even though their tables agree.
"""

from __future__ import annotations

import torch

from . import ops

_COUNTS = {"varlen": 0, "update": 0, "train": 0}
_INSTALLED = {}


def stats() -> dict:
    return dict(_COUNTS)


def causal_conv1d_fn(
    x,
    weight,
    bias,
    conv_states,
    query_start_loc,
    cache_indices=None,
    has_initial_state=None,
    activation="silu",
    pad_slot_id=-1,
    null_block_id=0,
    block_idx_first_scheduled_token=None,
    block_idx_last_scheduled_token=None,
    initial_state_idx=None,
    num_computed_tokens=None,
    block_size_to_align=0,
    metadata=None,
    validate_data=False,
):
    """Drop-in for vLLM's ``causal_conv1d_fn``: ``x`` is the channel-last ``[D, T]`` view; returns ``[D, T]``."""
    if block_idx_last_scheduled_token is not None or initial_state_idx is not None:
        raise NotImplementedError("conv_sm90: mamba prefix-cache block addressing is not supported")
    _COUNTS["varlen"] += 1
    xt = x.transpose(0, 1)
    n = query_start_loc.shape[0] - 1
    if cache_indices is None:
        cache_indices = torch.arange(n, dtype=torch.int32, device=x.device)
    if has_initial_state is None:
        has_initial_state = torch.zeros(n, dtype=torch.bool, device=x.device)
    y = ops.varlen(
        xt,
        weight,
        bias,
        cu_seqlens=query_start_loc,
        activation=activation,
        conv_state=conv_states,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        null_block_id=null_block_id if null_block_id is not None else -1,
    )
    return y.transpose(0, 1)


def causal_conv1d_update(
    x,
    conv_state,
    weight,
    bias=None,
    activation=None,
    conv_state_indices=None,
    num_accepted_tokens=None,
    query_start_loc=None,
    max_query_len=-1,
    null_block_id=0,
    block_idx_last_scheduled_token=None,
    initial_state_idx=None,
    validate_data=False,
):
    """Drop-in for vLLM's single-token ``causal_conv1d_update`` (in place into ``x``)."""
    if num_accepted_tokens is not None or query_start_loc is not None or block_idx_last_scheduled_token is not None:
        raise NotImplementedError("conv_sm90: speculative / varlen / APC decode forms are not supported")
    if x.ndim != 2:
        raise NotImplementedError("conv_sm90: decode update takes [N, D]")
    _COUNTS["update"] += 1
    if isinstance(activation, bool):
        activation = "silu" if activation else None
    idx = conv_state_indices
    if idx is None:
        idx = torch.arange(x.shape[0], dtype=torch.int32, device=x.device)
    return ops.update(
        x, conv_state, weight, bias, activation=activation, cache_indices=idx,
        null_block_id=null_block_id if null_block_id is not None else -1, out=x,
    )


def gdn_native_conv(x, weight, bias, *, cu_seqlens, activation="silu"):
    """Trainer: the ``gdn_ops.gdn_native_conv`` signature (x [T, D], weight [D, W])."""
    _COUNTS["train"] += 1
    return ops.conv(x, weight, bias, cu_seqlens=cu_seqlens, activation=activation)


def install() -> bool:
    """Rebind IsoExec's conv call sites to the SM90 kernels. Idempotent; returns True once active."""
    if _INSTALLED:
        return True
    from ..conv.vendored import causal_conv1d as vendored
    from ..gdn import gdn_ops

    _INSTALLED["fn"] = vendored.causal_conv1d_fn
    _INSTALLED["update"] = vendored.causal_conv1d_update
    _INSTALLED["native"] = gdn_ops.gdn_native_conv
    vendored.causal_conv1d_fn = causal_conv1d_fn
    vendored.causal_conv1d_update = causal_conv1d_update
    gdn_ops.gdn_native_conv = gdn_native_conv
    print("[ISOEXEC-CONV-SM90] conv.short -> conv_sm90 v1 (engine update/prefill + trainer fwd/bwd)", flush=True)
    return True


def uninstall() -> None:
    if not _INSTALLED:
        return
    from ..conv.vendored import causal_conv1d as vendored
    from ..gdn import gdn_ops

    vendored.causal_conv1d_fn = _INSTALLED.pop("fn")
    vendored.causal_conv1d_update = _INSTALLED.pop("update")
    gdn_ops.gdn_native_conv = _INSTALLED.pop("native")
