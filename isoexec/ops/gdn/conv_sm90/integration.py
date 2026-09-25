"""Host adapters for the SM90 conv, selected by ``ops/_dispatch`` (arch ``sm90``).

The recipe differs from the vendored vLLM Triton pair, so both hosts switch together. :func:`install`
rebinds the module attributes every IsoExec call site resolves at call time
(``ops.gdn.conv_sm90.vendored.causal_conv1d.causal_conv1d_fn/update`` for the engine's CprGDN, and
``ops.gdn.gdn_sm90.gdn_ops.gdn_native_conv`` for the trainer binding ``host.conv_short_native``); it is
idempotent and runs from the one per-process install point both runtimes reach,
``runtimes/eager/host.install_trainer_kernels``.

:func:`bind` is the table half. It retags ``conv.short`` to ``sm90_cuda_v1`` wherever that op id
occurs: the trainer's standalone entry, and the value under ``conv.short`` in the engine
``gdn.core`` binding's ``owns`` (the engine table has no standalone entry -- the state machine owns
the conv, its window and the core). Both hosts then name the same conv impl for the same op, which
is why the two views still hash equal; it used to be smuggled in by the two cores sharing a twin
class that spanned four op ids.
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


#: The registered impl id on ``conv.short`` (``ops/gdn/gdn_sm90/spec.py``).
IMPL = "sm90_cuda_v1"


def bind(entries: dict, cfg=None) -> None:
    """Retag ``conv.short`` IN PLACE (call through ``ops/_dispatch``); the callable is unchanged --
    it resolves the conv :func:`install` rebound.

    ``conv.short`` occurs two ways and both are retagged: standalone, as the trainer binds it, and
    as a value inside the engine's ``gdn.core.owns``, where the fused core computes the conv rather
    than calling it. They are the same op id naming the same kernel, so the seam rewrites both.

    THE TREE PATH IS ``ops/gdn/resolve.py``. This retagger and that resolver make ONE statement about the same
    selected package, which is why both read the impl id from the module constant above rather than
    spelling it twice: they cannot name different kernels for one op without that constant changing
    under both. ``bind`` stays for as long as a host assembles an ``OpTable`` (``runtimes/*/``) and
    goes with the host tables in migration step 8 (``docs/nn-component-api.md`` section 9); a placed
    ``isoexec.nn`` tree never reaches it.
    """
    from ....core.bindings import OpBinding

    for op_id, b in list(entries.items()):
        owned = {k: (IMPL if k == "conv.short" else v) for k, v in b.owns.items()}
        if op_id == "conv.short":
            entries[op_id] = OpBinding(b.fn, IMPL, owns=owned, pins=dict(b.pins or {}))
        elif owned != dict(b.owns):
            entries[op_id] = OpBinding(b.fn, b.impl_id, owns=owned, pins=dict(b.pins or {}))


def install() -> bool:
    """Rebind IsoExec's conv call sites to the SM90 kernels. Idempotent; returns True once active."""
    if _INSTALLED:
        return True
    from ..gdn_sm90 import gdn_ops
    from .vendored import causal_conv1d as vendored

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
    from ..gdn_sm90 import gdn_ops
    from .vendored import causal_conv1d as vendored

    vendored.causal_conv1d_fn = _INSTALLED.pop("fn")
    vendored.causal_conv1d_update = _INSTALLED.pop("update")
    gdn_ops.gdn_native_conv = _INSTALLED.pop("native")
