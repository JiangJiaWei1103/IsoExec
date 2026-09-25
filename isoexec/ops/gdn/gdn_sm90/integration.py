"""Trainer binding: the deterministic SM90 forward with a fast (non-deterministic) chunked backward.

The forward is ``ops.prefill`` -- the arithmetic identity every site shares. The backward has no
determinism requirement (design decision recorded in README "Backward"), so it uses FLA's fused Triton
chunk kernels, which are tensor-core chunked and much cheaper than differentiating the token recurrence:
they recompute their own forward, and their gradients are the gradients of the same mathematical
function, agreeing with a float64 reference to the tolerance the tests assert.

Gradients are returned for q, k, v, a, b, A_log and dt_bias; the initial state is treated as a constant
(the trainer never passes one).
"""

from __future__ import annotations

from functools import lru_cache

import torch

from . import ops


@lru_cache(None)
def _fla_chunk():
    """The real FLA ``chunk_gated_delta_rule`` (fused Triton backward), loaded once."""
    from .gdn_fla_backward import get_fla_chunk_backward

    return get_fla_chunk_backward()


def _fla_grads(q, k, v, a, b, A_log, dt_bias, cu_seqlens, do):
    """d(q, k, v, a, b, A_log, dt_bias) from FLA's chunked fwd+bwd on the raw (unprepared) inputs."""
    chunk = _fla_chunk()
    cu = cu_seqlens.to(torch.int64)
    cu_cpu = cu.cpu()
    with torch.enable_grad():
        leaves = [t.detach().requires_grad_(True) for t in (q, k, v, a, b, A_log.float(), dt_bias.float())]
        ql, kl, vl, al, bl, Al, dl = leaves
        o, _ = chunk(
            ql.unsqueeze(0),
            kl.unsqueeze(0),
            vl.unsqueeze(0),
            al.unsqueeze(0),
            bl.unsqueeze(0),
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            use_gate_in_kernel=True,
            A_log=Al,
            dt_bias=dl,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu_cpu,
        )
        grads = torch.autograd.grad(o, leaves, do.unsqueeze(0).to(o.dtype))
    return grads


class _Core(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, a, b, A_log, dt_bias, cu_seqlens, plan, max_seqlen):
        with torch.no_grad():
            o = ops.prefill(q, k, v, a, b, A_log, dt_bias, cu_seqlens, plan=plan, max_seqlen=max_seqlen)
        ctx.save_for_backward(q, k, v, a, b, A_log, dt_bias, cu_seqlens)
        return o

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, do):
        q, k, v, a, b, A_log, dt_bias, cu_seqlens = ctx.saved_tensors
        g = _fla_grads(q, k, v, a, b, A_log, dt_bias, cu_seqlens, do)
        out = [gr[0] if gr.dim() == 4 else gr for gr in g[:5]] + list(g[5:])
        out = [gr.to(t.dtype) for gr, t in zip(out, (q, k, v, a, b, A_log, dt_bias))]
        return (*out, None, None, None)


def gdn_sm90_core(q, k, v, a, b, A_log, dt_bias, cu_seqlens, *, plan=None, max_seqlen=None):
    """Trainer forward (packed varlen, zero initial state) with gradients. Returns [T, hv, 128] bf16."""
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, a, b, A_log, dt_bias)
    ):
        return _Core.apply(q, k, v, a, b, A_log, dt_bias, cu_seqlens, plan, max_seqlen)
    with torch.no_grad():
        return ops.prefill(q, k, v, a, b, A_log, dt_bias, cu_seqlens, plan=plan, max_seqlen=max_seqlen)


#: The registered impl id on ``gdn.core`` (``spec.py``).
IMPL = "cuda_recurrence_v1"


#: The ops the fused recurrence also computes, wherever a binding says it owns them.
_OWNED = ("gdn.l2norm", "gdn.gating")


def bind(entries: dict, cfg=None) -> None:
    """Retag ``gdn.core`` on a host table IN PLACE (call through ``ops/_dispatch``).

    The callables are unchanged: the trainer's already dispatches to :func:`gdn_sm90_core` and the
    engine's builds ``Sm90GDN`` on the arch that selects this package; this names what they run.
    Pins are kept as the host set them -- the digest reads only the inputs this impl declares, and
    it declares none.

    The retag follows the op ids WHEREVER they occur, including as values inside another binding's
    ``owns``: the one kernel computes the l2norm and the gate too, so a binding that folds them in
    must name THIS impl id for them, not the eager core's. That used to be smuggled in by both
    impls sharing one twin class, which is what let one class name four ops.

    THE TREE PATH IS ``ops/gdn/resolve.py``, which reads this module's ``IMPL`` and ``_OWNED``. This retagger and that resolver make ONE statement about the same
    selected package, which is why both read the impl id from the module constant above rather than
    spelling it twice: they cannot name different kernels for one op without that constant changing
    under both. ``bind`` stays for as long as a host assembles an ``OpTable`` (``runtimes/*/``) and
    goes with the host tables in migration step 8 (``docs/nn-component-api.md`` section 9); a placed
    ``isoexec.nn`` tree never reaches it.
    """
    from ....core.bindings import OpBinding

    for op_id, b in list(entries.items()):
        owned = {k: (IMPL if k in _OWNED else v) for k, v in b.owns.items()}
        if op_id == "gdn.core":
            entries[op_id] = OpBinding(b.fn, IMPL, owns=owned, pins=dict(b.pins or {}))
        elif owned != dict(b.owns):
            entries[op_id] = OpBinding(b.fn, b.impl_id, owns=owned, pins=dict(b.pins or {}))
