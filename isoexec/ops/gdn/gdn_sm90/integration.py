"""Trainer SM90 recurrence forward with FLA's numerical chunked backward.
Gradients cover q, k, v, a, b, A_log and dt_bias; initial state is constant and backward is not deterministic."""

from __future__ import annotations

from functools import lru_cache

import torch

from isoexec.ops.gdn.gdn_sm90 import ops


@lru_cache(None)
def _fla_chunk():
    """The real FLA ``chunk_gated_delta_rule`` (fused Triton backward), loaded once."""
    from isoexec.ops.gdn.gdn_sm90.gdn_fla_backward import get_fla_chunk_backward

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
