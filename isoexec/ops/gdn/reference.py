"""The plain-torch REFERENCE of the GDN family: the short convolution and the gated delta rule.

A reference is the SEMANTIC statement of an op id: readable eager torch, layouts thd (``[T, ...]``),
no kernel and no runtime import. It is NOT bitwise with the kernel beside it
(``ops/gdn/trainer.py``) and must never be able to pass for one: it is what the L0/L1 CPU
tests compare against, what the R8 seam gate runs, and what ``isoexec.nn.resolve``
answers with on a non-accelerator host.

The bodies moved here verbatim from ``common/reference.py`` when the reference arm came to sit
beside its families (``docs/nn-component-api.md`` section 9, migration step 2) -- character for
character, because a reference whose arithmetic silently moved is the failure mode this tree exists
to prevent.

:func:`ref_gdn_core` computes the l2 norm and the gating IN-KERNEL, exactly as the fused impl does,
which is why ``ops/reference.py::reference_table`` binds it as the OWNER of ``gdn.l2norm`` and
``gdn.gating``. A reference table that bound those two separately would state a composition the
production fused kernel never runs, and the digest would then compare a different set of stages.

``conv.short`` is answered by this family rather than by one of its own -- ``ops/_resolve.py``'s
``FAMILY_PACKAGES`` maps ``conv`` here -- because the short convolution is consumed by GDN rows and
by nothing else.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from ..binding import ReferenceBinding

if TYPE_CHECKING:  # the plan is DUCK-TYPED at runtime -- ops/reference.py imports this module, never the reverse
    from ..reference import ReferencePlan


def ref_conv_short(x: torch.Tensor, w: torch.Tensor, cu_seqlens) -> torch.Tensor:
    """Causal depthwise conv over each packed sequence + silu; [T, C], w [C, 1, K]."""
    C, _, K = w.shape
    out = torch.empty_like(x)
    cu = cu_seqlens.tolist()
    for i in range(len(cu) - 1):
        a, b = cu[i], cu[i + 1]
        xs = x[a:b].to(torch.float32).t()[None]  # [1, C, L]
        y = F.conv1d(xs, w.to(torch.float32), padding=K - 1, groups=C)[..., : b - a]
        out[a:b] = F.silu(y)[0].t().to(x.dtype)
    return out


def ref_gdn_l2norm(q, k):
    def n(x):
        xf = x.to(torch.float32)
        return (xf * torch.rsqrt((xf * xf).sum(-1, keepdim=True) + 1e-6)).to(x.dtype)

    return n(q), n(k)


def ref_gdn_core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size: int) -> torch.Tensor:
    """Recurrent gated delta rule in fp32 (l2norm + gating in-kernel, like the fused impl):
    S_t = S_{t-1} * exp(g_t); delta = beta_t * (v_t - k_t S_{t-1}exp(g_t)); S_t += k_t^T delta; o_t = q_t S_t."""
    del chunk_size
    T, hk, dk = q.shape
    hv, dv = v.shape[1], v.shape[2]
    rep = hv // hk
    qn, kn = ref_gdn_l2norm(q.to(torch.float32), k.to(torch.float32))
    qn = qn.repeat_interleave(rep, dim=1)
    kn = kn.repeat_interleave(rep, dim=1)
    g = -torch.exp(A_log.to(torch.float32)) * F.softplus(alpha.to(torch.float32) + dt_bias.to(torch.float32))  # [T, hv]
    b = torch.sigmoid(beta.to(torch.float32))
    vf = v.to(torch.float32)
    out = torch.empty(T, hv, dv, dtype=torch.float32, device=v.device)
    cu = cu_seqlens.tolist()
    for i in range(len(cu) - 1):
        S = torch.zeros(hv, dk, dv, dtype=torch.float32, device=v.device)
        for t in range(cu[i], cu[i + 1]):
            S = S * torch.exp(g[t])[:, None, None]
            kv_mem = torch.einsum("hk,hkv->hv", kn[t], S)
            delta = b[t][:, None] * (vf[t] - kv_mem)
            S = S + kn[t][:, :, None] * delta[:, None, :]
            out[t] = torch.einsum("hk,hkv->hv", qn[t], S)
    return out.to(v.dtype)


def ref_gdn_gating(o):
    return o


def bindings(plan: "ReferencePlan") -> dict[str, ReferenceBinding]:
    """This family's contribution to ``ops/reference.py::reference_table``.

    ``gdn.core`` OWNS ``gdn.l2norm`` and ``gdn.gating`` because :func:`ref_gdn_core` computes both
    in-kernel, like the production fused impl -- so a table built from this module skips exactly the
    steps the eager host skips.
    """
    del plan
    return {
        "conv.short": ReferenceBinding(ref_conv_short, "ref.conv_silu"),
        "gdn.core": ReferenceBinding(
            ref_gdn_core,
            "ref.gdn_recurrent",
            owns={"gdn.l2norm": "ref.gdn_recurrent", "gdn.gating": "ref.gdn_recurrent"},
        ),
    }


__all__ = [
    "bindings",
    "ref_conv_short",
    "ref_gdn_core",
    "ref_gdn_gating",
    "ref_gdn_l2norm",
]
