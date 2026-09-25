"""The plain-torch REFERENCE of the attention family: rope, the two cores and the output gate.

A reference is the SEMANTIC statement of an op id: readable eager torch, layouts thd (``[T, ...]``),
no kernel and no runtime import. It is NOT bitwise with the kernel beside it
(``ops/attention/varlen_core.py``) and must never be able to pass for one: it is what the L0/L1 CPU
tests compare against, what the R8 seam gate runs, and what ``isoexec.nn.resolve``
answers with on a non-accelerator host.

The bodies moved here verbatim from ``common/reference.py`` when the reference arm came to sit
beside its families (``docs/nn-component-api.md`` section 9, migration step 2) -- character for
character, because a reference whose arithmetic silently moved is the failure mode this tree exists
to prevent.

``rope.apply`` lives here for the reason ``ops/attention/rope.py`` states: the rotation is consumed
by the GQA and MLA rows and by nothing else, so the family that owns those rows owns it.
:func:`ref_rope_apply`'s ``seq`` argument is part of the call convention -- the fused twin parks its
cos/sin on it -- and the reference computes and carries nothing.

``attention.core.mla`` is the UNABSORBED torch algebra: it materializes k_nope and the values from
the latent and runs the ordinary GQA core over them, where ``ops/attention/mla_absorbed.py`` runs
the contracted absorbed forward. One function, stated two ways; this is the readable one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..binding import ReferenceBinding

if TYPE_CHECKING:  # the plan is DUCK-TYPED at runtime -- ops/reference.py imports this module, never the reverse
    from ..reference import ReferencePlan


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _rotate_interleaved(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def ref_rope_apply(q, k, freqs, *, style: str, rotary_dim: int, seq=None):
    """Partial rotary on the first ``rotary_dim`` dims, fp32 cos/sin and fp32 math, one round per tensor.

    ``seq`` is part of the call convention (the fused twin parks its cos/sin on it); the reference
    computes and carries nothing."""
    cos, sin = torch.cos(freqs), torch.sin(freqs)

    def one(x):
        xf = x.to(torch.float32)
        xr, xp = xf[..., :rotary_dim], xf[..., rotary_dim:]
        if style == "neox":
            c = torch.cat((cos, cos), dim=-1)[:, None, :]
            s = torch.cat((sin, sin), dim=-1)[:, None, :]
            rot = xr * c + _rotate_half(xr) * s
        elif style == "interleaved":
            c = cos.repeat_interleave(2, dim=-1)[:, None, :]
            s = sin.repeat_interleave(2, dim=-1)[:, None, :]
            rot = xr * c + _rotate_interleaved(xr) * s
        else:
            raise ValueError(style)
        return torch.cat((rot, xp), dim=-1).to(x.dtype)

    return one(q), one(k)


def ref_attention_core(q, k, v, cu_seqlens, max_seqlen: int, scale: float) -> torch.Tensor:
    """Causal GQA per packed sequence, fp32 softmax; returns [T, hq, dv] in q's dtype."""
    del max_seqlen
    T, hq, d = q.shape
    hk = k.shape[1]
    rep = hq // hk
    out = torch.empty(T, hq, v.shape[-1], dtype=q.dtype, device=q.device)
    cu = cu_seqlens.tolist()
    for i in range(len(cu) - 1):
        a, b = cu[i], cu[i + 1]
        qs = q[a:b].to(torch.float32).transpose(0, 1)  # [hq, L, d]
        ks = k[a:b].to(torch.float32).repeat_interleave(rep, dim=1).transpose(0, 1)
        vs = v[a:b].to(torch.float32).repeat_interleave(rep, dim=1).transpose(0, 1)
        L = b - a
        s = (qs @ ks.transpose(-1, -2)) * scale
        mask = torch.ones(L, L, dtype=torch.bool, device=q.device).tril()
        s = s.masked_fill(~mask, float("-inf"))
        p = torch.softmax(s, dim=-1)
        out[a:b] = (p @ vs).transpose(0, 1).to(q.dtype)
    return out


def ref_attention_gate(o: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (o.to(torch.float32) * torch.sigmoid(gate.to(torch.float32))).to(o.dtype)


def ref_mla_core(q_nope, q_pe, c, k_pe, uk, uv, seq, scale):
    """Unabsorbed torch algebra reference, not the contracted absorbed forward."""
    heads = q_nope.shape[1]
    latent = c.unsqueeze(0).expand(heads, -1, -1)
    k_nope = torch.bmm(latent, uk.transpose(1, 2)).transpose(0, 1)
    values = torch.bmm(latent, uv.transpose(1, 2)).transpose(0, 1)
    q = torch.cat((q_nope, q_pe), dim=-1)
    k = torch.cat((k_nope, k_pe.unsqueeze(1).expand(-1, heads, -1)), dim=-1)
    return ref_attention_core(q, k, values, seq.cu_seqlens, seq.max_q, scale)


def bindings(plan: "ReferencePlan") -> dict[str, ReferenceBinding]:
    """This family's contribution to ``ops/reference.py::reference_table``."""
    del plan  # nothing here is a function of the caller's leaf plan or gamma conventions
    return {
        "rope.apply": ReferenceBinding(ref_rope_apply, "ref.rope"),
        "attention.core.gqa": ReferenceBinding(ref_attention_core, "ref.attention"),
        "attention.core.mla": ReferenceBinding(ref_mla_core, "ref.mla_unabsorbed"),
        "attention.gate": ReferenceBinding(ref_attention_gate, "ref.sigmoid_gate"),
    }


__all__ = [
    "bindings",
    "ref_attention_core",
    "ref_attention_gate",
    "ref_mla_core",
    "ref_rope_apply",
]
