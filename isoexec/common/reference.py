"""Plain-torch REFERENCE bindings for every v1 op id (L0/L1 tests, the R8 seam gate, the CPU smoke
forward). These are the semantic references -- readable eager torch, NOT bitwise with the trainer's
kernels; a host binds real kernels (``runtimes/eager/host.py``). Layouts are thd: ``[T, ...]``.

No kernel, no runtime import (L2). ``reference_table()`` returns an OpTable over all of them.

Rounding schedules recorded on this module's ops (moved verbatim from ``ImplSpec.rounding.documentary``, which
M6.4 deleted; the registry keeps only the pins a host must set):

``embed.lookup:eager``
    F.embedding on the logical `lm.embed.weight` sub-tensor. Under TP the host's shard() replaces it with the
    vocab-parallel gather + collectives.tree_all_reduce of the masked partials (each row has exactly one
    non-zero addend, so the reduction is order-free and the result equals the TP=1 gather bitwise).

``logprobs.head:eager``
    logits = hidden @ lm.head.weight^T with fp32 output (the fp32 residual of Megatron's output layer / vLLM's
    compute_logits). Consumed only by logprobs.log_softmax:rowinv_leaftree, which owns the vocab reduction.
    WHERE THE fp32 IS: `boundary_out_dtype` is the dtype that LEAVES the region, and the GEMM itself is bf16
    (`gemm_dtype`, an interior fact) with an exact widening at the boundary. Nothing in the reference stack runs
    an fp32 head GEMM: mcore's `fp32_output` is a Float16Module.forward keyword applying float16_to_fp32 to an
    already-bf16 output (hence ISOEXEC_SCORING_LOGITS_BF16 being DEPLOYMENT-classified -- it moves WHERE
    the exact widening happens); vLLM's head_dtype=float32 is refused for generative runners in the pinned wheel
    and its LogitsProcessor runs the head in model dtype; and the A19 oracle binds this region as
    `ref.head_bf16` (common/reference.ref_head -> ref_mm). A binding that declared `bf16->fp32` under the
    `boundary_out_dtype` key was describing the interior under the boundary's name.

``logprobs.lm_head_slice:identity``
    The trainer half of the row-selection stage: `lm_head_slice_identity` returns the hidden states unchanged,
    so the head runs over every row. It is the identity, not an absence -- the stage exists on both sides and
    the sides differ in WHICH rows, which is exactly what a region id is for. The engine half is the identity
    too: the selection itself is the ENGINE's (vLLM's `logits_indices`, SGLang's LogitsProcessor), applied to
    the hidden states before `compute_logits` is called, so what the op names is which rows arrived.

``logprobs.log_softmax:aten_reference``
    manual log_softmax = (x - amax(x)) - log(sum(exp(x - amax(x)))) in float32, then gather -- NOT
    torch.log_softmax (a different kernel, not bitwise-equal to the trainer's manual formulation). Must
    reproduce aten's exact reduction order; do not re-order the reduction. Same input logits (bitwise forward) +
    same ops => bitwise rollout==train logprobs.

``mlp.act:eager``
    `h = silu(gate) * (up + 0.0)`, gate/up bf16 from the fc1 GEMMs (mm region), h bf16 into the fc2 GEMM.
    aten::silu on bf16 computes x * sigmoid(x) in fp32 opmath and rounds once; aten::mul rounds once more. NOT
    the single-round fp32 `(silu(g.f32) * u.f32).bf16` -- that differs in the last bit for a measurable fraction
    of elements. Elementwise: batch/prefix invariant by construction. Bitwise-equal to mcore MLP.forward's
    local-spec glu at glu_linear_offset=0.0 (M2 gate, tiny dense + Qwen3.5-9B), which is how the unified model
    agrees with the bridge-built oracle at the mlp stage. The MoE entries pin `act=silu_mul@1` naming this
    function (A37).

``moe.route_score:deterministic_fp32_gemm``
    mcore TopKRouter.gating: torch.mm(x.float(), w.float().t()), routed through the installed aten::mm override
    so AUTOGRAD is kept (calling the Triton kernel as a plain function left the router weights out of the graph
    -- found by the M6 A42 participation monitor -- and the forward bits are identical either way).
    Batch-invariance comes from that global mm/addmm override: the fp32 gating GEMM is NOT cuBLAS row-invariant
    (measured 4.3e-5 row drift). Both sides, all four sites. NO fused twin is registered on this region and none
    can be: an O2-style kernel fuses the SELECTION, which schema 3 puts in moe.route_mechanics.

``moe.route_score:sigmoid_fp32_gemm``
    scores = sigmoid(logits.float()) over the fp32 gating GEMM's output. torch.sigmoid is bitwise
    prefix-invariant over T, so this half needs no fused twin and would gain nothing from one. subnormals:
    sigmoid saturates toward 0 for very negative logits, so a cold router hands subnormal scores to the
    mechanics' denominator.

``moe.shared_expert:eager``
    HF Qwen3_5 shared_expert (SwiGLU MLP) times sigmoid(shared_expert_gate(x)). The glu is megatron
    MLP.forward's chunk/silu/mul closure (chain_o12a_shared_glu); the gate multiply is `output *
    sigmoid(logits)` (moe.gate_scale). Elementwise apart from the mm-region GEMMs => batch/prefix invariant by
    construction.

``residual.add.attn:eager``
    `h_out = h_in + sublayer_out`, both bf16, one aten add (fp32 opmath, one bf16 round). Elementwise:
    batch/prefix invariant by construction. Bitwise-equal to Megatron's bias_dropout_add fused path at p=0 (same
    aten graph, R8), which is how the bridge-built oracle and the unified model agree at the seam.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..schema import Mlp
from .bindings import OpBinding, OpTable
from .moe.layer import ExpertOutputs
from .moe.routing import ROUTING_FUNCTIONS, RoutingResult
from .stack import temperature_divide

# ---- GEMM --------------------------------------------------------------------------------------------


def ref_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """y = x @ w.T with fp32 accumulation, rounded to x's dtype (the mm family's boundary)."""
    return (x.to(torch.float32) @ w.to(torch.float32).t()).to(x.dtype)


# ---- norms -------------------------------------------------------------------------------------------


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


def ref_rms_zero_centered(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """``rms(x) * (1 + w)``: HF Qwen3.5 RMSNorm form (weights stored as gamma - 1)."""
    return (_rms(x, eps) * (1.0 + w.to(torch.float32))).to(x.dtype)


def ref_rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return (_rms(x, eps) * w.to(torch.float32)).to(x.dtype)


def ref_qk_norm_zero_centered(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return ref_rms_zero_centered(x, w, eps)


def ref_gated_out_zero_centered(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """``rms(x) * (1 + w) * silu(z)`` per value head -> [T, hv*dv] in x's dtype."""
    y = _rms(x, eps) * (1.0 + w.to(torch.float32))
    y = y * F.silu(z.to(torch.float32))
    return y.to(x.dtype).reshape(x.shape[0], -1)


def ref_gated_out(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    y = _rms(x, eps) * w.to(torch.float32)
    y = y * F.silu(z.to(torch.float32))
    return y.to(x.dtype).reshape(x.shape[0], -1)


# ---- rope --------------------------------------------------------------------------------------------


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


# ---- attention ---------------------------------------------------------------------------------------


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


# ---- conv / gdn --------------------------------------------------------------------------------------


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


# ---- mlp / moe ---------------------------------------------------------------------------------------


def ref_silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return (F.silu(g.to(torch.float32)) * u.to(torch.float32)).to(g.dtype)


def ref_route_score(x: torch.Tensor, router_w: torch.Tensor) -> torch.Tensor:
    """The fp32 router GEMM: logits [T, E] (weight held fp32; bf16 activations upcast exactly)."""
    return x.to(torch.float32) @ router_w.to(torch.float32).t()


def ref_route_mechanics(scores: torch.Tensor, spec: Mlp, want_scores_full: bool = True, **kwargs) -> RoutingResult:
    return ROUTING_FUNCTIONS[spec.routing](scores, spec, want_scores_full=want_scores_full, **kwargs)


def ref_mla_core(q_nope, q_pe, c, k_pe, uk, uv, seq, scale):
    """Unabsorbed torch algebra reference, not the contracted absorbed forward."""
    heads = q_nope.shape[1]
    latent = c.unsqueeze(0).expand(heads, -1, -1)
    k_nope = torch.bmm(latent, uk.transpose(1, 2)).transpose(0, 1)
    values = torch.bmm(latent, uv.transpose(1, 2)).transpose(0, 1)
    q = torch.cat((q_nope, q_pe), dim=-1)
    k = torch.cat((k_nope, k_pe.unsqueeze(1).expand(-1, heads, -1)), dim=-1)
    return ref_attention_core(q, k, values, seq.cu_seqlens, seq.max_q, scale)


def ref_expert_mlp(x: torch.Tensor, routing: RoutingResult, gate_up: torch.Tensor, down: torch.Tensor) -> ExpertOutputs:
    """Per (token, slot): fc2(act(fc1(x)) * p) with bf16 GEMM boundaries, fp32 out (probs PRE-fc2)."""
    T, k = routing.indices.shape
    E, twoI, H = gate_up.shape
    I = twoI // 2  # noqa: E741
    rows = torch.zeros(T, k, H, dtype=torch.float32, device=x.device)
    for e in range(E):
        tok, slot = (routing.indices == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        xs = x[tok]
        gu = ref_mm(xs, gate_up[e])
        h = ref_silu_mul(gu[:, :I], gu[:, I:])
        h = (h.to(torch.float32) * routing.probs[tok, slot][:, None]).to(x.dtype)
        rows[tok, slot] = ref_mm(h, down[e]).to(torch.float32)
    return ExpertOutputs(rows=rows, layout="per_slot", routing=routing)


def ref_shared_expert(x, gate, up, down, expert_gate) -> torch.Tensor:
    h = ref_silu_mul(ref_mm(x, gate), ref_mm(x, up))
    y = ref_mm(h, down).to(torch.float32)
    if expert_gate is not None:
        g = torch.sigmoid(x.to(torch.float32) @ expert_gate.to(torch.float32).t())  # [T, 1]
        y = y * g
    return y


def ref_combine(routed: ExpertOutputs, shared: torch.Tensor | None) -> torch.Tensor:
    """fp32 k-order sum (slot order == descending-score order == the routing's fixed order), then
    the shared-expert add; NO rounding (the seam casts)."""
    if routed.layout == "combined":
        acc = routed.rows
    else:
        acc = routed.rows[:, 0, :].clone()
        for j in range(1, routed.rows.shape[1]):
            acc = acc + routed.rows[:, j, :]
    if shared is not None:
        acc = acc + shared.to(torch.float32)
    return acc


# ---- seam / stack ------------------------------------------------------------------------------------


def ref_residual_add(h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``h + y`` in the residual dtype: the sublayer output is cast to ``h.dtype`` at its boundary
    (``boundary_out_dtype``), then ONE bf16-rounded add. (A no-op cast when y is already bf16.)"""
    return h + y.to(h.dtype)


def ref_embed_lookup(ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.embedding(ids, w)


def ref_head(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return ref_mm(h, w)


def ref_log_softmax(logits_fp32: torch.Tensor, targets: torch.Tensor | None, temperature: float):
    lp = torch.log_softmax(temperature_divide(logits_fp32, temperature), dim=-1)
    if targets is None:
        return lp
    return lp.gather(-1, targets[:, None].long())[:, 0]


def ref_lm_head_slice(h):
    return h


def reference_table(*, gated_out_zero_centered: bool = True) -> OpTable:
    """Every v1 op id bound to its torch reference. ``gdn.core`` subsumes l2norm+gating like the
    production fused kernel so the module skips the same steps the eager host does."""
    gated = ref_gated_out_zero_centered if gated_out_zero_centered else ref_gated_out
    conv = "gated_rms_zero_centered" if gated_out_zero_centered else "gated_rms"
    e = {
        "mm": OpBinding(ref_mm, "ref.mm"),
        "norms.rms.pre_attn": OpBinding(
            ref_rms_zero_centered, "ref.rms_zero_centered", pins={"convention": "rms_zero_centered"}
        ),
        "norms.rms.pre_mlp": OpBinding(
            ref_rms_zero_centered, "ref.rms_zero_centered", pins={"convention": "rms_zero_centered"}
        ),
        "norms.rms.final": OpBinding(
            ref_rms_zero_centered, "ref.rms_zero_centered", pins={"convention": "rms_zero_centered"}
        ),
        "norms.qk": OpBinding(
            ref_qk_norm_zero_centered, "ref.qk_zero_centered", pins={"convention": "rms_zero_centered"}
        ),
        "norms.gated_out": OpBinding(gated, f"ref.{conv}", pins={"convention": conv}),
        "rope.apply": OpBinding(ref_rope_apply, "ref.rope"),
        "attention.core.gqa": OpBinding(ref_attention_core, "ref.attention"),
        "attention.core.mla": OpBinding(ref_mla_core, "ref.mla_unabsorbed"),
        "norms.mla": OpBinding(ref_rms, "ref.rms", pins={"convention": "rms"}),
        "attention.gate": OpBinding(ref_attention_gate, "ref.sigmoid_gate"),
        "conv.short": OpBinding(ref_conv_short, "ref.conv_silu"),
        "gdn.core": OpBinding(ref_gdn_core, "ref.gdn_recurrent", subsumes=("gdn.l2norm", "gdn.gating")),
        "mlp.act": OpBinding(ref_silu_mul, "ref.silu_mul"),
        "moe.route_score": OpBinding(ref_route_score, "ref.router_gemm_fp32"),
        "moe.route_mechanics": OpBinding(ref_route_mechanics, "ref.stable_topk_softmax"),
        "moe.expert_mlp": OpBinding(ref_expert_mlp, "ref.experts"),
        "moe.shared_expert": OpBinding(ref_shared_expert, "ref.shared"),
        "moe.combine": OpBinding(ref_combine, "ref.k_order_combine"),
        "residual.add.attn": OpBinding(ref_residual_add, "ref.add"),
        "residual.add.mlp": OpBinding(ref_residual_add, "ref.add"),
        "embed.lookup": OpBinding(ref_embed_lookup, "ref.embedding"),
        "logprobs.head": OpBinding(ref_head, "ref.head_bf16"),
        "logprobs.log_softmax": OpBinding(ref_log_softmax, "ref.log_softmax"),
        "logprobs.lm_head_slice": OpBinding(ref_lm_head_slice, "ref.identity"),
    }
    return OpTable(e)


__all__ = ["reference_table"] + [n for n in dir() if n.startswith("ref_")]
