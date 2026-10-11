"""SM100 bindings retain the native recipes' identities and component carrier types."""

from isoexec.ops._resolve import refuse, resolution


def forward_only(fn):
    def call(*args, **kw):
        import torch
        if torch.is_grad_enabled() and any(isinstance(t, torch.Tensor) and t.requires_grad for t in (*args, *kw.values())):
            raise ValueError("SM100 BF16 MoE is forward-only; no grouped-GEMM backward is provided")
        return fn(*args, **kw)
    return call


def mechanics(routing):
    def call(logits, spec, want_scores_full=True, *, expert_bias=None):
        import torch
        if torch.is_grad_enabled() and any(isinstance(t, torch.Tensor) and t.requires_grad
                                            for t in (logits, expert_bias)):
            raise ValueError("SM100 routing is forward-only")
        from isoexec.ops.moe.carriers import RoutingResult
        from isoexec.ops.moe.moe_sm100.ops import route_mechanics
        if want_scores_full:
            raise ValueError("SM100 routing does not expose full auxiliary scores")
        if routing == "sigmoid_noaux_bias_select" and expert_bias is None:
            raise ValueError("sigmoid routing requires expert_bias")
        idx, probs = route_mechanics(logits, spec.top_k, expert_bias=expert_bias,
                                     routed_scale=spec.routed_scale if expert_bias is not None else 1.0)
        return RoutingResult(idx, probs, None)
    return call


def combine(routed, shared):
    import torch

    if torch.is_grad_enabled() and routed.rows.requires_grad:
        raise ValueError("SM100 combine is forward-only")
    from isoexec.ops.moe.moe_sm100.ops import extension
    if routed.layout != "permuted" or routed.combine_rows is None:
        raise ValueError("SM100 combine requires permuted expert rows and canonical combine_rows")
    out = torch.empty((routed.combine_rows.shape[0], routed.rows.shape[1]), dtype=torch.float32,
                      device=routed.rows.device)
    extension().combine(routed.rows, routed.combine_rows, out)
    return out if shared is None else out + shared


def resolve_sm100(op, *, site, routing, side):
    from isoexec.ops.moe.moe_sm100 import integration, ops
    provider = "ops.moe.moe_sm100"
    if op == "moe.expert_mlp":
        return resolution(op, integration.IMPL, integration.expert_mlp, provider=provider, site=site,
                          inputs={"act": integration.ACT})
    if op == "moe.route_score":
        return resolution(op, "sm100_fp32_chain_v1", forward_only(ops.route_score), provider=provider, site=site)
    if op == "moe.route_mechanics":
        impl = {"softmax_renorm": "sm100_fused_topk_v1",
                "sigmoid_noaux_bias_select": "sm100_sigmoid_noaux_bias_select_v1"}.get(routing)
        if impl is not None:
            return resolution(op, impl, mechanics(routing), provider=provider, site=site)
    if op == "moe.combine":
        return resolution(op, "sm100_gather_korder_v1", combine, provider=provider, site=site)
    if op == "moe.shared_expert":
        # This native recipe is local-only; callers needing TP/SP must bind a qualified seam.
        return resolution(op, "sm100_eager_v1", forward_only(ops.shared_expert), provider=provider, site=site)
    raise refuse(op, site=site, asked={"routing": routing, "side": side}, on_offer=())
