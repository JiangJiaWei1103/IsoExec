"""Unified-host SM90 experts, including the compact grouped training VJP.

Both hosts execute the same CUDA forward. EP transports rows without adding;
ETP folds the local fixed-width leaves before the existing cross-rank tree.
Backward recomputes the CUDA forward intermediates and uses native grouped GEMMs.
The backward arithmetic is not part of the forward score-equality contract.
"""

import torch
from torch.autograd.function import once_differentiable

from . import ops

_COUNTS = {"forward": 0, "backward": 0}


def stats():
    return dict(_COUNTS)


class _Experts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, probs, gate_up, down, plan, leaves):
        h = ops.fc1_glu(x, gate_up, plan, probs)
        out = ops.fc2(h, down, plan, leaves=leaves)
        ctx.save_for_backward(x, probs, gate_up, down, h)
        ctx.plan = plan
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        x, probs, gate_up, down, h = ctx.saved_tensors
        plan = ctx.plan
        _COUNTS["backward"] += 1
        # Recompute the actual rounded operands, including CUDA's SiLU provider.
        inter = ops.fc1(x, gate_up, plan)
        unweighted = torch.empty_like(h)
        ops.extension().activation(inter, torch.ones_like(probs), unweighted)
        offsets = plan.offsets[1:].contiguous()
        mm = torch.ops.aten._grouped_mm.default
        dy = dout.to(x.dtype).contiguous()
        dw2 = mm(dy.t(), h, offsets)
        dh = mm(dy, down, offsets)
        dp = (dh.float() * unweighted.float()).sum(-1)
        # Respect the casts in the pointwise chain when propagating its VJP.
        product_grad = (dh.float() * probs[:, None]).to(x.dtype)
        g, u = inter.chunk(2, dim=-1)
        with torch.enable_grad():
            gr = g.detach().requires_grad_(True)
            ur = u.detach().requires_grad_(True)
            product = torch.nn.functional.silu(gr) * ur
            dg, du = torch.autograd.grad(product, (gr, ur), product_grad)
        di = torch.cat((dg, du), dim=-1)
        dx = mm(di, gate_up, offsets)
        dw1 = mm(di.t(), x, offsets)
        return dx, dp, dw1, dw2, None, None


def _compact_root(h, down, plan):
    """FC2's single rounded BF16 root, stored into the owner combine's wire buffer when it grants.

    The root IS the BF16 value the combine would otherwise copy into symmetric staging, so ``out=``
    removes a copy of identical bytes; ``owner_wire_sink`` returns None (the allocating path) whenever
    it cannot prove that, and P/H come from the plan, never from an assumed routing width.
    """
    from .moe_pik_combine_owner import owner_wire_sink

    return ops.fc2_compact_root(h, down, plan, out=owner_wire_sink(plan.rows, down.size(1), h.device))


def expert_mlp(x, routing, gate_up, down, *, n_leaves=8, compact_root=False):
    """Unified expert seam, with explicit lossless storage for one local leaf.

    Default callers receive FP32 roots. The ETP owner may opt into compact BF16
    roots because it widens before the cross-rank tree. Training retains FP32
    output and the existing VJP even when that storage option is requested.
    """
    from ..carriers import ExpertOutputs
    from .moe_fused_permute import compact_route_positions_topk, route_to_permuted_rows

    if not torch.is_grad_enabled() and ops._can_gather_fc1(x, gate_up, routing.indices, routing.probs):
        if routing.indices.numel() <= 256 and gate_up.size(0) <= 256:
            plan, indices, probs, combine_rows = ops.small_route_plan(
                routing.indices.contiguous(), routing.probs.contiguous(), gate_up.size(0)
            )
            emit_rows = None
        else:
            indices, _, counts, probs = compact_route_positions_topk(routing.indices, routing.probs, gate_up.size(0))
            plan = ops.make_plan_from_counts(counts, indices.numel())
            combine_rows = torch.empty_like(routing.indices, dtype=torch.int32)
            emit_rows = combine_rows
        h = ops._fc1_from_routes(x, gate_up, plan, indices, routing.indices, probs, emit_rows)
        if compact_root and n_leaves == 1 and x.dtype == torch.bfloat16:
            rows = _compact_root(h, down, plan)
        else:
            rows = ops.fc2(h, down, plan, leaves=n_leaves)
    else:
        permuted, probs, counts, indices, combine_rows = route_to_permuted_rows(x, routing, gate_up.shape[0])
        plan = ops.make_plan_from_counts(counts, permuted.shape[0])
        if torch.is_grad_enabled() and any(t.requires_grad for t in (permuted, probs, gate_up, down)):
            rows = _Experts.apply(permuted, probs, gate_up, down, plan, n_leaves)
        else:
            with torch.no_grad():
                h = ops.fc1_glu(permuted, gate_up, plan, probs)
                if compact_root and n_leaves == 1 and h.size(1) == 64 and h.dtype == torch.bfloat16:
                    rows = _compact_root(h, down, plan)
                else:
                    rows = ops.fc2(h, down, plan, leaves=n_leaves)
    _COUNTS["forward"] += 1
    return ExpertOutputs(rows, "permuted", routing, extra=indices, combine_rows=combine_rows)


# A consumer must opt in; this is never inferred from a tensor's dtype.
expert_mlp.supports_compact_root = True


#: The registered impl id (``ops/moe/moe_sm90/spec.py``) and the pins it declares.
IMPL = "cuda_wgmma_v1"

#: The value of the ``act`` input this package's expert region states. ``moe.expert_mlp`` declares
#: ``act`` as a caller-supplied input, but its VALUE names the activation the fused fc1 epilogue
#: runs -- ``csrc/chunk_fc1.cuh`` and its siblings spell ``x / (1 + expf(-x))`` inline -- which no
#: caller can know without naming this kernel. So the kernel names it, once, here: :func:`bind`
#: pins it on the table entry and ``ops/moe/resolve.py`` states it on the resolution, and the two
#: paths cannot report different activations for one selected package.
ACT = "cuda_silu_mul_v1"


# =================================================================================================
# The engine's three recipes for stages this package fuses.
# =================================================================================================
#
# An engine holds no gradients and its mixture runs the whole batch at ETP=TP, which is what these
# three are functions of; each is the family's own eager stage with a forward-only kernel in front
# of it and that same stage as the fallback, so a declined shape runs the thing the twin claim is
# about. ``ops/moe/resolve.py`` selects them at ``side="engine"`` and reads the one impl id that
# moves off :data:`ENGINE_MECHANICS_IMPL` below, for the reason the resolver tier is built on: an id
# written down beside a callable can drift from it, and one read off the selected package cannot.
#
# They are stated HERE, beside ``IMPL`` and ``ACT``, because this module is already what a resolver
# asks a selected package about itself. The kernels stay in their own modules; these three lines are
# the package saying which of them serve which op id.

#: ``moe.route_mechanics`` on the engine. The ONE id that changes: ``ops/moe/moe_sm90/spec.py``
#: declares it in twin class ``moe.route.sorted_topk`` with ``deterministic_sorted_topk``, and
#: ``core/registry.TWIN_PROOFS`` names the battery that proves the pair.
ENGINE_MECHANICS_IMPL = "fused_o2"


def engine_route_mechanics(eager_fn):
    """The fused O2 router (top-k + softmax + dense scatter), declining to ``eager_fn``."""
    from .moe_router_o2_kernel import engine_route_mechanics_o2

    return engine_route_mechanics_o2(eager_fn)


def engine_combine(eager_fn):
    """The owner combine: the same fixed tree and the same k-order fp32 fold, run for each token by
    the rank that owns it. Exposes ``owner_group``, which is what tells the mixture to defer both
    fc2 cross-rank trees to it. Impl id unchanged (``pik_leaf_tree``)."""
    from .moe_pik_combine_owner import engine_combine_owner

    return engine_combine_owner(eager_fn)


def engine_shared_expert(eager_fn):
    """The shared expert that can hand its fc2 tree to :func:`engine_combine`, with the one-launch
    glu admitted per width. Impl id unchanged (``eager``)."""
    from .moe_preamble_o12 import engine_shared_expert_owner

    return engine_shared_expert_owner(eager_fn)


def bind(entries: dict, cfg) -> None:
    """Bind ``moe.expert_mlp`` on a host table IN PLACE (call through ``ops/_dispatch``).

    A dense model has no expert region to bind.

    THE TREE PATH IS ``ops/moe/resolve.py``, which states ``ACT`` on the resolution the same way this pins it. This retagger and that resolver make ONE statement about
    the same selected package, which is why both read the impl id from the module constant above:
    they cannot name different kernels for one op without that constant changing under both.
    ``bind`` is the host-``OpTable`` path only; a placed ``isoexec.nn`` tree never reaches it.
    """
    from ....core.bindings import OpBinding

    incumbent = entries.get("moe.expert_mlp")
    if incumbent is None or not any(m.is_moe for _, m in cfg.layers):
        return
    # `leaves` is the ETP=1 fc2 leaf count the contract pins on this entry; shard() divides it later.
    leaves = int((incumbent.pins or {}).get("leaves", 8))
    entries["moe.expert_mlp"] = OpBinding(
        expert_mlp, IMPL, pins={"leaves": leaves, "leaf_dtype": "bf16", "act": ACT}
    )
