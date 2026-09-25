"""Which mixture kernel serves a ``moe.*`` op id on the live arch.

Five op ids, one of them with a kernel package behind it and four with the trainer's own arithmetic.

``routing`` IS THE ONE FACT, and it selects ``moe.route_mechanics`` and nothing else. Sorted top-k
with a softmax renormalization and sigmoid scores with a no-aux expert bias and group top-k are
DIFFERENT SELECTION FUNCTIONS, not two implementations of one -- ``ops/moe/moe_sm90/spec.py`` gives
the first a twin class it shares with the fused O2 router and the second a class of its own -- so a
routing nothing implements refuses by name rather than selecting the one that happens to be there.
The score GEMM does not branch on it: the trainer runs the fp32 gating GEMM through the installed
``aten::mm`` override at every routing, which is what keeps the router weights in the autograd
graph, and the sigmoid is inside the mechanics.

``act`` IS THE KERNEL'S, NOT THE CALLER'S. ``moe.expert_mlp`` declares ``act`` as a caller-supplied
input and its value names the activation the fused fc1 epilogue runs, which no caller can know
without naming the kernel. So it is read off ``moe_sm90/integration.ACT`` -- the same constant
``bind`` pins on the table entry -- and carried on :attr:`OpResolution.inputs`, where
``nn/_resolve`` folds it into the record. The leaf plan beside it is genuinely the caller's: it is
the ``Placement``'s, and the component supplies it.

``moe.shared_expert`` resolves to the callable with its three seams still at their TP=1 defaults.
That is deliberate: a seam is a function of a ``Placement``, so ``nn/moe.py`` hands over the
placement's own collectives through ``_seams.bind_seam`` afterwards, which is the same substitution
``runtimes/parallel.py`` performs on the table entry.
"""

from __future__ import annotations

from typing import Any

from .._resolve import integration, kernel_package, provider_of, refuse, resolution

#: The router mechanics this family implements, as ``routing -> (impl id, where the callable is)``.
#: ``softmax_renorm``'s callable is the trainer's own; ``sigmoid_noaux_bias_select``'s is the shared
#: routing function ``ops/moe/routing.py`` states and both hosts bind by the same name.
MECHANICS: dict[str, str] = {
    "softmax_renorm": "deterministic_sorted_topk",
    "sigmoid_noaux_bias_select": "sigmoid_noaux_bias_select",
}

#: The impl ids of the four stages with no arch seam of their own.
SCORE_IMPL = "deterministic_fp32_gemm"
COMBINE_IMPL = "pik_leaf_tree"
SHARED_IMPL = "eager"


def resolve(op: str, *, site: str, routing: str | None = None, **unused: Any):
    """The mixture kernel serving ``op`` on the live arch."""
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=("routing",),
                     why="the mixture selects on the router mechanics and on nothing else.")

    if op == "moe.route_score":
        from .eager import route_score_fp32

        return resolution(op, SCORE_IMPL, route_score_fp32, provider="ops.moe", site=site)

    if op == "moe.route_mechanics":
        impl = MECHANICS.get(routing)
        if impl is None:
            raise refuse(op, site=site, asked={"routing": routing}, on_offer=tuple(MECHANICS),
                         why="two routings are two selection functions, so neither substitutes for the other.")
        if routing == "sigmoid_noaux_bias_select":
            from .routing import sigmoid_noaux_bias_select

            return resolution(op, impl, sigmoid_noaux_bias_select, provider="ops.moe", site=site)
        from .eager import route_mechanics_megatron

        return resolution(op, impl, route_mechanics_megatron, provider="ops.moe", site=site)

    if op == "moe.expert_mlp":
        package = kernel_package("moe", op=op, site=site)
        integ = integration(package)
        return resolution(
            op, integ.IMPL, integ.expert_mlp, provider=provider_of(package), site=site,
            # The one declared input whose VALUE is the kernel's; see the module docstring.
            inputs={"act": integ.ACT},
        )

    if op == "moe.combine":
        from .eager import combine_fixed_order

        return resolution(op, COMBINE_IMPL, combine_fixed_order, provider="ops.moe", site=site)

    if op == "moe.shared_expert":
        from .eager import shared_expert_megatron

        return resolution(op, SHARED_IMPL, shared_expert_megatron, provider="ops.moe", site=site)

    raise refuse(op, site=site, asked={},
                 on_offer=("moe.route_score", "moe.route_mechanics", "moe.expert_mlp", "moe.combine",
                           "moe.shared_expert"),
                 why="the moe family states these op ids and no others.")


__all__ = ["COMBINE_IMPL", "MECHANICS", "SCORE_IMPL", "SHARED_IMPL", "resolve"]
