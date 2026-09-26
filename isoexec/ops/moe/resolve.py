"""Which mixture kernel serves a ``moe.*`` op id on the live arch.

Five op ids, one of them with a kernel package behind it and four with the trainer's own arithmetic.

``routing`` IS ONE OF TWO FACTS, and it selects ``moe.route_mechanics`` and nothing else. Sorted
top-k with a softmax renormalization and sigmoid scores with a no-aux expert bias and group top-k
are DIFFERENT SELECTION FUNCTIONS, not two implementations of one -- ``ops/moe/moe_sm90/spec.py``
gives the first a twin class it shares with the fused O2 router and the second a class of its own --
so a routing nothing implements refuses by name rather than selecting the one that happens to be
there. The score GEMM does not branch on it: the trainer runs the fp32 gating GEMM through the
installed ``aten::mm`` override at every routing, which is what keeps the router weights in the
autograd graph, and the sigmoid is inside the mechanics.

``side`` IS THE OTHER, and it selects three of the five
=======================================================

An engine holds no gradients and runs the whole batch with every expert's K-shard on every rank
(``etp = tp``, ``ep = 1``); a trainer holds gradients and splits the experts themselves. That is not
a preference between two implementations of one function, it is the domain three of this package's
kernels are written for: each is FORWARD-ONLY, and each is the eager stage it replaces with a
fused kernel in front of it and that same stage as the fallback. So the side selects, the same way
``nn/attention.py`` and ``nn/gdn.py`` already branch on it for the cache-aware cores, and the
component hands it over as a fact rather than this module reading a flag.

Two of the three keep the impl id the eager stage resolved -- ``moe.combine:pik_leaf_tree`` and
``moe.shared_expert:eager`` -- because the FUNCTION is unchanged: the same fixed leaf tree, the same
ascending-global-expert fp32 fold, the same single round, executed for each token by the rank that
owns it instead of by every rank. What moved is the executing rank and the transport, and the owner
kernel proves it moved nothing else on every live geometry before it serves one
(``moe_pik_combine_owner._engine_owner_dispatch``: an int16 compare against the very composition it
replaces, agreed across the group, falling back to that composition on any dissent).

``moe.route_mechanics`` is the one whose IMPL ID moves, from ``deterministic_sorted_topk`` to
``fused_o2``. The execution digest does not move with it, and that is the twin class doing exactly
the job it exists for: ``checks/execution.twin_class_of`` folds both members to
``moe.route.sorted_topk`` and neither declares an input, so a trainer running the standalone stage
and an engine running the fused one hash EQUAL at this op. What licenses that is not the declaration
but the battery behind it -- ``core/registry.TWIN_PROOFS`` names
``moe_sm90/tests/moe_router_fused_o2_gpu.py``, and a class with no runnable battery would be a
string claiming an equality nothing measured.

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

#: The side whose forward-only recipes this package also ships. Spelled once; ``schema/run.SIDES``
#: is the vocabulary and ``nn/moe.py`` reads the value off the ``Placement``.
ENGINE = "engine"

#: The routing whose selection function the fused O2 router does not implement. The sigmoid/no-aux
#: family is a class of its own in ``moe_sm90/spec.py``, so there is no twin to fall back to and no
#: claim to make: the engine runs the same shared routing function the trainer does.
_NO_FUSED_ROUTER = "sigmoid_noaux_bias_select"


def resolve(op: str, *, site: str, routing: str | None = None, side: str | None = None, **unused: Any):
    """The mixture kernel serving ``op`` on the live arch, for this ``routing`` and this ``side``."""
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=("routing", "side"),
                     why="the mixture selects on the router mechanics and on the side, and on nothing else.")
    engine = side == ENGINE

    if op == "moe.route_score":
        from .eager import route_score_fp32

        return resolution(op, SCORE_IMPL, route_score_fp32, provider="ops.moe", site=site)

    if op == "moe.route_mechanics":
        impl = MECHANICS.get(routing)
        if impl is None:
            raise refuse(op, site=site, asked={"routing": routing}, on_offer=tuple(MECHANICS),
                         why="two routings are two selection functions, so neither substitutes for the other.")
        if routing == _NO_FUSED_ROUTER:
            from .routing import sigmoid_noaux_bias_select

            return resolution(op, impl, sigmoid_noaux_bias_select, provider="ops.moe", site=site)
        from .eager import route_mechanics_megatron

        if engine:
            package = kernel_package("moe", op=op, site=site)
            integ = integration(package)
            return resolution(
                op, integ.ENGINE_MECHANICS_IMPL, integ.engine_route_mechanics(route_mechanics_megatron),
                provider=provider_of(package), site=site,
            )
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

        if engine:
            package = kernel_package("moe", op=op, site=site)
            integ = integration(package)
            # The id is the eager stage's, because the function is: see the module docstring.
            return resolution(
                op, COMBINE_IMPL, integ.engine_combine(combine_fixed_order),
                provider=provider_of(package), site=site,
            )
        return resolution(op, COMBINE_IMPL, combine_fixed_order, provider="ops.moe", site=site)

    if op == "moe.shared_expert":
        from .eager import shared_expert_megatron

        if engine:
            package = kernel_package("moe", op=op, site=site)
            integ = integration(package)
            return resolution(
                op, SHARED_IMPL, integ.engine_shared_expert(shared_expert_megatron),
                provider=provider_of(package), site=site,
            )
        return resolution(op, SHARED_IMPL, shared_expert_megatron, provider="ops.moe", site=site)

    raise refuse(op, site=site, asked={},
                 on_offer=("moe.route_score", "moe.route_mechanics", "moe.expert_mlp", "moe.combine",
                           "moe.shared_expert"),
                 why="the moe family states these op ids and no others.")


__all__ = ["COMBINE_IMPL", "ENGINE", "MECHANICS", "SCORE_IMPL", "SHARED_IMPL", "resolve"]
