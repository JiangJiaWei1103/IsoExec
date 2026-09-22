"""``MoE``: the top-k mixture of experts as one module with a written-out forward (design 00
section 2.2).

For ``x [T, H]`` it computes::

    scores  = route_score(x, router_w)                          # fp32 [T, E]
    routing = route_select(scores, spec, want)                  # top-k, renorm, int32 indices
    routed  = expert_mlp(x, routing, gate_up, down)             # ExpertOutputs (fp32 rows)
    shared  = shared_expert(x, s.gate, s.up, s.down, s.expert_gate)   # spec.shared_intermediate > 0
    out     = combine(routed, shared)                           # fp32 [T, H]; the seam rounds to bf16

Bound-op contracts (see ``bindings.py``):
  moe.route_score(x, router_weight_fp32) -> scores fp32 [T,E]           (the fp32 router GEMM)
  moe.route_mechanics(scores, mlp_row, want_scores_full) -> RoutingResult  (top-k, renorm, index build)
  moe.expert_mlp(x, routing, gate_up[E,2I,H], down[E,H,I]) -> ExpertOutputs
  moe.shared_expert(x, gate, up, down, expert_gate | None) -> Tensor [T,H]
  moe.combine(expert_outputs, shared | None) -> fp32 [T,H]              (k-order fp32 sum; no round)

``want = aux is not None``: with a dict the router's full softmax table is written to
``aux["<ns>.mlp.router.scores_full"]`` (trainer-only output collection, never a numerics fork);
engines pass ``None`` and the table is never materialized. ``expert_mlp`` / ``combine`` are plain
attributes ``shard()`` re-resolves when the placement wires EP or ETP into them.

With SP and EP>1, ``expert_mlp`` returns ``combined_local``: the already-folded rows of this
rank's equal token slice. The shared expert still computes the full stream; scatter it before
the pointwise fp32 join. This avoids restoring the routed stream only to scatter it again, and
the shared scatter's gather adjoint supplies the same complete shared gradient as before.

At an OWNER placement (the engine at TP>1, ``runtimes/parallel.py::sharded_op_table``) the two fc2
cross-rank trees are deferred to ``moe.combine`` and executed there per owned token: ``expert_mlp``
hands back ``layout="permuted_partial"`` rows with the tree as ``ExpertOutputs.reduce``, and
``shared_expert`` hands back a ``SharedExpertPartial``. The combine then returns the residual seam's
bf16 -- the same bits the fp32 answer rounds to, so the seam's ``.to(h.dtype)`` is the identity.

Expert weights are bind-time PHYSICAL views of the logical per-expert tensors, derived from the live
parameters per forward (A16/A41): ``gate_up[e] = cat(gate_e, up_e)`` and ``down[e] = down_e``. The
exact derivation is ``torch.stack``, which COPIES the whole expert weight set on every forward.
``expert_views`` is the hook that makes it free: ``ops/moe/moe_sm90/packed_experts.attach(model)`` installs a
closure that returns the two packed buffers when every expert parameter's storage is a slice of
them, and ``None`` the moment that cannot be verified. A model with no hook installed stacks -- the
same bits, more launches.

The hook is set from the OUTSIDE rather than imported here because the packer belongs beside the
kernels that consume its buffers, and ``common/`` may not import ``ops/`` (lint L2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn

from ...schema import Mlp as MlpSpec
from ...schema import ModelConfig, SequenceContext
from ..bindings import OpTable, identity, require
from ..vocabulary import moe_vocabulary, torch_dtype
from .routing import RoutingResult


@dataclass(eq=False)
class ExpertOutputs:
    """What ``moe.expert_mlp`` hands to ``moe.combine``. ``rows`` is fp32; ``layout`` says how:
    ``"per_slot"`` -> [T, k, H] in routing order (row t, slot j = token t's j-th selected expert),
    ``"combined"`` -> [T, H] already k-summed by a fused kernel (combine then only adds shared),
    ``"combined_local"`` -> [T/TP, H] already k-summed for this SP rank's equal token slice;
    the EP combine accepts a matching shared slice, while routing retains the full token stream,
    ``"permuted"`` -> [T*k, H] expert-order rows (the production layouts of both hosts),
    ``"permuted_partial"`` -> ``"permuted"`` rows that are still THIS RANK's fc2 leaf-subtree partial:
    the ETP cross-rank tree has been deferred to the combine, and ``reduce(rows)`` is that tree exactly
    as ``runtimes/parallel.make_expert_reduce`` would have run it in place (pik's fixed balanced tree,
    fp32 root). Only an owner-capable combine accepts it; every other combine refuses the layout."""

    rows: torch.Tensor
    layout: str
    routing: RoutingResult
    extra: Any = None  # kernel-private (e.g. a permutation) -- opaque to the model
    reduce: Callable[[torch.Tensor], torch.Tensor] | None = None  # the deferred tree, iff layout == "permuted_partial"
    combine_rows: torch.Tensor | None = None  # explicit inverse permutation, [T,k] int32


@dataclass(eq=False)
class SharedExpertPartial:
    """``moe.shared_expert``'s output when the placement defers its fc2 K-reduction to ``moe.combine``.

    Every GEMM of the eager region has run -- fc1 over the packed ``[gate|up]`` view, the glu epilogue,
    fc2's leaf-subtree GEMM over this rank's K-shard (pik's ``ti_gemm``, the same leaves the eager
    ``row_parallel`` seam folds), and the sigmoid gate -- and only the cross-rank tree is left.
    ``finish(partial)`` IS that tree as ``pik.linear.row_parallel_linear`` runs it after its GEMM
    (``tree_all_reduce`` + the bf16 root round + the ``out_dtype`` cast), so ``eager()`` reproduces the
    eager region's ``[T,H]`` answer bit for bit and is what the owner combine's admission compares
    against. ``partial`` is in the WIRE dtype: a bf16 leaf when this rank owns exactly one leaf
    (TP == G), else an fp32 internal node -- ``row_parallel_linear``'s own rule."""

    partial: torch.Tensor  # [T, H]
    gate: torch.Tensor | None  # [T, 1] bf16 = torch.sigmoid(F.linear(x, expert_gate)), already rounded; None if ungated
    finish: Callable[[torch.Tensor], torch.Tensor]

    def eager(self) -> torch.Tensor:
        y = self.finish(self.partial)
        return y * self.gate if self.gate is not None else y


class _Expert(nn.Module):
    def __init__(self, inter: int, hidden: int, device: torch.device | str) -> None:
        super().__init__()
        self.gate = nn.Parameter(torch.empty(inter, hidden, dtype=torch.bfloat16, device=device))
        self.up = nn.Parameter(torch.empty(inter, hidden, dtype=torch.bfloat16, device=device))
        self.down = nn.Parameter(torch.empty(hidden, inter, dtype=torch.bfloat16, device=device))


class _Shared(nn.Module):
    def __init__(self, inter: int, hidden: int, gated: bool, device: torch.device | str) -> None:
        super().__init__()
        self.gate = nn.Parameter(torch.empty(inter, hidden, dtype=torch.bfloat16, device=device))
        self.up = nn.Parameter(torch.empty(inter, hidden, dtype=torch.bfloat16, device=device))
        self.down = nn.Parameter(torch.empty(hidden, inter, dtype=torch.bfloat16, device=device))
        self.expert_gate = nn.Parameter(torch.empty(1, hidden, dtype=torch.bfloat16, device=device)) if gated else None


class _Router(nn.Module):
    def __init__(self, num_experts: int, hidden: int, dtype: torch.dtype, device: torch.device | str) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_experts, hidden, dtype=dtype, device=device))


class MoE(nn.Module):
    """Parameters ``router.weight``, ``experts.{e}.{gate,up,down}``, ``shared.{gate,up,down,expert_gate}``
    under ``<ns>.mlp.``, allocated on ``device`` at full logical shape."""

    def __init__(self, cfg: ModelConfig, spec: MlpSpec, ns: str, table: OpTable, device: torch.device | str) -> None:
        super().__init__()
        self.spec, self.ns = spec, ns
        hidden = cfg.hidden
        vocab = {t.name: t for t in moe_vocabulary(ns, spec, hidden)}
        self.router = _Router(spec.num_experts, hidden, torch_dtype(vocab[f"{ns}.mlp.router.weight"].dtype), device)
        if spec.routing == "sigmoid_noaux_bias_select":
            self.router.register_parameter("expert_bias", nn.Parameter(
                torch.zeros(spec.num_experts, dtype=torch.float32, device=device), requires_grad=False))
        self.experts = nn.ModuleList(_Expert(spec.intermediate_size, hidden, device) for _ in range(spec.num_experts))
        self.shared = _Shared(spec.shared_intermediate, hidden, spec.shared_expert_gate, device) if spec.shared_intermediate else None
        # The CONTIGUOUS global expert range [lo, hi) this rank holds, or None for "all of them".
        # Layout-free by default (R1); ``runtimes/parallel.py::shard()`` sets it at EP>1, where the
        # experts outside the range are held at zero extent.
        self.ep_range: tuple[int, int] | None = None
        #: The free-alias hook. ``None`` until a build path calls ``ops/moe/moe_sm90/packed_experts.attach``;
        #: it returns ``(gate_up, down)`` or ``None``, and ``None`` means "stack".
        self.expert_views: Callable[[], tuple[torch.Tensor, torch.Tensor] | None] | None = None
        # geometry-free but PLACEMENT-bearing seams: ``shard_meta`` assigns them, never ``bind()``
        self.sp_gather = identity
        self.sp_scatter = identity
        self.bind(table)

    def bind(self, table: OpTable) -> None:
        """Resolve every op this module calls from ``table`` (construction, and again after ``shard()``
        wires the placement's EP / ETP twins into ``expert_mlp`` and ``combine``)."""
        site = f"{self.ns}.mlp"
        self.ops = table
        self.route_score = require(table, "moe.route_score", f"{site}.score")
        self.route_select = require(table, "moe.route_mechanics", f"{site}.mechanics")
        self.expert_mlp = require(table, "moe.expert_mlp", f"{site}.experts")
        self.shared_expert = require(table, "moe.shared_expert", f"{site}.shared") if self.shared is not None else None
        self.combine = require(table, "moe.combine", f"{site}.combine")

    def held_experts(self) -> list[nn.Module]:
        """The expert modules THIS rank owns, in ascending global-expert-id order.

        Every registered expert, because ``shard_meta`` UNREGISTERS the ones this rank does not own
        (``runtimes/parallel._prune_unheld_experts``) rather than holding them at zero extent. The
        module keys stay the global ids, so the ``ep_range`` this layer carries is still the
        contiguous ``[lo, hi)`` the combine order is defined over -- it just no longer has to be
        applied here to find the held set."""
        return list(self.experts)

    # -- bind-time physical views ------------------------------------------------------------------
    #
    # ``gate_up[e] = cat(gate_e, up_e)`` [E,2I,H] and ``down[e] = down_e`` [E,H,I], from the LIVE
    # parameters (A41). ``torch.stack`` is the exact derivation and copies the whole expert weight set
    # on every forward -- 2E+2 launches and a full re-materialization per layer per forward.
    # ``expert_views`` is the installed alias: it returns the packed buffers when the aliasing holds
    # and ``None`` the moment it cannot be verified, so a stale read is unreachable.

    def expert_weight_views(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(gate_up[E,2I,H], down[E,H,I])`` over the held experts. One call, one alias check."""
        packed = self.expert_views() if self.expert_views is not None else None
        if packed is not None:
            return packed
        held = self.held_experts()
        return (
            torch.stack([torch.cat([e.gate, e.up], dim=0) for e in held], dim=0),
            torch.stack([e.down for e in held], dim=0),
        )

    def gate_up_view(self) -> torch.Tensor:
        return self.expert_weight_views()[0]

    def down_view(self) -> torch.Tensor:
        return self.expert_weight_views()[1]

    def forward(
        self, x: torch.Tensor, seq: SequenceContext, aux: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        # Sequence parallelism: a MoE block runs on the GATHERED replicated stream (its router and
        # shared-expert gate are replicated-weight consumers and its expert wires sum internally, so
        # every dx it produces is already complete), then hands back this rank's chunk. Both seams
        # are ``identity`` unless ``shard_meta`` installed them for an SP placement.
        x = self.sp_gather(x)
        scores = self.route_score(x, self.router.weight)
        want = aux is not None
        if self.spec.routing == "sigmoid_noaux_bias_select":
            routing = self.route_select(scores, self.spec, want, expert_bias=self.router.expert_bias)
        else:
            routing = self.route_select(scores, self.spec, want)
        if want and routing.scores_full is not None:
            name = f"{self.ns}.mlp.router.scores_full"
            if name in aux:
                raise KeyError(f"aux entry {name!r} added twice in one forward")
            aux[name] = routing.scores_full
        gate_up, down = self.expert_weight_views()
        routed = self.expert_mlp(x, routing, gate_up, down)
        shared = None
        if self.shared_expert is not None:
            s = self.shared
            shared = self.shared_expert(x, s.gate, s.up, s.down, s.expert_gate)
        if routed.layout == "combined_local":
            if shared is not None and not isinstance(shared, torch.Tensor):
                raise TypeError("combined_local needs a full shared Tensor or None")
            local_shared = None if shared is None else self.sp_scatter(shared)
            combined = self.combine(routed, local_shared)
            # The old outer scatter returned fresh storage. Preserve that ownership when the
            # combine is an identity, including autograd outputs used by in-place residual joins.
            return combined.clone() if shared is None else combined
        return self.sp_scatter(self.combine(routed, shared))

    def describe(self) -> dict[str, str]:
        """``{op id: impl id}`` of the ops this module resolved (report material)."""
        ops = ["moe.route_score", "moe.route_mechanics", "moe.expert_mlp", "moe.combine"]
        if self.shared is not None:
            ops.insert(3, "moe.shared_expert")
        return {op: self.ops[op].impl_id for op in ops}


__all__ = ["ExpertOutputs", "SharedExpertPartial", "MoE"]
