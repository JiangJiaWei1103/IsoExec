"""The OpTable: op id -> bound callable, resolved once at construction (design 01 section 2.1/5.2).

An ``OpBinding`` is one callable for one region id, with its impl id, its machine-assertable pins
and -- for fused kernels -- the tuple of neighbouring region ids whose stages it SUBSUMES (A35 /
``subsumes``: the fused GDN core owns ``gdn.l2norm``, ``gdn.gating`` and -- on the engines --
``conv.short``; the module then skips the step it does not own and the census still counts the
site).

Stage-function contracts (what the executor passes to each op id; the host must bind callables with
these signatures -- ``reference.py`` is the torch-only model of every one):

  mm(x[T,K], w[N,K]) -> [T,N]                              column / replicated projection sites
  collectives.row_parallel(x[T,K], w[N,K]) -> [T,N]        ROW-parallel sites (o_proj, fc2, shared
                                                           fc2): the contracted K-reduction (leaf
                                                           tree) that shard() installs; the TP=1
                                                           host binds the same callable
  norms.rms.{pre_attn,pre_mlp,final}(x[T,H], w[H], eps) -> [T,H]
  norms.qk(x[T,heads,d], w[d], eps) -> [T,heads,d]
  norms.gated_out(x[T,hv,dv], z[T,hv,dv], w[dv], eps) -> [T, hv*dv]
  rope.apply(q[T,hq,d], k[T,hk,d], freqs[T,r], *, style, rotary_dim, seq) -> (q, k)  r = rotary_dim//2;
           freqs are the fp32 angles ``common/rope.py`` resolves off the row, computed ONCE per
           forward and handed to every row as the same object (``seq.rope_freqs``); cos/sin rounding
           is the binding's schedule. ``seq`` is the forward's SequenceContext: an impl that derives
           a second per-forward table from freqs (the fused kernel's bshd cos/sin) parks it on
           ``seq.rope_cos_sin`` instead of memoizing it somewhere invisible. Impls that do not,
           ignore it; it defaults to None so a direct caller need not pass one.
  attention.core.gqa(q, k, v, cu_seqlens[R+1], max_seqlen: int, scale: float) -> o[T,hq,dv]
  attention.gate(o[T,hq,dv], gate[T,hq,dv]) -> o
  conv.short(x[T,C], w[C,1,K], cu_seqlens) -> [T,C]         causal depthwise conv + silu (thd)
  gdn.core(q[T,hk,dk], k[T,hk,dk], v[T,hv,dv], alpha[T,hv], beta[T,hv], A_log[hv], dt_bias[hv],
           cu_seqlens, chunk_size) -> o[T,hv,dv]
  mlp.act(gate[T,I], up[T,I]) -> [T,I]                     silu_mul reference function (A37)
  moe.route_score(x[T,H], router_w) -> scores[T,E] fp32     (the fp32 router GEMM; for softmax_renorm
           the score IS the logit -- the softmax happens over the selected set in mechanics)
  moe.route_mechanics(scores[T,E], spec: Mlp, want_scores_full: bool) -> RoutingResult
           (top-k select + renorm + the integer index build; scores_full only when asked)
  moe.expert_mlp(x[T,H], routing, gate_up[E,2I,H], down[E,H,I]) -> ExpertOutputs (per-slot fp32,
           probs applied PRE-fc2; SP+EP may return combined_local [T/TP,H] owner-folded rows)
  moe.shared_expert(x[T,H], gate[I,H], up[I,H], down[H,I], expert_gate[1,H] | None) -> [T,H]
  moe.combine(expert_outputs, shared[T,H] | None) -> [T,H] fp32   (k-order fp32 sum, NO round: the
           bf16 round is the residual seam's boundary cast. At an owner placement -- the engine at
           TP>1 -- the two fc2 cross-rank trees are deferred INTO this region (common/moe/layer.py:
           ``permuted_partial`` / ``SharedExpertPartial``) and it returns the seam's bf16, the bits
           that fp32 answer rounds to, so the seam's cast is the identity. For combined_local,
           shared and output have [T/TP,H] and the join remains fp32 before the residual cast)
  residual.add.{attn,mlp}(h[T,H], y[T,H]) -> h'[T,H] in h.dtype (one bf16 round)
  embed.lookup(ids[T], w[V,H]) -> [T,H]
  logprobs.head(h[T,H], w[V,H]) -> logits[T,V]              dtype = the head binding's declared out
  logprobs.log_softmax(logits[T,V] fp32, targets[T] | None, temperature) -> per-token logprobs
  logprobs.lm_head_slice(h[T,H]) -> h                       identity on both sides; the region id
           names WHICH rows the caller selected, not a selection this op performs
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from ..schema import REGION_IDS


class UnboundOpError(KeyError):
    """A module's op id has no binding in the table (and is not subsumed by a neighbour)."""


#: The op id of the trainer's column-parallel input wire: identity forward, SUM over the TP group in
#: the backward. Spelled once here because four modules resolve it off the table by name.
TP_COPY = "collectives.tp_copy"
#: The op id of the trainer's rank-ordered activation concat (``Attention.kv_gather``'s callable).
#: No module resolves it by name -- it is geometry-bearing and ``shard_meta`` assigns the partially
#: applied form as an attribute -- but the table entry is what the execution digest reads.
ALL_GATHER = "collectives.all_gather"
#: The TRAINER's context-parallel movement (``ops/collectives/cp_gather.py``): CP-local q/k/v -> the
#: global packed stream, adjoint = un-permute + SUM over the CP group. Bound only at ``cp > 1``.
CP_GATHER = "collectives.cp_gather"


def identity(x: Any) -> Any:
    """The callable a per-module wire holds when the placement needs no movement.

    Both per-module wires default to it and stay it at TP=1 and on every engine: ``tp_copy`` (there
    are no gradients to sum) and ``Attention.kv_gather`` (the kv head is whole on this rank)."""
    return x


@dataclass(frozen=True)
class OpBinding:
    fn: Callable[..., Any]
    impl_id: str
    subsumes: tuple[str, ...] = ()
    pins: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise TypeError(f"OpBinding.fn for impl {self.impl_id!r} is not callable")
        bad = [s for s in self.subsumes if s not in REGION_IDS]
        if bad:
            raise ValueError(f"OpBinding {self.impl_id!r} subsumes unknown region id(s) {bad}")


class OpTable:
    """op id -> OpBinding. Keys must be REGION_IDS members; a binding's ``subsumes`` ids must not
    themselves be bound (single ownership)."""

    def __init__(self, entries: Mapping[str, OpBinding] | Iterable[tuple[str, OpBinding]] = ()) -> None:
        items = dict(entries.items() if isinstance(entries, Mapping) else entries)
        bad = sorted(k for k in items if k not in REGION_IDS)
        if bad:
            raise ValueError(f"OpTable keys outside REGION_IDS: {bad}")
        for k, b in items.items():
            if not isinstance(b, OpBinding):
                raise TypeError(f"OpTable[{k!r}] must be an OpBinding, got {type(b).__name__}")
            for s in b.subsumes:
                if s in items:
                    raise ValueError(
                        f"OpTable: {k!r} ({b.impl_id}) subsumes {s!r} but {s!r} is also bound to "
                        f"{items[s].impl_id!r}; a stage has exactly one owner"
                    )
        self._entries: dict[str, OpBinding] = items

    def __contains__(self, op_id: str) -> bool:
        return op_id in self._entries

    def __getitem__(self, op_id: str) -> OpBinding:
        try:
            return self._entries[op_id]
        except KeyError:
            raise UnboundOpError(f"no binding for op id {op_id!r}") from None

    def get(self, op_id: str) -> OpBinding | None:
        return self._entries.get(op_id)

    def op_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))

    def with_entries(self, extra: Mapping[str, OpBinding]) -> "OpTable":
        merged = dict(self._entries)
        merged.update(extra)
        return OpTable(merged)

    def describe(self) -> dict[str, dict[str, Any]]:
        """Describe the binding and its registered equivalence class; no digest inputs change.

        Unregistered reference/test bindings have no proven twin class and report ``None``.
        The registry builder imports declarations only, never kernel implementations.
        """
        from ..core.registry_build import build_registry

        registry = build_registry(strict=True)
        out = {}
        for op_id, binding in sorted(self._entries.items()):
            spec = registry.get_op(op_id).impls.get(binding.impl_id) if registry.has_op(op_id) else None
            twin = (spec.twin_class or f"{op_id}:{spec.impl_id}") if spec is not None else None
            out[op_id] = {
                "impl_id": binding.impl_id,
                "subsumes": list(binding.subsumes),
                "pins": dict(binding.pins),
                "twin_class": twin,
            }
        return out


def require(table: OpTable, op_id: str, site: str) -> Callable[..., Any]:
    """The callable bound to ``op_id``, or ``UnboundOpError`` naming the ``site`` (instance FQN plus
    the stage it plays) that needs it."""
    if op_id not in table:
        raise UnboundOpError(f"{site}: op id {op_id!r} has no binding (bound: {table.op_ids()})")
    return table[op_id].fn


__all__ = ["ALL_GATHER", "TP_COPY", "OpBinding", "OpTable", "UnboundOpError", "identity", "require"]
