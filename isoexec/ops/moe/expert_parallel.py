"""Expert-parallel and expert-tensor-parallel movement for ``moe.expert_mlp`` / ``moe.combine``.

These three wrappers are what an EP or ETP placement does to a single-rank expert binding, and they
are the placement-movement class of ``docs/nn-component-api.md`` section 1: a function of a
``Placement``, built once, never imported at module scope by the thing that runs them. They lived in
``runtimes/parallel.py`` because the host's ``sharded_op_table`` was the only caller; the component
tier is the second, and ``nn -> runtimes`` is forbidden, so they belong beside the family whose
kernels they wrap. ``runtimes/parallel.py`` keeps its ``OpBinding``-shaped entry points and
delegates here, so the ids and pins a host attests are unchanged.

What the two reductions are, and why the fold order is not negotiable
=====================================================================

A token's routed output is the sum of its ``k`` expert terms. ``ops/moe/spec.py`` pins that sum:
ascending GLOBAL expert id, fp32 accumulator, one narrowing at the end. Every wrapper here is built
so that the sum a token sees is the same expression at every placement:

* **ETP** (``expert_reduce``) cuts each expert's fc2 K-dimension across the expert-tensor group.
  Each rank computes an fp32 PARTIAL of the same term, and the partials are folded by the fixed
  tree -- not by NCCL's own reduction, whose order is a function of the transport. The tree's leaf
  count is the placement's leaf plan divided by the degree, because a rank owns whole leaves.
* **EP** (``expert_dispatch``) moves the token to the rank that owns its expert, folds the k terms
  AT THE OWNER in ascending global id, and moves the folded row back. The fold happens once, on one
  rank, by the unchanged combine kernel -- which is why an EP split cannot reorder a token's sum.

The two are mutually exclusive by construction: ``Placement.__post_init__`` refuses ``ep > 1``
together with ``etp > 1``, because the expert-MODEL and expert-TENSOR grids together are a 2-D grid
a ``Placement`` carries no handle for.

The deferred half
-----------------

``deferred=True`` is the owner-combine layout: the ETP tree is NOT run inside ``expert_mlp``, it
travels on the ``ExpertOutputs`` as ``reduce`` and the combine kernel runs it once, after the
ordered fold, together with the shared expert's own fc2 tree. That is a placement decision with a
consequence a caller cannot see from here: a host that installs the owner combine MUST also install
the owner-aware shared expert, or the shared fc2 tree runs twice. The refusal for that mismatch
lives with the installer (``runtimes/parallel.sharded_op_table``, ``nn/moe.py``), by name.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import torch

from .carriers import ExpertOutputs
from .carriers import RoutingResult
from ...schema import Placement, ShardError

# Cross-rank expert partials travel fp32 (03 section 2.3 / V5): a bf16 wire needs a discharge.
# The bf16 wire is legal only under the losslessness discharge, which is not issued.
EP_WIRE_DTYPE = "fp32"

#: The keyword-only seam ``moe.expert_mlp`` exposes for the leaves this rank folds (G // ETP).
SEAM_N_LEAVES = "n_leaves"


class _EPRowExchange(torch.autograd.Function):
    """Exchange FP32 expert rows by placement, without addition; backward selects owned rows."""

    @staticmethod
    def forward(ctx, rows, dest, counts, nmax, n_slots, group):  # type: ignore[override]
        import torch.distributed as dist

        ep, n, H = len(counts), int(rows.shape[0]), int(rows.shape[1])
        # Every retained row is overwritten exactly once, so zero-filling these buffers is unnecessary.
        pad_rows = rows.new_empty(nmax, H)
        pad_dest = dest.new_empty(nmax)
        if n:
            pad_rows[:n].copy_(rows)
            pad_dest[:n].copy_(dest)
        all_rows = rows.new_empty(ep * nmax, H)
        all_dest = dest.new_empty(ep * nmax)
        dist.all_gather_into_tensor(all_rows, pad_rows, group=group)
        dist.all_gather_into_tensor(all_dest, pad_dest, group=group)
        out = rows.new_empty(n_slots, H)
        for r, c in enumerate(counts):
            if c:
                out.index_copy_(0, all_dest[r * nmax : r * nmax + c], all_rows[r * nmax : r * nmax + c])
        ctx.save_for_backward(dest)
        return out

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        (dest,) = ctx.saved_tensors
        # Index selection already returns contiguous storage; avoid copying the full gradient first.
        return g.index_select(0, dest), None, None, None, None, None


class _EPAllToAll(torch.autograd.Function):
    """Dispatch and return expert rows using variable-split all-to-all."""

    @staticmethod
    def forward(ctx, x, out_splits, in_splits, group):  # type: ignore[override]
        import torch.distributed as dist

        out = x.new_empty((int(sum(out_splits)),) + tuple(x.shape[1:]))
        dist.all_to_all_single(out, x.contiguous(), list(out_splits), list(in_splits), group=group)
        ctx.splits, ctx.group = (list(in_splits), list(out_splits)), group
        return out

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        import torch.distributed as dist

        in_splits, out_splits = ctx.splits
        back = g.new_empty((int(sum(in_splits)),) + tuple(g.shape[1:]))
        dist.all_to_all_single(back, g.contiguous(), in_splits, out_splits, group=ctx.group)
        return back, None, None, None


def _a2a(x, out_splits, in_splits, group):
    """Non-differentiable sibling of :class:`_EPAllToAll` for the integer/index payloads."""
    import torch.distributed as dist

    out = x.new_empty((int(sum(out_splits)),) + tuple(x.shape[1:]))
    dist.all_to_all_single(out, x.contiguous(), list(out_splits), list(in_splits), group=group)
    return out


class _TPShardTokens(torch.autograd.Function):
    """Select this TP rank's tokens and restore replicated gradients in backward."""

    @staticmethod
    def forward(ctx, x, t0, t1, n_full, group):  # type: ignore[override]
        ctx.slice, ctx.group, ctx.n_full = (t0, t1), group, n_full
        return x.narrow(0, t0, t1 - t0).contiguous()

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        import torch.distributed as dist

        t0, t1 = ctx.slice
        full = g.new_zeros((ctx.n_full,) + tuple(g.shape[1:]))
        full.narrow(0, t0, t1 - t0).copy_(g)
        dist.all_reduce(full, op=dist.ReduceOp.SUM, group=ctx.group)
        return full, None, None, None, None


def token_shard(n_tokens: int, ds: int, ds_rank: int) -> tuple[int, int]:
    """This dispatch-shard rank's half-open token range. Contiguous and remainder-tolerant, so the
    slices concatenate back in token order and every rank can compute every other rank's extent
    analytically (no collective to size the restore all-gather)."""
    return n_tokens * ds_rank // ds, n_tokens * (ds_rank + 1) // ds


_EP_CENSUS: dict[str, Any] = {"calls": 0, "routes_sent": None, "routes_received": None}
_EP_CENSUS_ENV = "ISOEXEC_FULL_DISTRIBUTION_EVIDENCE_DIR"


def ep_routing_census_state() -> dict[str, Any]:
    """Copy of this process's cumulative expert-parallel routing tally (see ``ep_routing_census``)."""
    return {
        "calls": _EP_CENSUS["calls"],
        "routes_sent": list(_EP_CENSUS["routes_sent"] or []),
        "routes_received": list(_EP_CENSUS["routes_received"] or []),
    }


def ep_routing_census(
    send_counts, recv_counts, *, ep_rank: int, ep: int, emit: bool | None = None, group: str | None = None
) -> str | None:
    """Record expert dispatch send/receive counts when evidence collection is enabled."""
    send = [int(v) for v in send_counts]
    recv = [int(v) for v in recv_counts]
    if len(send) != ep or len(recv) != ep:
        raise ShardError(f"EP census: split vectors of length {len(send)}/{len(recv)} for ep={ep}")
    if _EP_CENSUS["routes_sent"] is None or len(_EP_CENSUS["routes_sent"]) != ep:
        _EP_CENSUS["routes_sent"] = [0] * ep
        _EP_CENSUS["routes_received"] = [0] * ep
        _EP_CENSUS["calls"] = 0
    _EP_CENSUS["calls"] += 1
    _EP_CENSUS["routes_sent"] = [a + b for a, b in zip(_EP_CENSUS["routes_sent"], send)]
    _EP_CENSUS["routes_received"] = [a + b for a, b in zip(_EP_CENSUS["routes_received"], recv)]
    line = (
        f"[ISOEXEC-MOE-EP] CENSUS pid={os.getpid()} ep_rank={ep_rank} ep={ep} calls={_EP_CENSUS['calls']} "
        f"routes_sent={_EP_CENSUS['routes_sent']} routes_received={_EP_CENSUS['routes_received']}"
        + (f" group={group}" if group is not None else "")
    )
    if emit is None:
        emit = bool(os.environ.get(_EP_CENSUS_ENV))
    if emit:
        print(line, flush=True)
    return line


def expert_reduce(
    inner: Callable[..., ExpertOutputs],
    *,
    etp: int,
    group,
    deferred: bool = False,
    tp_copy: Callable[[torch.Tensor], torch.Tensor] | None = None,
    compact_root: bool = False,
) -> Callable[..., ExpertOutputs]:
    """Combine FP32 expert partials with the fixed ETP tree before the ordered expert fold.

    ``inner`` is the single-rank ``moe.expert_mlp`` callable with its ``n_leaves`` seam already
    bound: the leaf count is the caller's, because it is the placement's leaf plan divided by the
    degree, and a value this function re-derived would be a second copy of it.
    """

    def reduce(rows: torch.Tensor) -> torch.Tensor:
        # Through the module seam, not a re-exported private name: `_PikTreeAllReduce` is
        # `moe_batch_invariant`'s own, and the arch-neutral facade has no business advertising it.
        from . import moe_batch_invariant

        rows = rows if rows.dtype == torch.float32 else rows.to(torch.float32)
        return moe_batch_invariant._PikTreeAllReduce.apply(rows, group)

    def f(x, routing, gate_up, down, **kw) -> ExpertOutputs:
        if tp_copy is not None:
            # Sum the expert FC1's partial input gradients across its ETP group.
            x = tp_copy(x)
            routing = RoutingResult(routing.indices, tp_copy(routing.probs), routing.scores_full)
        if compact_root:
            kw["compact_root"] = True
        out: ExpertOutputs = inner(x, routing, gate_up, down, **kw)
        if deferred:
            return ExpertOutputs(
                rows=out.rows,
                layout="permuted_partial",
                routing=out.routing,
                extra=out.extra,
                combine_rows=out.combine_rows,
                reduce=reduce,
            )
        # Clone borrowed symmetric reduction output before another collective can overwrite it.
        return ExpertOutputs(
            rows=reduce(out.rows).clone(),
            layout=out.layout,
            routing=out.routing,
            extra=out.extra,
            combine_rows=out.combine_rows,
        )

    f.__name__ = f.__qualname__ = f"expert_mlp_etp{etp}" + ("|deferred" if deferred else "")
    return f


def expert_dispatch(
    inner: Callable[..., ExpertOutputs],
    *,
    ep: int,
    ep_rank: int,
    ep_group,
    combine: Callable[..., torch.Tensor],
    placement: Placement,
) -> Callable[..., ExpertOutputs]:
    """Dispatch token slices to expert owners and fold returned terms in fixed expert order.
    Under SP, keep folded rows local instead of gathering and slicing them again."""
    ds, ds_rank, ds_group = placement.tp.size, placement.tp.rank, placement.tp.group

    def f(x: torch.Tensor, routing: RoutingResult, gate_up: torch.Tensor, down: torch.Tensor) -> ExpertOutputs:
        import torch.distributed as dist

        # Require process-group rank order to match expert and token ownership.
        if dist.get_rank(ep_group) != ep_rank or (ds > 1 and dist.get_rank(ds_group) != ds_rank):
            raise ShardError(
                f"EP: Placement ranks (ep {ep_rank}, tp {ds_rank}) disagree with the group handles "
                f"(ep {dist.get_rank(ep_group)}, tp {dist.get_rank(ds_group) if ds > 1 else ds_rank}); "
                "the expert ranges and the dispatch destinations are numbered by group rank"
            )
        dev = x.device
        T, k = int(routing.indices.shape[0]), int(routing.indices.shape[1])
        if placement.sp and T % ds:
            raise ShardError(f"SP expert output needs equal TP token slices; got {T} tokens over TP={ds}")
        e_local, H = int(gate_up.shape[0]), int(x.shape[-1])
        t0, t1 = token_shard(T, ds, ds_rank)
        tl = t1 - t0
        # (1) this rank's token slice; the backward puts the TP replication back (SP gradient rule)
        xs = x if ds == 1 else _TPShardTokens.apply(x, t0, t1, T, ds_group)
        ps = routing.probs if ds == 1 else _TPShardTokens.apply(routing.probs, t0, t1, T, ds_group)
        idx = routing.indices[t0:t1].long()  # [tl, k] GLOBAL expert ids
        # the k-slot of each route in ascending GLOBAL expert id order (top-k picks distinct experts,
        # so rank-of-element is a bijection onto 0..k-1 -- argsort of argsort, no ties to break)
        slot = idx.argsort(dim=1).argsort(dim=1).reshape(-1)
        flat = idx.reshape(-1)
        owner = torch.div(flat, e_local, rounding_mode="floor")
        order = torch.argsort(owner, stable=True)  # routes grouped by destination rank
        send = torch.bincount(owner, minlength=ep)
        recv = torch.empty(ep, dtype=torch.int64, device=dev)
        dist.all_to_all_single(recv, send, group=ep_group)
        both = torch.stack([send, recv]).tolist()  # ONE device->host sync for both split vectors
        send_c, recv_c = both[0], both[1]
        n_recv = int(sum(recv_c))
        # Evidence only (printed when the campaign evidence sink is on): which owners this rank's
        # routes went to and whose routes it serves. Both vectors are already on the host.
        ep_routing_census(send_c, recv_c, ep_rank=ep_rank, ep=ep, group=f"g{min(dist.get_process_group_ranks(ep_group))}")
        # (arange(tl*k) // k)[order] == order // k, an exact integer identity: arange(N)[i] == i.
        # Three tl*k int64 buffers and three launches collapse to one.
        tok = torch.div(order, k, rounding_mode="floor")
        # (2) dispatch: rows, local expert ids and probs to the expert owners
        r_rows = _EPAllToAll.apply(xs.index_select(0, tok), recv_c, send_c, ep_group)
        r_exp = _a2a(torch.remainder(flat, e_local).index_select(0, order), recv_c, send_c, ep_group)
        r_prb = _EPAllToAll.apply(ps.reshape(-1, 1).index_select(0, order), recv_c, send_c, ep_group)
        # (3) compute -- the unchanged single-rank binding, as a k == 1 pseudo-batch
        if n_recv:
            got: ExpertOutputs = inner(
                r_rows,
                RoutingResult(r_exp.to(torch.int32).view(n_recv, 1), r_prb.view(n_recv, 1), None),
                gate_up,
                down,
            )
            if got.layout != "permuted" or not isinstance(got.extra, torch.Tensor):
                raise ShardError(
                    "moe.expert_mlp at EP>1 needs the permuted-rows layout with the row permutation in "
                    f"``extra``; got layout {got.layout!r} extra {type(got.extra).__name__}"
                )
            rows = got.rows if got.rows.dtype == torch.float32 else got.rows.to(torch.float32)
            # Restore receive order into a fully covered buffer without zero-fill or cloning.
            local = rows.new_empty(n_recv, H).index_copy_(0, got.extra.long(), rows)
        else:
            # Empty owners must still enter the return and both dispatch backward collectives.
            local = r_rows.to(torch.float32) + r_prb.to(torch.float32)
        # (4) return, (5) place-don't-add into this rank's own [tl*k, H] term buffer
        back = _EPAllToAll.apply(local, send_c, recv_c, ep_group)
        # Place returned terms by a bijective destination mapping; every output slot is written once.
        buf = back.new_empty(tl * k, H).index_copy_(0, (tok * k + slot.index_select(0, order)), back)
        # (6) the CONTRACTED fold, over this rank's own tokens, by the unchanged combine kernel
        if tl:
            si = torch.arange(tl, device=dev, dtype=torch.int64).repeat_interleave(k)
            combine_rows = torch.arange(tl * k, dtype=torch.int32, device=dev).view(tl, k)
            folded = combine(
                ExpertOutputs(
                    rows=buf,
                    layout="permuted",
                    routing=RoutingResult(idx.to(torch.int32), ps, None),
                    extra=si,
                    combine_rows=combine_rows,
                ),
                None,
            )
        else:
            # An empty token shard must keep the return exchange reachable through TP restoration.
            folded = buf
        # SP owns exactly these token_shard slices. Restoring the full routed stream only to
        # scatter it after the pointwise shared join adds communication without changing bytes.
        if placement.sp:
            return ExpertOutputs(rows=folded, layout="combined_local", routing=routing, extra=None)
        # (7) restore the TP replication the non-SP residual stream expects
        if ds == 1:
            full = folded
        else:
            ext = [token_shard(T, ds, r) for r in range(ds)]
            counts = [b - a for a, b in ext]
            full = _EPRowExchange.apply(folded, torch.arange(t0, t1, device=dev), counts, max(counts), T, ds_group)
        return ExpertOutputs(rows=full, layout="combined", routing=routing, extra=None)

    f.__name__ = f.__qualname__ = f"expert_mlp_ep{ep}_a2a"
    return f


def ep_combine(inner: Callable[..., torch.Tensor], *, ep: int) -> Callable[..., torch.Tensor]:
    """Add shared output to already-folded expert rows; local layouts require matching shared slices."""

    def f(routed: ExpertOutputs, shared):
        if routed.layout not in ("combined", "combined_local"):
            return inner(routed, shared)
        if (
            routed.layout == "combined_local"
            and shared is not None
            and (not isinstance(shared, torch.Tensor) or shared.shape != routed.rows.shape)
        ):
            raise ShardError("combined_local needs a shared Tensor with the same local row shape")
        return routed.rows if shared is None else routed.rows + shared

    f.__name__ = f.__qualname__ = f"combine_ep{ep}_owner_fold"
    return f


__all__ = [
    "EP_WIRE_DTYPE",
    "SEAM_N_LEAVES",
    "ep_combine",
    "ep_routing_census",
    "ep_routing_census_state",
    "expert_dispatch",
    "expert_reduce",
    "token_shard",
]
