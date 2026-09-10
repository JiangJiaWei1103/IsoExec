"""Shared stage execution and gradient orchestration for sharded storage hosts."""

from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Sequence
import torch
from torch import nn
from ..common import Stack, OpTable, OpBinding
from ..common.stack import positions_for_packed
from ..schema import ModelConfig, SequenceContext, Placement, Axis


class ShardedHostError(RuntimeError):
    """A storage-host configuration cannot preserve the requested model behavior."""


def composition_fingerprint(table: OpTable) -> str:
    """sha256 over the canonical JSON of ``table.describe()`` -- what the recompute re-entry asserts.

    The OpTable is one table for every case (a case tag selects bindings, never numerics; this host
    runs identical entries for ``trainer_fwd`` and ``trainer_recompute`` by construction)."""
    doc = {"bindings": table.describe()}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()


class _EmbedStage(nn.Module):
    """``embed.lookup`` over the (shared) ``_Embed`` module: ``forward(ids) -> [T, H]``."""

    def __init__(self, embed: nn.Module, fn: Callable) -> None:
        super().__init__()
        self.embed = embed
        self._fn = fn

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self._fn(ids, self.embed.weight)


class _FinalNormStage(nn.Module):
    """``norms.rms.final`` over the (shared) ``_NormParam`` module."""

    def __init__(self, norm: nn.Module, fn: Callable, eps: float) -> None:
        super().__init__()
        self.norm = norm
        self._fn = fn
        self._eps = eps

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self._fn(h, self.norm.weight, self._eps)


class _HeadStage(nn.Module):
    """``logprobs.head`` over the (shared) ``_Head`` module (or the embedding under a tied head):
    the raw head GEMM in the binding's declared out dtype.

    ``tp_copy`` is the unified model's own wire (``Stack.tp_copy``), passed in rather than reached
    for: this stage BYPASSES ``Stack.head_output``, so without it the column-parallel head's partial
    ``dx`` would never be summed over the TP group on this host and only on this host."""

    def __init__(self, head: nn.Module, fn: Callable, tp_copy: Callable) -> None:
        super().__init__()
        self.head = head
        self._fn = fn
        self._tp_copy = tp_copy

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self._fn(self._tp_copy(h), self.head.weight)


# ======================================================================================================
# the replicated-parameter DP reduce (ignored_params) and the recompute span
# ======================================================================================================


class _QueueReplicatedReduce(torch.autograd.Function):
    """Identity on the forward output; its backward queues the host's end-of-backward callback (the
    DP all-reduce of the replicated parameters' grads) -- fired when grads reach the output, so every
    rank queues it regardless of which parameters participated."""

    @staticmethod
    def forward(ctx, host, t):
        ctx.host = host
        return t

    @staticmethod
    def backward(ctx, g):
        ctx.host._queue_replicated_reduce()
        return None, g


class _RecomputeSpan:
    """A span of layers under ``torch.utils.checkpoint``: call 1 is the grad forward, every later call
    is the re-entry -> fingerprint asserted. The re-entry runs the IDENTICAL forward (same seq, same
    bindings); only the aux dict it writes into is dropped."""

    def __init__(
        self,
        host: "ShardedUnifiedModel",
        layers: Sequence[nn.Module],
        seq: SequenceContext,
        aux: dict[str, torch.Tensor],
    ) -> None:
        self.host, self.layers, self.seq, self.aux = host, tuple(layers), seq, aux
        self.calls = 0

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        if self.calls == 1:
            aux = self.aux
        else:
            self.host._assert_recompute_entry()
            aux = {}  # the re-forward launches the same kernels (want stays True); its entries are dropped
        self.host.recompute_log.append("trainer_fwd" if self.calls == 1 else "trainer_recompute")
        for layer in self.layers:
            h = layer(h, self.seq, aux)
        return h


@dataclass
class ShardedOutput:
    """What one host forward returns. ``token_logprobs`` is present iff ``targets`` were given."""

    embeds: torch.Tensor  # [T, H] after embed.lookup
    hidden: torch.Tensor  # [T, H] after final_norm
    head_raw: torch.Tensor  # [T, V] in the head binding's declared out dtype (bf16 on the trainer)
    logits_fp32: torch.Tensor  # [T, V] fp32 upcast (compute_logits)
    token_logprobs: torch.Tensor | None  # [T] fp32 (logprobs.log_softmax on logits / T, pre-truncation)
    aux: dict = field(default_factory=dict)


# ======================================================================================================
# the host module
# ======================================================================================================


class ShardedUnifiedModel(nn.Module):
    """Shared packed forward, recompute, and gradient orchestration. Storage hosts own stage wrapping, expose local gradients, and choose a public result type. The logical tree remains unregistered here so canonical tensor names survive wrapper paths."""

    install_error = ShardedHostError
    output_type = ShardedOutput

    @staticmethod
    def validate_recompute_span(value):
        if int(value) != 1:
            raise ShardedHostError("recompute_span: one storage group per checkpoint region is required")
        return 1

    def local_gradient(self, parameter):
        raise NotImplementedError("a storage host must expose its local gradient")

    @property
    def logical_model(self):
        return self.unified

    def __init__(
        self,
        unified: Stack,
        *,
        recompute: bool = False,
        recompute_span: int = 1,
        fingerprint: str | None = None,
    ) -> None:
        super().__init__()
        if getattr(unified, "placement", None) is None:
            raise self.install_error("a sharded host takes a model that went through shard() (meta -> materialized)")
        self._unified_ref = (unified,)  # tuple: NOT registered as a submodule
        self.embed_stage = _EmbedStage(unified.lm.embed, unified.embed_fn)
        self.layers = unified.lm.layers
        self.final_norm_stage = _FinalNormStage(unified.lm.final_norm, unified.final_norm_fn, unified.eps)
        head_holder = unified.lm.head if unified.lm.head is not None else unified.lm.embed
        self.head_stage = _HeadStage(head_holder, unified.head_fn, unified.tp_copy)
        self.tied_head = unified.lm.head is None
        self.mtp = unified.mtp
        self.recompute = bool(recompute)
        self.recompute_span = recompute_span
        self.fingerprint = fingerprint if fingerprint is not None else composition_fingerprint(unified.ops)
        self.recompute_log: list[str] = []
        self.fingerprint_checks = 0
        self.replicated_params: dict[str, nn.Parameter] = {}  # ignored by native storage; DP-averaged by the host
        self.dp_group = None
        self._reduce_queued = False
        self.requires_replicated_gradient_sync = True
        self._grads_finalized = False
        self.mesh = None

    # -- protocol access ---------------------------------------------------------------------------------

    @property
    def unified(self) -> Stack:
        return self._unified_ref[0]

    @property
    def recompute_span(self) -> int:
        """The number of layers per ``torch.utils.checkpoint`` region: always ``RECOMPUTE_SPAN``."""
        return self._recompute_span

    @recompute_span.setter
    def recompute_span(self, value: int) -> None:
        self._recompute_span = self.validate_recompute_span(value)

    @property
    def cfg(self) -> ModelConfig:
        return self.unified.cfg

    def logical_named_parameters(self) -> Iterator[tuple[str, nn.Parameter]]:
        """Yield canonical logical names and the live parameters exposed by the storage host."""
        return self.unified.named_parameters()

    # -- recompute ---------------------------------------------------------------------------------------

    def _assert_recompute_entry(self) -> None:
        now = composition_fingerprint(self.unified.ops)
        if now != self.fingerprint:
            raise RuntimeError(
                "recompute re-entry: the composition fingerprint changed since build "
                f"({self.fingerprint[:16]}... -> {now[:16]}...); trainer_recompute must bind the same entries as trainer_fwd"
            )
        self.fingerprint_checks += 1

    def _run_layers(self, h: torch.Tensor, seq: SequenceContext, aux: dict[str, torch.Tensor]) -> torch.Tensor:
        layers = list(self.layers)
        if not (self.recompute and torch.is_grad_enabled()):
            for layer in layers:
                h = layer(h, seq, aux)
            return h
        from torch.utils.checkpoint import checkpoint

        for i in range(0, len(layers), self.recompute_span):
            span = _RecomputeSpan(self, layers[i : i + self.recompute_span], seq, aux)
            h = checkpoint(span, h, use_reentrant=False)
        return h

    # -- replicated params (ignored by native storage) ------------------------------------------------------------

    def set_requires_replicated_gradient_sync(self, enabled: bool) -> None:
        """Defer ignored-parameter averaging across a native accumulation window."""
        if self._reduce_queued:
            raise self.install_error("replicated gradient sync cannot change before backward callbacks drain")
        self.requires_replicated_gradient_sync = bool(enabled)

    def _queue_replicated_reduce(self) -> None:
        if not self.requires_replicated_gradient_sync or self._reduce_queued or not self.replicated_params:
            return
        self._reduce_queued = True
        torch.autograd.Variable._execution_engine.queue_callback(self._reduce_replicated_grads)

    def _reduce_replicated_grads(self) -> None:
        self._reduce_queued = False
        group = self.dp_group
        if group is None:
            return
        import torch.distributed as dist

        if dist.get_world_size(group) == 1:
            return
        for _name, p in self.replicated_params.items():
            if not p.requires_grad:
                continue
            g = p.grad if p.grad is not None else torch.zeros_like(p, dtype=p.dtype, device=p.device)
            dist.all_reduce(g, op=dist.ReduceOp.AVG, group=group)
            if p.grad is None:
                p.grad = g

    # -- the finalize-side protocol ----------------------------------------------------------------------

    def finalize_grads(self) -> dict:
        """Finalize TP-replicated gradients after native storage backward callbacks drain. Each storage host exposes the local gradient shard explicitly."""
        if self._reduce_queued:
            raise self.install_error(
                "finalize_grads() while the replicated-parameter DP reduce is still queued: the "
                "backward has not drained. Call it after backward() returns and the autograd engine "
                "has run its callbacks, not from inside one."
            )

        from ..runtimes.parallel import sum_over_tp_grads

        n = sum_over_tp_grads(self.unified, grad_of=lambda p: self.local_gradient(p))
        self._grads_finalized = True
        return {"sum_over_tp_params": n, "tp": self.unified.placement.tp.size}

    def clip_grad_norm_(self, max_norm: float) -> torch.Tensor:
        """Clip using logical TP ownership, DP shards, and explicitly replicated parameters. Count replicated gradients once, reduce the squared norm over DP and TP, then apply the same coefficient to every local gradient."""
        import torch.distributed as dist

        if not getattr(self, "_grads_finalized", False):
            raise self.install_error(
                "clip_grad_norm_() before finalize_grads(): the per-unit replicated gammas still hold "
                "PARTIAL gradients, so their contribution to the norm would be this rank's share of "
                "the heads rather than the whole"
            )
        u = self.unified
        plan, pl = u.shard_plan, u.placement
        dev = next(p.device for _, p in u.named_parameters())
        sq = torch.zeros((), dtype=torch.float32, device=dev)
        locals_: list[torch.Tensor] = []
        counted_n = 0
        for name, p in u.named_parameters():
            g = p.grad
            if g is None:
                continue
            loc = self.local_gradient(p)
            locals_.append(loc)
            spec = plan[name]
            if spec.sharded:
                counted = True
            elif name in self.replicated_params:
                counted = pl.tp.rank == 0 and pl.dp.rank == 0
            else:
                counted = pl.tp.rank == 0
            if counted:
                counted_n += 1
                sq += loc.float().pow(2).sum()
        if pl.dp.size > 1:
            dist.all_reduce(sq, op=dist.ReduceOp.SUM, group=pl.dp.group)
        if pl.tp.size > 1:
            dist.all_reduce(sq, op=dist.ReduceOp.SUM, group=pl.tp.group)
        total = sq.sqrt()
        coef = torch.clamp(torch.as_tensor(max_norm, dtype=torch.float32, device=dev) / (total + 1e-6), max=1.0)
        for loc in locals_:
            loc.mul_(coef.to(loc.dtype))
        self.clip_report = {"total_norm": float(total), "counted_params": counted_n, "max_norm": float(max_norm)}
        return total

    # -- forward -----------------------------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        seq: SequenceContext,
        targets: torch.Tensor | None = None,
        temperature: float = 1.0,
        *,
        grad: bool,
    ) -> ShardedOutput:
        if input_ids.dim() != 1:
            raise ValueError(f"the host takes a packed thd token stream [T], got {tuple(input_ids.shape)}")
        if bool(grad) != torch.is_grad_enabled():
            raise ValueError(
                f"the caller declared grad={bool(grad)} but torch.is_grad_enabled() is {torch.is_grad_enabled()}"
            )
        if int(seq.cu_seqlens[-1].item()) != int(input_ids.shape[0]):
            raise ValueError("cu_seqlens end != packed length")
        u = self.unified
        aux: dict[str, torch.Tensor] = {}  # per forward; the router's scores_full land here
        self.recompute_log = []
        embeds = self.embed_stage(input_ids)
        h = self._run_layers(embeds, seq, aux)
        h = self.final_norm_stage(h)
        raw = self.head_stage(h)
        logits = raw.to(torch.float32)
        if grad and self.replicated_params:
            logits = _QueueReplicatedReduce.apply(self, logits)
        lp = u.compute_logprobs(logits, targets, temperature) if targets is not None else None
        return self.output_type(embeds=embeds, hidden=h, head_raw=raw, logits_fp32=logits, token_logprobs=lp, aux=aux)


def route_score_fp32_autograd(x: torch.Tensor, router_w: torch.Tensor) -> torch.Tensor:
    """``moe.route_score`` for a TRAINING host: mcore ``TopKRouter.gating``'s ``torch.mm(x.float(),
    w.float().t())`` through the installed ``aten::mm`` override (``mm_fwd_scope`` -> the same
    ``matmul_persistent`` kernel the eager host calls directly; M2 verified explicit == override
    bitwise) WITH autograd -- the eager binding calls the Triton kernel as a plain function and the
    router weight never receives a gradient there (M6 finding 1)."""
    return torch.mm(x.to(torch.float32).contiguous(), router_w.to(torch.float32).t())


def sharded_trainer_op_table(cfg: ModelConfig) -> OpTable:
    """The eager host's production-callable table with ``moe.route_score`` rebound to the autograd-
    carrying form. ``install_trainer_kernels`` must have run (the aten overrides are process-wide)."""
    from .eager import host as eager_host

    if not eager_host._INSTALLED:
        raise ShardedHostError("call runtimes.eager.host.install_trainer_kernels(model_path) first, or pass an OpTable")
    base = eager_host.trainer_op_table(cfg)
    entries = dict(base._entries)  # derive, never mutate the eager table
    entries["moe.route_score"] = OpBinding(
        route_score_fp32_autograd,
        "deterministic_fp32_gemm",
        pins={"router_dtype": "fp32", "boundary_out_dtype": "fp32", "autograd": "aten::mm override"},
    )
    return OpTable(entries)


def sequence_context(model: ShardedUnifiedModel, input_ids: torch.Tensor, cu_seqlens: torch.Tensor) -> SequenceContext:
    """The thd ``SequenceContext`` for a packed batch: positions from the model's ``positions_fn``
    (the collator's positions are the model's, never a host re-derivation). ``max_q`` comes off the
    trainer's own packing, which is already on the host."""
    cu = cu_seqlens.to(device=input_ids.device, dtype=torch.int32)
    positions = positions_for_packed(model.unified.positions_fn, input_ids, cu)
    lengths = (cu[1:] - cu[:-1]).tolist()
    return SequenceContext(positions=positions, cu_seqlens=cu, max_q=max(lengths), input_ids=input_ids)


def dominant_dtype(params: Iterable[nn.Parameter]) -> torch.dtype | None:
    counts: dict[torch.dtype, int] = {}
    for p in params:
        counts[p.dtype] = counts.get(p.dtype, 0) + p.numel()
    return max(counts, key=counts.get) if counts else None


def placement_from_mesh(mesh, *, leaves: int, leaf_dtype: str = "bf16") -> Placement:
    """Resolve logical TP and storage DP axes from the named DeviceMesh. EP is one; expert tensor placement follows TP."""
    names = tuple(mesh.mesh_dim_names or ())
    if names not in (("dp",), ("dp", "tp")):
        raise ShardedHostError(
            f"a sharded host takes a mesh with dims ('dp',) or ('dp', 'tp'), got {names!r}; the DP axis is the "
            "storage mesh fully_shard chunks over and the TP axis is the model-parallel one shard() plans with"
        )
    dp_mesh = mesh["dp"]
    dp = Axis(dp_mesh.size(), dp_mesh.get_local_rank(), dp_mesh.get_group() if dp_mesh.size() > 1 else None)
    if "tp" in names:
        tp_mesh = mesh["tp"]
        tp = Axis(tp_mesh.size(), tp_mesh.get_local_rank(), tp_mesh.get_group() if tp_mesh.size() > 1 else None)
    else:
        tp = Axis(1, 0, None)
    one = Axis(1, 0, None)
    return Placement(
        tp=tp,
        ep=one,
        dp=dp,
        pp=one,
        etp=tp,  # EP == 1 here, so the expert-tensor axis IS the tensor axis (same rank, same group)
        cp=one,
        side="trainer",
        leaves=leaves,
        leaf_dtype=leaf_dtype,
        host_groups=mesh,
    )


def broadcast_buffers(model: ShardedUnifiedModel) -> dict[str, Any]:
    """Broadcast registered logical buffers from DP rank zero without casting or sharding their values."""
    names = sorted(n for n, _ in model.unified.named_buffers())
    group = model.dp_group
    report: dict[str, Any] = {
        "dp": model.unified.placement.dp.size,
        "n_buffers": len(names),
        "buffers": names,
        "broadcast": 0,
        "src_global_rank": None,
    }
    if group is not None and names:
        import torch.distributed as dist
        from torch.distributed.tensor import DTensor

        src = dist.get_global_rank(group, 0)
        buffers = dict(model.unified.named_buffers())
        for name in names:
            b = buffers[name]
            if isinstance(b, DTensor):
                raise ShardedHostError(
                    f"buffer {name} is a DTensor; native storage does not shard buffers and this host does not "
                    "either -- a sharded buffer has no owner to broadcast from"
                )
            dist.broadcast(b.data, src=src, group=group)
        report["broadcast"] = len(names)
        report["src_global_rank"] = src
    model.buffer_report = report
    return report
