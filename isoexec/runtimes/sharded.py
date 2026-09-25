"""Shared stage execution and gradient orchestration for sharded storage hosts.

``fsdp/`` and ``fsdp2/`` are two storage strategies over one forward, one recompute policy and one
gradient protocol; this module is that shared half, and each host below it owns only what native
storage makes different (which module is wrapped, what a local gradient IS, how the weight stream
unshards).

WHAT IT TAKES
=============

An ``isoexec.nn`` model a model folder ships, already through
``runtimes/parallel.py::shard_component`` -- placed, localized, materialized and loaded. The stage
modules below are the model's OWN components (``lm.embed``, ``lm.layers``, ``lm.final_norm``), not
wrappers around parameter holders: on the component tier the embedding IS the lookup and the norm
IS the stage, so the two classes that used to pair a bare ``nn.Parameter`` with a callable read off
an ``OpTable`` have nothing left to pair. :class:`_HeadStage` is the exception and says why.

``cfg`` beside the model is the CARRIER ``ModelConfig`` -- what ``precision_for`` resolves a
published variant against and what a scoring caller reads ``vocab`` / ``padded_vocab`` off. It is
not a second statement of what the model is; the tensors, their axes and the resolved ops are read
off the tree. This is the same split the Megatron host states through its ``StageSurface``.
"""

from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Sequence
import torch
from torch import nn
from .positions import positions_fn, positions_for_packed
from ..schema import ModelConfig, SequenceContext, Placement, Axis


class ShardedHostError(RuntimeError):
    """A storage-host configuration cannot preserve the requested model behavior."""


def composition_fingerprint(model: nn.Module) -> str:
    """sha256 over the canonical JSON of the model's RESOLVED OPS -- what the recompute re-entry
    asserts.

    ``nn.resolved_ops(model)`` is ``{site: {slot: ResolvedOp}}`` read off the slots the forward
    reads, so this hashes what executes rather than what a table was asked for. It replaced a hash
    of ``OpTable.describe()`` when the component tier arrived, and it answers the same question the
    table hash answered: "did the composition change between the grad forward and its recompute?"

    It is deliberately NOT the cross-host execution digest (``checks/execution.py``). That one is a
    statement about the model two hosts agree on; this is a latch inside one host's backward, it
    includes whatever this host resolved, and comparing it across hosts would be a category error.
    """
    from ..nn import resolved_ops

    doc = {"sites": {site: {slot: [op.op, op.impl, op.version, op.provider]
                            for slot, op in sorted(slots.items())}
                     for site, slots in sorted(resolved_ops(model).items())}}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()


class _HeadStage(nn.Module):
    """The RAW head GEMM, as a module.

    The only stage wrapper left, and it exists for two reasons that are both about this host.
    ``LMHead.forward`` returns TRIMMED FP32 logits -- it runs ``lm_head_slice``, casts and drops the
    padding columns -- while this host wants the raw GEMM in the binding's declared out dtype and
    does the cast itself, one line later, so that ``ShardedOutput`` can carry both. That is
    :meth:`LMHead.head_output`, which is a method and not the forward.

    Calling it directly on the head would be a silent correctness bug under native storage: FSDP
    installs its unshard on the wrapped module's ``forward``, so a call that bypasses ``forward``
    reaches a parameter that is still a shard. Wrapping it in a module whose ``forward`` makes that
    call is what keeps the hook on the path -- which is also why ``apply_fsdp``/``apply_fsdp2`` wrap
    THIS module and not the head inside it.

    The input seam (the column-parallel head's ``tp_copy``, whose backward sums the partial ``dx``
    over the TP group) is inside ``head_output`` on this tier; the incumbent had to be handed it
    separately because the stage bypassed the model's own head call.
    """

    def __init__(self, head: nn.Module) -> None:
        super().__init__()
        self.head = head

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.head.head_output(h)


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
    """Shared packed forward, recompute, and gradient orchestration. Storage hosts own stage wrapping,
    expose local gradients, and choose a public result type. The logical tree remains unregistered
    here so canonical tensor names survive wrapper paths."""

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
        unified: nn.Module,
        *,
        cfg: ModelConfig,
        recompute: bool = False,
        recompute_span: int = 1,
        fingerprint: str | None = None,
    ) -> None:
        super().__init__()
        if getattr(unified, "placement", None) is None:
            raise self.install_error(
                "a sharded host takes a model that went through shard_component() (meta -> materialized)"
            )
        self._unified_ref = (unified,)  # tuple: NOT registered as a submodule
        self._cfg = cfg
        # The model's own components ARE the stages: the embedding is the lookup and the norm is the
        # stage. Only the head is wrapped, and _HeadStage says why.
        self.embed_stage = unified.lm.embed
        self.layers = unified.lm.layers
        self.final_norm_stage = unified.lm.final_norm
        self.head_stage = _HeadStage(unified.lm.head)
        self.tied_head = bool(unified.lm.head.tied)
        self.mtp = unified.mtp
        self.recompute = bool(recompute)
        self.recompute_span = recompute_span
        self.fingerprint = fingerprint if fingerprint is not None else composition_fingerprint(unified)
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
    def unified(self) -> nn.Module:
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
        """The CARRIER config, handed in at build. An ``isoexec.nn`` model's own ``cfg`` is its
        family config and is NOT this; a scoring caller reading ``vocab`` / ``padded_vocab`` wants
        the carrier, which is the config every other host answers that question from."""
        return self._cfg

    def logical_named_parameters(self) -> Iterator[tuple[str, nn.Parameter]]:
        """Yield canonical logical names and the live parameters exposed by the storage host."""
        return self.unified.named_parameters()

    # -- recompute ---------------------------------------------------------------------------------------

    def _assert_recompute_entry(self) -> None:
        now = composition_fingerprint(self.unified)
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
        lp = u.log_probs(logits, targets, temperature) if targets is not None else None
        return self.output_type(embeds=embeds, hidden=h, head_raw=raw, logits_fp32=logits, token_logprobs=lp, aux=aux)


# ``route_score_fp32_autograd`` and ``sharded_trainer_op_table`` stood here. Both existed because a
# flat ``OpTable`` bound ``moe.route_score`` to the eager host's Triton call, which is a plain
# function: the router weight never received a gradient through it (M6 finding 1), so a TRAINING
# host had to derive its own table with that one entry rebound to an autograd-carrying
# ``torch.mm(x.float(), w.float().t())``. The component tier resolves that op itself, and what it
# resolves -- ``ops/moe/eager.py::route_score_fp32`` -- is that expression, character for character,
# under the same ``deterministic_fp32_gemm`` impl id. There is no table to derive and no entry left
# to rebind, so a host-local override of one op id would now be an override of the model's own
# answer with nothing to distinguish it from a typo.


def sequence_context(model: ShardedUnifiedModel, input_ids: torch.Tensor, cu_seqlens: torch.Tensor) -> SequenceContext:
    """The thd ``SequenceContext`` for a packed batch: positions from :mod:`runtimes.positions`, the
    one derivation every host shares. ``max_q`` comes off the trainer's own packing, which is
    already on the host.

    ``model`` is taken and not used because this is the host's own entry point and its callers pass
    one; the positions are a function of the batch alone, which is the point -- the incumbent asked
    the MODEL where its sequences began, and the model had no way to know that the caller had not
    already told it.
    """
    cu = cu_seqlens.to(device=input_ids.device, dtype=torch.int32)
    positions = positions_for_packed(positions_fn, input_ids, cu)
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
            "storage mesh fully_shard chunks over and the TP axis is the model-parallel one shard_component() plans with"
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
