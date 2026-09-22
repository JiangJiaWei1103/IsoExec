"""Eager reference host using the trainer operators and shared weight-loading rules."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from ...common import OpBinding, OpTable, Stack, build_unified_model, temperature_divide
from ...common.linear import packed_view
from ...common.moe.layer import ExpertOutputs
from ...common.moe.routing import RoutingResult

# Resolve shared operator implementations without importing Megatron into bindings.
from ...ops.attention.attention_gate import attention_gate_sigmoid, attention_gate_swish
from ...ops.rope import rope_apply_eager
from ...schema import Attn, ModelConfig
from ...schema import Mlp as MlpSpec

# The production trainer flag set at TP=1/EP=1, recorded with the original oracle.
# Applied with setdefault by install_trainer_kernels.
TRAINER_ENV: dict[str, str] = {
    # ATen caches these on first native GEMM, including the installer's self-check.
    # Fresh framework actors must inherit them before importing numerical runtimes.
    "CUBLAS_WORKSPACE_CONFIG": ":16:8",
    "CUBLASLT_WORKSPACE_SIZE": "1",
    "ISOEXEC": "1",
    "ISOEXEC_PIK": "1",
    "ISOEXEC_PIK_FASTLAUNCH": "1",
    "ISOEXEC_MM_CUBLASLT": "1",
    "ISOEXEC_MM_TILES": "1",
    "ISOEXEC_MM_TILES_DECODE_BUCKET": "1",
    "ISOEXEC_MM_FWD_ONLY": "1",
    "ISOEXEC_MM_FWD_ONLY_BMM": "1",
    "ISOEXEC_NATIVE_NORM_MEMO": "1",
    "ISOEXEC_GDN": "1",
    "ISOEXEC_GDN_KERNEL": "cpr",
    "ISOEXEC_GDN_NATIVE_KERNELS": "1",
    "ISOEXEC_GDN_CHUNKED_PREFILL": "1",
    "ISOEXEC_GDN_CPR_MIN_PAGES": "1",
    "ISOEXEC_GDN_CPR_SLEEP": "1",
    "ISOEXEC_GDN_FLA_BACKWARD": "1",
    "ISOEXEC_GDN_ANALYTIC_CONV_BWD": "1",
    "ISOEXEC_MOE_ROUTER_O2": "1",
    "ISOEXEC_MOE_SHARED_OWNER_FUSION": "1",
    "ISOEXEC_MOE_PIK_OWNER_COMBINE": "1",
    "ISOEXEC_MOE_COMBINE_SORT": "1",
    "ISOEXEC_MOE_COMBINE_FOLD_ROUND": "1",
    "ISOEXEC_LOGPROB_GATHER_BF16_WIRE": "1",
    "VLLM_BATCH_INVARIANT": "1",
}

PIK_LEAVES = 8  # ISOEXEC_PIK_LEAVES default; the fc2 leaf count at ETP=1 (== leaves // etp)

_INSTALLED: dict[str, Any] = {}


# Install the trainer's process-wide kernel bindings.


def apply_trainer_env(model_path: str | None) -> dict[str, str]:
    """``setdefault`` the production flag set (import-time readers such as the fla shim and
    the kernels consult it) and the model path the mm census derives shapes from."""
    applied = {}
    for k, v in TRAINER_ENV.items():
        os.environ.setdefault(k, v)
        applied[k] = os.environ[k]
    if model_path is not None:
        os.environ.setdefault("ISOEXEC_MODEL_PATH", model_path)
        applied["ISOEXEC_MODEL_PATH"] = os.environ["ISOEXEC_MODEL_PATH"]
    return applied


def install_trainer_kernels(model_path: str | None = None) -> dict[str, Any]:
    """Perform the trainer's process-wide kernel installs once and return what was installed."""
    if _INSTALLED:
        return dict(_INSTALLED)
    if not torch.cuda.is_available():
        raise RuntimeError("the eager host binds CUDA kernels; no CUDA device is available")
    from ...checks.toolchain import require_native_rmsnorm_toolchain

    require_native_rmsnorm_toolchain()
    applied = apply_trainer_env(model_path)
    from ...ops.attention.megatron_varlen_attn import (
        activate_trainer_flash_attention_impl,
        enable_trainer_batch_invariant,
    )
    from ...ops.collectives.pik_bootstrap import ensure_pik
    from ...ops.mm import mm_shapes
    from ...ops.mm.mm_cublaslt import install_mm_cublaslt
    from ...ops.moe import _install_moe_matmul_invariance

    rec: dict[str, Any] = {"env": applied}
    # Memoize only the device-derived part of normalization admission; preserve kernel selection.
    from ...ops.norms import install_native_rmsnorm_memo

    rec["native_norm_memo"] = bool(install_native_rmsnorm_memo())
    _install_moe_matmul_invariance()  # aten::mm / aten::addmm -> mm_fwd_scope (returns None)
    from ...ops.moe import moe_batch_invariant as _mbi

    rec["moe_matmul_invariance"] = getattr(_mbi, "_matmul_invariance_lib", None) is not None
    rec["trainer_batch_invariant"] = bool(enable_trainer_batch_invariant())
    if model_path is not None:
        mm_shapes.set_live_context(model_path=model_path, tp=1, etp=1, side="TRAINER")
    rec["mm_cublaslt"] = bool(install_mm_cublaslt())
    rec["fa3"] = activate_trainer_flash_attention_impl()
    ensure_pik()
    rec["pik"] = True
    # Install architecture-specific families that bind through module attributes.
    from ...ops._dispatch import install_arch_impls, resolved

    rec["arch_impls"] = resolved()  # the whole resolution, in the launch receipt
    rec.update(install_arch_impls())
    _INSTALLED.update(rec)
    return dict(rec)


# Bind each operator to its resolved production implementation.


def _mm():
    """Return the vendored batch-invariant matrix multiplication implementation."""
    from ...ops.mm import mm_batch_invariant as V

    return V


def _identity(x):
    """The default of the ``tp_copy`` seam: what a TP=1 placement and every engine leave in place."""
    return x


class _MmFn(torch.autograd.Function):
    """Use the installed trainer GEMM for forward and matching deterministic gradient operations."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return _mm().matmul_persistent(x, w.t())

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        dx = torch.ops.aten.mm.out(dy, w, out=torch.empty(dy.shape[0], w.shape[1], dtype=dy.dtype, device=dy.device))
        dw = torch.ops.aten.mm.out(
            dy.t(), x, out=torch.empty(dy.shape[1], x.shape[1], dtype=dy.dtype, device=dy.device)
        )
        return dx, dw


def mm_trainer(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``mm``: y[T,N] = x[T,K] @ w[N,K]^T through ``bi.matmul_persistent(x, w.t())`` (the callable
    ``aten::mm`` -> ``mm_fwd_scope.mm_impl`` -> ``bi.mm_batch_invariant`` reaches on the trainer)."""
    x = x.contiguous()
    if x.requires_grad or w.requires_grad:
        return _MmFn.apply(x, w)
    return _mm().matmul_persistent(x, w.t())


def _pik_plan():
    from ...ops.collectives.pik_tp_invariant import get_plan

    return get_plan()


class _RowParallelFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return _row_parallel_forward(x, w)

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        dx = torch.ops.aten.mm.out(dy, w, out=torch.empty(dy.shape[0], w.shape[1], dtype=dy.dtype, device=dy.device))
        dw = torch.ops.aten.mm.out(
            dy.t(), x, out=torch.empty(dy.shape[1], x.shape[1], dtype=dy.dtype, device=dy.device)
        )
        return dx, dw


def _row_parallel_forward(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    from pik.linear import (
        row_parallel_linear,  # type: ignore  # vendored pik, registered by ensure_pik()
    )

    with torch.no_grad():
        return row_parallel_linear(
            x, w, None, plan=_pik_plan(), tp_size=1, tp_rank=0, k_full=int(w.shape[1]), group=None, out_dtype=x.dtype
        )


def row_parallel_trainer(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``collectives.row_parallel`` at TP=1: ``pik.linear.row_parallel_linear`` with the trainer's
    plan (G=8 bf16 leaves, fp32 tree, one bf16 root round) -- what ``_pik_row_forward`` runs for every
    non-expert RowParallelLinear (attn o_proj, GDN out_proj, dense fc2, shared-expert fc2)."""
    x = x.contiguous()
    if x.requires_grad or w.requires_grad:
        return _RowParallelFn.apply(x, w)
    return _row_parallel_forward(x, w)


def tree_all_reduce_trainer(partial: torch.Tensor, group=None) -> torch.Tensor:
    """Reduce leaf partials with the same fixed tree used by row-parallel projections."""
    from ...ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    from pik.allreduce import (
        tree_all_reduce,  # type: ignore  # vendored pik, registered by ensure_pik()
    )

    return tree_all_reduce(partial, group=group)


def rms_zero_centered(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """The zero-centred torch RMSNorm (``rms_norm(x) * (1 + w)``): the trainer's input/pre-mlp/final
    norms and (per head) q/k norms."""
    return F.rms_norm(x, (x.shape[-1],), None, eps) * (1.0 + w)


def rms_plain(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """The registered plain-gamma torch RMSNorm convention."""
    return F.rms_norm(x, (x.shape[-1],), w, eps)


def gated_out_norm_zero_centered(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply zero-centered RMS normalization and the FP32 SiLU gate before one BF16 output round."""
    T, hv, dv = x.shape
    x_dtype = x.dtype
    x2 = x.reshape(-1, dv)
    y = F.rms_norm(x2, (dv,), None, eps) * (1.0 + w)
    gate = z.reshape(-1, dv)
    y = y * F.silu(gate.float())
    y = y.to(x_dtype)
    return y.reshape(T, hv * dv)


@dataclass
class _VarlenCache:
    mods: dict = field(default_factory=dict)


_VARLEN = _VarlenCache()


def attention_core_varlen(q, k, v, cu_seqlens, max_seqlen: int, scale: float) -> torch.Tensor:
    """``ops/attention/megatron_varlen_attn.TorchVarlenCoreAttn`` (the CUSTOM varlen core the
    trainer swaps in; ``torch.nn.attention.varlen.varlen_attn`` on the FA3 impl, ``num_splits=1``),
    called in its thd layout. -> [T, hq, dv]."""
    from types import SimpleNamespace

    from ...ops.attention.megatron_varlen_attn import TorchVarlenCoreAttn

    T, hq, d = q.shape
    hk = k.shape[1]
    key = (hq, hk, d, float(scale))
    mod = _VARLEN.mods.get(key)
    if mod is None:
        mod = TorchVarlenCoreAttn(num_heads=hq, num_kv_heads=hk, head_dim=d, scale=float(scale))
        _VARLEN.mods[key] = mod
    cu = cu_seqlens.to(device=q.device, dtype=torch.int32)
    psp = SimpleNamespace(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=max_seqlen, max_seqlen_kv=max_seqlen
    )
    out = mod(q.contiguous(), k.contiguous(), v.contiguous(), packed_seq_params=psp)  # [T, hq*dv]
    return out.reshape(T, hq, -1)


def _out_gate_kind(cfg) -> str:
    """The output-gate function this model declares, from the layer table (never a flag)."""
    kinds = {m.out_gate for m, _ in cfg.layers if isinstance(m, Attn)}
    kinds.discard(None)
    if len(kinds) > 1:
        raise ValueError(f"mixed attention out_gate kinds {sorted(kinds)}: the host binds one per model")
    return next(iter(kinds), "none")


def conv_short_native(x: torch.Tensor, w: torch.Tensor, cu_seqlens) -> torch.Tensor:
    """``ops/gdn/gdn_sm90/gdn_ops.gdn_native_conv`` (vLLM ``causal_conv1d_fn``, silu, varlen) -- what the fla
    shim's ``causal_conv1d`` runs for mcore's conv1d under GDN_NATIVE_KERNELS/cpr."""
    from ...ops.gdn import gdn_native_conv

    return gdn_native_conv(x.contiguous(), w.squeeze(1), None, cu_seqlens=cu_seqlens.to(torch.int32), activation="silu")


def gdn_core_native_cpr(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size: int) -> torch.Tensor:
    """Delegate the trainer recurrence and input-layout contract to the GDN family."""
    from ...ops.gdn import gdn_core

    return gdn_core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size)


def silu_mul_megatron(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """mcore ``MLP.forward`` glu (local spec, no fusion): ``activation_func(x_glu) * (x_linear +
    glu_linear_offset)`` with offset 0.0 -- the ``+ 0.0`` is kept (it maps -0.0 to +0.0)."""
    return F.silu(g) * (u + 0.0)


def route_score_fp32(x: torch.Tensor, router_w: torch.Tensor) -> torch.Tensor:
    """Compute router scores with the trainer's deterministic FP32 GEMM, preserving autograd."""
    return torch.mm(x.to(torch.float32).contiguous(), router_w.to(torch.float32).t())


def route_mechanics_megatron(logits: torch.Tensor, spec: MlpSpec, want_scores_full: bool = True) -> RoutingResult:
    """Select sorted top-k experts and normalize their scores using the trainer's softmax."""
    from ...ops.mm.mm_batch_invariant import softmax_batch_invariant

    vals, idx = torch.topk(logits, k=spec.top_k, dim=1, sorted=True)
    probs = softmax_batch_invariant(vals, -1, torch.float32)
    full = softmax_batch_invariant(logits, -1, torch.float32) if want_scores_full else None
    return RoutingResult(indices=idx.to(torch.int32), probs=probs.contiguous(), scores_full=full)


def shared_glu_epilogue(inter: torch.Tensor) -> torch.Tensor:
    """Apply the shared GLU epilogue, preserving the SiLU, zero-offset, and product rounding steps."""
    x_glu, x_linear = torch.chunk(inter, 2, dim=-1)
    return F.silu(x_glu) * (x_linear + 0.0)


def shared_expert_glu(
    x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, *, epilogue=shared_glu_epilogue
) -> torch.Tensor:
    """Compute the shared expert's fused gate/up projection and GLU activation."""
    inter = mm_trainer(x, packed_view(gate, up))
    return epilogue(inter)


def shared_expert_gate_score(x: torch.Tensor, expert_gate: torch.Tensor) -> torch.Tensor:
    """``torch.sigmoid(F.linear(x, gate_weight))`` -> ``[T, 1]`` in ``x.dtype`` (bf16), the shared
    expert's already-rounded gate. Same sharing rule as ``shared_expert_glu``."""
    logits = mm_trainer(x, expert_gate)  # F.linear(x, gate_weight) -> aten::mm chain (N=1, Triton)
    return torch.sigmoid(logits)


def shared_expert_megatron(
    x,
    gate,
    up,
    down,
    expert_gate,
    *,
    row_parallel=row_parallel_trainer,
    glu_epilogue=shared_glu_epilogue,
    tp_copy=_identity,
) -> torch.Tensor:
    """Compute the shared expert and its optional BF16 sigmoid gate with trainer operators."""
    h = shared_expert_glu(tp_copy(x), gate, up, epilogue=glu_epilogue)
    y = row_parallel(h, down)
    if expert_gate is not None:
        y = y * shared_expert_gate_score(x, expert_gate)
    return y


def combine_fixed_order(routed: ExpertOutputs, shared: torch.Tensor | None) -> torch.Tensor:
    """``moe_combine_backward.fused_combine`` (what the trainer's rebound ``unpermute`` runs:
    ascending-expert k-order fp32 sum, no rounding) then mcore ``MoELayer.postprocess``'s
    ``output + shared_expert_output`` (fp32 + bf16 -> fp32). The bf16 round is the residual seam's."""
    from ...ops.moe import fused_combine

    if routed.layout != "permuted":
        raise ValueError(f"combine_fixed_order expects permuted expert rows, got layout {routed.layout!r}")
    T = routed.routing.indices.shape[0]
    from ...ops.moe import build_combine_rows

    rows = build_combine_rows(routed.extra, T, rows=routed.combine_rows)
    out = fused_combine(routed.rows, routed.extra, T, rows=rows)
    if shared is not None:
        out = out + shared
    return out


def residual_add_megatron(h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """mcore ``_bias_dropout_add_func`` (unfused, no bias, p=0): ``x.to(residual.dtype)`` then
    ``residual + x``."""
    if y.dtype != h.dtype:
        y = y.to(h.dtype)
    return h + y


def embed_lookup(ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """mcore ``VocabParallelEmbedding`` at TP=1 == ``F.embedding``."""
    return F.embedding(ids, w)


def head_bf16(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Compute vocabulary-head logits using the trainer's BF16 GEMM."""
    return mm_trainer(h, w)


def log_softmax_rowinv(logits_fp32: torch.Tensor, targets: torch.Tensor | None, temperature: float, *, group=None):
    """Compute sampled-token logprobs using the trainer's fixed log-softmax recipe."""
    from ...ops.logprobs import sampled_logprobs

    if targets is None:
        raise NotImplementedError("the trainer chain is sampled-only; full-vocab logprobs are not bound")
    # The divide is the engines' divide, by a float32 tensor -- see common.stack.temperature_divide.
    logits_fp32 = temperature_divide(logits_fp32, temperature)
    lg = logits_fp32.unsqueeze(0).contiguous()
    tg = targets.unsqueeze(0).contiguous()
    V = lg.shape[-1]
    if group is None:
        world, rank = 1, 0
    else:
        import torch.distributed as dist

        world, rank = dist.get_world_size(group), dist.get_rank(group)
    vs, ve = rank * V, (rank + 1) * V

    def reference() -> torch.Tensor:
        full = lg
        if world > 1:
            import torch.distributed as dist

            parts = [torch.empty_like(lg) for _ in range(world)]
            dist.all_gather(parts, lg, group=group)
            full = torch.cat(parts, dim=-1)
        lp = torch.log_softmax(full, dim=-1)
        return torch.gather(lp, -1, tg.unsqueeze(-1)).squeeze(-1)

    out = sampled_logprobs(
        lg, tg, vocab_start_index=vs, vocab_end_index=ve, group=group, src_dtype=torch.bfloat16, reference=reference
    )
    if out is None:
        raise RuntimeError(
            "selected logprobs provider declined the layout; the trainer chain would have fallen back -- refusing "
            "silently different bits"
        )
    return out.squeeze(0)


@torch.no_grad()
def compute_full_logprobs_for_check(
    logits_fp32: torch.Tensor, temperature: float | torch.Tensor = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the trainer's full `[N, V]` logprob rows and exact fp32 temperature scalar."""
    temperature_fp32 = torch.as_tensor(temperature, dtype=torch.float32, device=logits_fp32.device)
    if temperature_fp32.ndim != 0:
        raise ValueError(f"temperature must be a scalar, got shape={tuple(temperature_fp32.shape)}")
    if not bool(torch.isfinite(temperature_fp32).item()) or not bool((temperature_fp32 > 0.0).item()):
        raise ValueError(f"temperature must be finite and positive, got {float(temperature_fp32.item())!r}")
    tempered = temperature_divide(logits_fp32, temperature_fp32).contiguous()

    from ...ops.logprobs import full_logprobs_for_check

    return full_logprobs_for_check(tempered), temperature_fp32


def compute_full_logprobs_for_check_shard(
    logits_fp32: torch.Tensor,
    temperature: float | torch.Tensor = 1.0,
    *,
    vocab_start_index: int,
    vocab_end_index: int,
    group,
) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's `[N, V_local]` slice of the full logprob rows, plus the exact temperature scalar."""
    temperature_fp32 = torch.as_tensor(temperature, dtype=torch.float32, device=logits_fp32.device)
    if temperature_fp32.ndim != 0:
        raise ValueError(f"temperature must be a scalar, got shape={tuple(temperature_fp32.shape)}")
    if not bool(torch.isfinite(temperature_fp32).item()) or not bool((temperature_fp32 > 0.0).item()):
        raise ValueError(f"temperature must be finite and positive, got {float(temperature_fp32.item())!r}")
    tempered = temperature_divide(logits_fp32, temperature_fp32).contiguous()
    from ...ops.logprobs import full_logprobs_for_check_sharded

    rows = full_logprobs_for_check_sharded(
        tempered, vocab_start_index=vocab_start_index, vocab_end_index=vocab_end_index, group=group
    )
    return rows, temperature_fp32


def lm_head_slice_identity(h: torch.Tensor) -> torch.Tensor:
    """``logprobs.lm_head_slice:identity``: the trainer scores every row, so the slice is the identity."""
    return h


def mm_impl_id() -> str:
    """The REGISTERED `mm` impl this process actually resolved, read off the installed object."""
    try:
        installed = getattr(_mm().matmul_persistent, "_isoexec_cublaslt", False)
        return "cublaslt_pinned" if installed else "triton_batch_invariant"
    except Exception:  # pragma: no cover - the vendored module unimportable: nothing was installed
        return "triton_batch_invariant"


def mla_core_absorbed(q_nope, q_pe, c, k_pe, uk, uv, seq, scale):
    """Trainer binding to the recovered FA3 absorbed forward/unabsorbed backward."""
    from ...ops.mla.fa3 import flash_attn_paged
    from torch.nn.attention import varlen, activate_flash_attention_impl
    from ...ops.mla.absorbed import absorbed_mla
    activate_flash_attention_impl("FA3")
    # Trainer pack metadata is currently GPU-resident. This correctness-first
    # path synchronizes once per call; engine adapters bind their paged core.
    cu = seq.cu_seqlens.tolist()
    lens = tuple(b - a for a, b in zip(cu, cu[1:]))
    return absorbed_mla(q_nope, q_pe, c, k_pe, uk, uv, seq_lens=lens, scale=scale,
                        flash_attn=flash_attn_paged, varlen_attn=varlen.varlen_attn)


def trainer_op_table(cfg: ModelConfig) -> OpTable:
    """The OpTable binding every v1 op id to the production trainer callable."""
    from ...ops.moe import integration as moe_provider

    zc = {"convention": "rms_zero_centered"}
    norm = (
        OpBinding(rms_zero_centered, "eager_zero_centered", pins=zc)
        if cfg.norm == "rms_zero_centered"
        else OpBinding(rms_plain, "eager_torch_rms", pins={"convention": "rms"})
    )
    e = {
        # Read the actual GEMM provider ID so fallback execution is reported accurately.
        "mm": OpBinding(mm_trainer, mm_impl_id(), pins={"provider": "bi.matmul_persistent"}),
        "collectives.row_parallel": OpBinding(
            row_parallel_trainer, "pik_tree", pins={"leaves": PIK_LEAVES, "leaf_dtype": "bf16"}
        ),
        # The K-reduction row_parallel folds with, contracted as a region of its own (the manifest
        # pins its leaves/leaf_dtype). shard() re-binds it to the placement's group at TP>1.
        "collectives.tree_all_reduce": OpBinding(
            tree_all_reduce_trainer, "pik_tree", pins={"leaves": PIK_LEAVES, "leaf_dtype": "bf16"}
        ),
        "norms.rms.pre_attn": norm,
        "norms.rms.pre_mlp": norm,
        "norms.rms.final": norm,
        "norms.qk": OpBinding(rms_zero_centered, "eager_zero_centered", pins=zc),
        "norms.gated_out": OpBinding(
            gated_out_norm_zero_centered, "eager", pins={"convention": "gated_rms_zero_centered"}
        ),
        "rope.apply": OpBinding(
            rope_apply_eager, "eager", pins={"cos_sin_compute_dtype": "fp32", "mul_add_opmath": "bf16_three_rounds"}
        ),
        # Record KV dtype on the attention binding that performs the cache write.
        "attention.core.gqa": OpBinding(
            attention_core_varlen,
            "varlen_custom",
            pins={"num_splits": 1, "flash_impl": "FA3", "kv_dtype": "bf16"},
        ),
        "attention.gate": (
            OpBinding(attention_gate_sigmoid, "compiled_sigmoid_gate_fp32")
            if _out_gate_kind(cfg) == "sigmoid"
            else OpBinding(attention_gate_swish, "eager_swish")
        ),
        "conv.short": OpBinding(conv_short_native, "causal_conv1d_fn"),
        "gdn.core": OpBinding(
            gdn_core_native_cpr, "native_fused_sigmoid", subsumes=("gdn.l2norm", "gdn.gating"), pins={"kernel": "cpr"}
        ),
        "mlp.act": OpBinding(silu_mul_megatron, "eager"),  # see the note on the four below
        "moe.route_score": OpBinding(
            route_score_fp32, "deterministic_fp32_gemm", pins={"router_dtype": "fp32", "boundary_out_dtype": "fp32"}
        ),
        "moe.route_mechanics": OpBinding(route_mechanics_megatron, "deterministic_sorted_topk"),
        "moe.expert_mlp": OpBinding(
            moe_provider.expert_mlp, moe_provider.IMPL,
            pins={"leaves": PIK_LEAVES, "leaf_dtype": "bf16", "act": "cuda_silu_mul_v1"},
        ),
        "moe.shared_expert": OpBinding(shared_expert_megatron, "eager"),
        "moe.combine": OpBinding(
            combine_fixed_order, "pik_leaf_tree", pins={"order": "ascending_expert", "accum": "fp32"}
        ),
        # Use registered implementation IDs so compatibility checks can identify the binding.
        "residual.add.attn": OpBinding(residual_add_megatron, "eager"),
        "residual.add.mlp": OpBinding(residual_add_megatron, "eager"),
        "embed.lookup": OpBinding(embed_lookup, "eager"),
        "logprobs.head": OpBinding(
            head_bf16, "eager", pins={"boundary_out_dtype": "fp32", "gemm_dtype": "bf16", "gemm_region": "mm"}
        ),
        # The eager reference every caller supplies; the arch seam retags it to the selected recipe.
        "logprobs.log_softmax": OpBinding(log_softmax_rowinv, "aten_reference"),
        # A REGISTERED impl at the trainer sites, not an unnamed binding: `common/stack.compute_logits`
        # calls this stage unconditionally, so the trainer reaches the region and owes an entry.
        "logprobs.lm_head_slice": OpBinding(lm_head_slice_identity, "identity"),
    }
    from ...schema import MLA
    if any(isinstance(m, MLA) for m, _ in cfg.layers):
        e["norms.mla"] = OpBinding(rms_plain, "eager_torch_rms", pins={"convention": "rms"})
        e["attention.core.mla"] = OpBinding(mla_core_absorbed, "fa3_absorbed_ns1",
            pins={"num_splits": 1, "flash_impl": "FA3", "kv_dtype": "bf16"})
    routing = {m.routing for _, m in cfg.layers if m.is_moe}
    if routing == {"sigmoid_noaux_bias_select"}:
        from ...common.moe.routing import sigmoid_noaux_bias_select
        e["moe.route_mechanics"] = OpBinding(sigmoid_noaux_bias_select, "sigmoid_noaux_bias_select")
    elif routing - {"softmax_renorm"}:
        raise ValueError(f"mixed or unsupported router mechanics: {routing}")
    # Select the same architecture-specific recipe on both runtimes.
    from ...ops._dispatch import bind_arch_impls

    bind_arch_impls(e, cfg)
    return OpTable(e)


# Build the eager host through the shared trivial-placement path.


def _build_eager_model(
    cfg: ModelConfig,
    weights: str | Mapping[str, torch.Tensor],
    device,
    *,
    table: OpTable | None = None,
    placement=None,
    precision_variant: str = "",
    scoring: str = "contracted",
    checks: bool = True,
) -> Stack:
    """Construct and load an eager model using the shared sharding path."""
    if not _INSTALLED:
        raise RuntimeError("call install_trainer_kernels(model_path) before _build_eager_model")
    from ..parallel import shard, trivial_placement

    table = table if table is not None else trainer_op_table(cfg)
    model = shard(
        build_unified_model(cfg, table),
        placement if placement is not None else trivial_placement(side="trainer", leaves=PIK_LEAVES),
        device=device,
        weights=weights,
    )
    model.load_report = model.shard_report
    # Attach checks after all runtime bindings are final.
    from ...checks.handshake import attach, state_for
    from ...models import precision_for
    from ...models.precision import DEFAULT_VARIANT

    variant = precision_variant or DEFAULT_VARIANT
    if checks:
        attach(
            model,
            state_for(
                host="eager",
                cfg=cfg,
                table=model.ops,
                precision=precision_for(cfg, variant),
                scoring=scoring,
                placement=model.placement if getattr(model, "placement", None) is not None else placement,
                precision_variant=variant,
            ),
        )
    return model


__all__ = [
    "TRAINER_ENV",
    "PIK_LEAVES",
    "apply_trainer_env",
    "install_trainer_kernels",
    "trainer_op_table",
    "mm_trainer",
    "row_parallel_trainer",
    "tree_all_reduce_trainer",
    "shared_glu_epilogue",
    "shared_expert_glu",
    "shared_expert_gate_score",
    "shared_expert_megatron",
    "combine_fixed_order",
    "compute_full_logprobs_for_check",
]
