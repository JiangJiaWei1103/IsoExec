"""Eager host: materialize + load (TP=1 ``shard()``) and the trainer-kernel ``OpTable``.

Every binding below names the production callable the Megatron trainer executes at TP=1 for the
same stage (traced from ``workers/megatron/megatron_worker._isoexec_install`` and the mcore modules
it patches; see the M2 report for the per-stage evidence). Kernels are IMPORTED, never copied; where
the trainer's op is a patch onto a Megatron module, the underlying pure function is called (and,
where none exists, the ~5-line module method body is transcribed here and marked TRANSCRIBED).

THIS HOST IMPORTS NEITHER MEGATRON NOR VLLM. `rope.apply` and `attention.gate` used to reach into
`megatron.core` from inside their bindings -- function-local imports, so the dependency fired on the
FIRST FORWARD rather than at startup, and the A19 reference oracle could not arbitrate a
disagreement without one of the runtimes it arbitrates being installed (kernel-ownership.md §3.2).
Both functions are now vendored under `ops/rope/rope_reference.py` and
`ops/attention/attention_gate.py`, byte for byte, with provenance and a re-diff.

`mm` closed the same way in v4 M1: `matmul_persistent` is read off the VENDORED
`ops/mm/mm_batch_invariant.py` rather than off `vllm.model_executor.layers.batch_invariant`. The two
are the same callable in a process where anything was installed -- `install_mm_cublaslt` /
`install_mm_tiles` rebind the vendored module's attribute and `mm_runtime_seam.install_vendored_mm`
points vLLM's at a proxy that delegates to it -- and where nothing was, the vendored chain is the
one the contract pins. `route_mechanics_megatron`'s fp32 softmax was the LAST remaining borrow: it
called `ops/moe/moe_batch_invariant.softmax_batch_invariant`, which forwarded into vLLM, so this
host -- the reference trainer every gate compares against -- could not be built in a process without
vLLM installed. That symbol is now vendored beside the other eight in
`ops/mm/mm_batch_invariant.py` (kernel-ownership.md §2a), verbatim and with the same per-symbol
sha256 re-diff, so THIS HOST NOW IMPORTS NO RUNTIME AT ALL. `tests/test_host_no_megatron_cpu.py`
holds the static line (no `import vllm` and no `import megatron` anywhere under `runtimes/eager/`)
and `ops/mm/tests/test_softmax_vendor_no_vllm_cpu.py` holds the dynamic one, by building the eager
host in a subprocess where `sys.modules["vllm"] = None` makes every vLLM import raise.

The process-wide installs the trainer performs (batch-invariant aten overrides, cuBLASLt pinned mm
provider, FA3 activation, pik) are done ONCE by ``install_trainer_kernels`` -- explicit, never at
import (A20).
"""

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

# The two op implementations that used to be Megatron imports inside the bindings below. They are
# imported at module level, not lazily like the kernel installs, because they ARE the bindings: a
# host-level wrapper would add a frame and put a function the manifest does not name between
# `record_installs` and the callable it attests. Both are pure torch and import no runtime.
from ...ops.attention.attention_gate import attention_gate_sigmoid, attention_gate_swish
from ...ops.rope.rope_reference import rope_apply_eager
from ...schema import Attn, ModelConfig
from ...schema import Mlp as MlpSpec

# The production trainer flag set at TP=1/EP=1 (== examples/validation/record_oracle_trace.py
# ORACLE_ENV, frozen in the oracle's env.json). Applied with setdefault by install_trainer_kernels.
TRAINER_ENV: dict[str, str] = {
    "ISOEXEC": "1",
    "ISOEXEC_LOCAL_SPEC": "1",
    "ISOEXEC_TE_PRIMITIVES": "1",
    "ISOEXEC_SPLIT_LM_HEAD": "1",
    "ISOEXEC_PIK": "1",
    "ISOEXEC_PIK_FASTLAUNCH": "1",
    "ISOEXEC_MM_CUBLASLT": "1",
    "ISOEXEC_MM_TILES": "1",
    "ISOEXEC_MM_TILES_DECODE_BUCKET": "1",
    "ISOEXEC_MM_FWD_ONLY": "1",
    "ISOEXEC_MM_FWD_ONLY_BMM": "1",
    "ISOEXEC_FUSED_ADD_NORM": "1",
    "ISOEXEC_FUSED_ROPE": "1",
    "ISOEXEC_NATIVE_NORM_MEMO": "1",
    "ISOEXEC_GDN": "1",
    "ISOEXEC_GDN_KERNEL": "cpr",
    "ISOEXEC_GDN_NATIVE_KERNELS": "1",
    "ISOEXEC_GDN_CHUNKED_PREFILL": "1",
    "ISOEXEC_GDN_CPR_MIN_PAGES": "1",
    "ISOEXEC_GDN_CPR_SLEEP": "1",
    "ISOEXEC_GDN_FLA_BACKWARD": "1",
    "ISOEXEC_GDN_ANALYTIC_CONV_BWD": "1",
    "ISOEXEC_GDN_VALIDATE_ONCE": "1",
    "ISOEXEC_GDN_FUSED_OUTNORM": "1",
    "ISOEXEC_GDN_SCORING_FUSED_OUTNORM": "1",
    "ISOEXEC_MOE_ROUTER_O2": "1",
    "ISOEXEC_MOE_PREAMBLE_O12": "1",
    "ISOEXEC_MOE_SHARED_OWNER_FUSION": "1",
    "ISOEXEC_MOE_PIK_FC2": "1",
    "ISOEXEC_MOE_PIK_OWNER_COMBINE": "1",
    "ISOEXEC_MOE_FC2_INGEMM": "1",
    "ISOEXEC_MOE_FUSED_COMBINE": "1",
    "ISOEXEC_MOE_FUSED_COMBINE_TRAINER": "1",
    "ISOEXEC_MOE_FUSED_LEAFCOMBINE": "1",
    "ISOEXEC_MOE_FUSED_BLOCKMAP": "1",
    "ISOEXEC_MOE_FUSED_EPILOGUE": "1",
    "ISOEXEC_MOE_INDEXED_BMM": "1",
    "ISOEXEC_MOE_FLAT_STAGE": "1",
    "ISOEXEC_MOE_COMBINE_SORT": "1",
    "ISOEXEC_MOE_CHUNK_SORT": "1",
    "ISOEXEC_MOE_COMBINE_FOLD_ROUND": "1",
    "ISOEXEC_MOE_A2A_BF16_WIRE": "1",
    "ISOEXEC_EXACT_VOCAB_PIPELINE": "1",
    "ISOEXEC_EXACT_SAMPLED_LOGPROBS": "1",
    "ISOEXEC_SCORING_LOGITS_BF16": "1",
    "ISOEXEC_LOGPROB_GATHER_BF16_WIRE": "1",
    "ISOEXEC_LOGPROB_BWD_REDUCED_COMM": "1",
    "VLLM_BATCH_INVARIANT": "1",
}

PIK_LEAVES = 8  # ISOEXEC_PIK_LEAVES default; the fc2 leaf count at ETP=1 (== leaves // etp)

_INSTALLED: dict[str, Any] = {}


# ======================================================================================================
# process-wide installs (what MegatronPolicyWorkerBase._isoexec_install does, minus the Megatron module)
# ======================================================================================================


def apply_trainer_env(model_path: str | None) -> dict[str, str]:
    """``setdefault`` the production flag set (import-time readers such as the fla shim and
    ``moe_batched_experts`` consult it) and the model path the mm census derives shapes from."""
    applied = {}
    for k, v in TRAINER_ENV.items():
        os.environ.setdefault(k, v)
        applied[k] = os.environ[k]
    if model_path is not None:
        os.environ.setdefault("ISOEXEC_MODEL_PATH", model_path)
        applied["ISOEXEC_MODEL_PATH"] = os.environ["ISOEXEC_MODEL_PATH"]
    return applied


def install_trainer_kernels(model_path: str | None = None) -> dict[str, Any]:
    """Perform the trainer's process-wide kernel installs once and return what was installed.

    Order mirrors the worker: MoE deterministic mm/addmm overrides -> (vLLM) batch-invariant mode +
    bmm scope -> cuBLASLt pinned provider (census from ``model_path``) -> FA3 activation -> pik.
    """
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
    from ...ops.moe.moe_batch_invariant import _install_moe_matmul_invariance

    rec: dict[str, Any] = {"env": applied}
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
    _INSTALLED.update(rec)
    return dict(rec)


# ======================================================================================================
# bindings -- one callable per op id, each naming the production callable it is
# ======================================================================================================


def _mm():
    """The VENDORED batch-invariant GEMM module (``ops/mm/mm_batch_invariant.py``).

    ``matmul_persistent`` is read off this module, not off vLLM's: the installers
    (``install_mm_cublaslt``, ``install_mm_tiles``) rebind ``V.matmul_persistent`` and
    ``mm_runtime_seam.install_vendored_mm`` then points vLLM's own ``bi.matmul_persistent`` at a
    proxy that delegates here, so the two are the same callable once anything is installed -- and
    when nothing is, this is the chain the contract pins rather than upstream's copy of it. Reading
    it here is what lets the reference oracle import no vLLM at all.
    """
    from ...ops.mm import mm_batch_invariant as V

    return V


def _identity(x):
    """The default of the ``tp_copy`` seam: what a TP=1 placement and every engine leave in place."""
    return x


class _MmFn(torch.autograd.Function):
    """Forward: the trainer's ``aten::mm`` forward owner (``bi.matmul_persistent`` after
    ``install_mm_cublaslt`` rebinds it: pinned cuBLASLt for admitted (K,N) bf16 shapes, else vLLM's
    stock Triton ``matmul_kernel_persistent``). Backward: plain cuBLAS, as ``mm_fwd_scope`` routes
    real backward GEMMs (the backward tier is uncontracted)."""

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
    """``collectives.tree_all_reduce`` at TP=1: ``pik.allreduce.tree_all_reduce``, the fixed balanced
    binary tree ``row_parallel_trainer`` folds its leaf partials with (and the reduction every other
    leaf-tree GEMM in this table shares).

    At ``world == 1`` the root IS the partial -- pik short-circuits the transport, not the tree: the
    combine order is the same G-leaf tree at every TP dividing G, which is exactly the claim the
    profile's TP-invariance domain rests on. Binding it here (rather than leaving the region
    implicit inside ``row_parallel_trainer``) is what lets a host ATTEST the reduction the contract
    names as its own region."""
    from ...ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    from pik.allreduce import (
        tree_all_reduce,  # type: ignore  # vendored pik, registered by ensure_pik()
    )

    return tree_all_reduce(partial, group=group)


def rms_zero_centered(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """``ZeroCenteredTorchRMSNorm.forward`` (ops/norms/zero_centered_norm.py): the trainer's
    input/pre-mlp/final norms and (per head) q/k norms."""
    return F.rms_norm(x, (x.shape[-1],), None, eps) * (1.0 + w)



def rms_plain(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """The registered plain-gamma torch RMSNorm convention."""
    return F.rms_norm(x, (x.shape[-1],), w, eps)


def gated_out_norm_zero_centered(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """TRANSCRIBED from ``gdn_fla_shim._eager_apply_gated_norm``, the trainer's rebind of mcore
    ``GatedDeltaNet._apply_gated_norm`` (deleted with the shim in v4 M1; this transcription is now
    the definition), with ``out_norm`` = ``ZeroCenteredTorchRMSNorm(value_head_dim)``:
    ``rms_norm * (1+w)`` (bf16), ``* silu(gate.float())`` (fp32), one bf16 round; -> [T, hv*dv]."""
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
    """The output-gate function this model declares, from the layer table (never a flag).

    Every softmax layer of a Qwen3.5/3.6 checkpoint declares the same gate; a table that mixed them
    would need a per-layer binding, so mixing REFUSES rather than binding the first one silently.
    """
    kinds = {m.out_gate for m, _ in cfg.layers if isinstance(m, Attn)}
    kinds.discard(None)
    if len(kinds) > 1:
        raise ValueError(f"mixed attention out_gate kinds {sorted(kinds)}: the host binds one per model")
    return next(iter(kinds), "none")


def conv_short_native(x: torch.Tensor, w: torch.Tensor, cu_seqlens) -> torch.Tensor:
    """``ops/gdn/gdn_ops.gdn_native_conv`` (vLLM ``causal_conv1d_fn``, silu, varlen) -- what the fla
    shim's ``causal_conv1d`` runs for mcore's conv1d under GDN_NATIVE_KERNELS/cpr."""
    from ...ops.gdn.gdn_ops import gdn_native_conv

    return gdn_native_conv(x.contiguous(), w.squeeze(1), None, cu_seqlens=cu_seqlens.to(torch.int32), activation="silu")


def gdn_core_native_cpr(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size: int) -> torch.Tensor:
    """``ops/gdn/gdn_ops.gdn_native_cpr`` (the fla shim's ``chunk_gated_delta_rule`` target under
    GDN_KERNEL=cpr): l2norm + sigmoid/softplus gating in-kernel (fp32), chunked CPR with fp32 state.
    Inputs in mcore's layout: q/k GQA-expanded to hv, ``[1, T, hv, d]``; alpha/beta raw ``[1, T, hv]``."""
    from ...ops.gdn.gdn_ops import fla_chunk_size, gdn_native_cpr

    if int(fla_chunk_size()) != int(chunk_size):
        raise ValueError(f"GDN.chunk_size {chunk_size} != the kernel's pinned chunk {fla_chunk_size()}")
    T, hk, dk = q.shape
    hv = v.shape[1]
    rep = hv // hk
    if rep > 1:
        q = q.repeat_interleave(rep, dim=1)
        k = k.repeat_interleave(rep, dim=1)
    o = gdn_native_cpr(
        q.unsqueeze(0).contiguous(),
        k.unsqueeze(0).contiguous(),
        v.unsqueeze(0).contiguous(),
        alpha.unsqueeze(0).contiguous(),
        beta.unsqueeze(0).contiguous(),
        A_log,
        dt_bias,
        cu_seqlens=cu_seqlens.to(torch.int32),
    )
    return o.squeeze(0)


def silu_mul_megatron(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """mcore ``MLP.forward`` glu (local spec, no fusion): ``activation_func(x_glu) * (x_linear +
    glu_linear_offset)`` with offset 0.0 -- the ``+ 0.0`` is kept (it maps -0.0 to +0.0)."""
    return F.silu(g) * (u + 0.0)


def route_score_fp32(x: torch.Tensor, router_w: torch.Tensor) -> torch.Tensor:
    """mcore ``TopKRouter.gating``: ``torch.mm(x.float(), w.float().t())`` -> the trainer's ``aten::mm``
    owner -> ``mm_fwd_scope`` -> ``bi.mm_batch_invariant`` -> ``matmul_persistent`` (fp32 Triton config;
    cuBLASLt is bf16-only). Called through ``torch.mm`` so AUTOGRAD is kept (the aten-level override sits
    under autograd; the backward GEMMs fall through to cuBLAS like every other ``mm``): calling the Triton
    kernel as a plain function left the router weights OUT of the graph -- they never received a gradient
    (found by the M6 host's A42 participation monitor). Forward bits are identical (M2 diagnostic: explicit
    ``bi.matmul_persistent`` == the ``torch.mm`` override, bitwise)."""
    return torch.mm(x.to(torch.float32).contiguous(), router_w.to(torch.float32).t())


def route_mechanics_megatron(logits: torch.Tensor, spec: MlpSpec, want_scores_full: bool = True) -> RoutingResult:
    """mcore ``topk_routing_with_score_function`` (softmax, pre_softmax=False) under IsoExec's
    ``_make_sorted_topk_routing``: ``torch.topk(logits, k, dim=1, sorted=True)`` then
    ``torch.softmax(scores, -1, dtype=fp32)`` -> ``softmax_batch_invariant`` (the aten override the
    trainer has installed; reached through ``ops/moe/moe_batch_invariant``, which owns the borrow).
    ``scores_full`` (aux) by the same decomposition."""
    from ...ops.mm.mm_batch_invariant import softmax_batch_invariant

    vals, idx = torch.topk(logits, k=spec.top_k, dim=1, sorted=True)
    probs = softmax_batch_invariant(vals, -1, torch.float32)
    full = softmax_batch_invariant(logits, -1, torch.float32) if want_scores_full else None
    return RoutingResult(indices=idx.to(torch.int32), probs=probs.contiguous(), scores_full=full)


def expert_mlp_batched(
    x: torch.Tensor, routing: RoutingResult, gate_up: torch.Tensor, down: torch.Tensor, *, n_leaves: int = PIK_LEAVES
) -> ExpertOutputs:
    """The trainer's routed-expert path at TP=1/EP=1, calling the production functions:

    ``n_leaves`` is the seam ``runtimes/parallel.py::shard()`` fills at ETP>1 (``G // ETP`` leaves of
    the local fc2 K-shard; the cross-rank tree is added outside); the default is the ETP=1 fold.

    * dispatch index build + permute: ``moe_fused_permute.route_to_permuted_rows``
      (``compact_route_positions`` / ``permute_rows(..., emit_combine_rows=True)`` -- what
      ``install_fused_permute`` rebinds mcore's ``permute`` to -- with the probs gathered as
      ``_fused_permute`` does). Shared with the engine's ``fused`` impl, which runs the same
      prologue and differs only in the GEMM pair below;
    * TRANSCRIBED fixed-capacity tile staging of ``moe_batched_experts._batched_experts_forward``
      (static-decode branch, FLAT_STAGE; pure index arithmetic);
    * fc1 ``moe_indexed_bmm.indexed_bmm`` (vLLM batch-invariant bmm, expert stack indexed in-kernel);
    * the verbatim mcore epilogue ``silu(x_glu) * (x_linear + 0.0)``, ``(inter * probs).to(bf16)``
      (probs PRE-fc2);
    * fc2 ``moe_batched_experts._leaftree_fc2`` (owner: the in-GEMM pik-fc2 leaf tree, 8 fp32 leaves);
    * the ``[R, H]`` fp32 expert-order rows handed to the combine.
    """
    from ...ops.moe import moe_batched_experts as mbe
    from ...ops.moe.moe_fused_permute import route_to_permuted_rows

    T, k = routing.indices.shape
    E, twoI, H = gate_up.shape
    dev = x.device
    R = T * k
    # The region prologue, shared verbatim with the engine's `fused` impl -- one transcription of
    # the dispatch index build, so the two impls of `moe.expert_mlp` cannot drift in it.
    permuted, permuted_probs, counts, sorted_indices, combine_rows = route_to_permuted_rows(x, routing, E)

    # ---- staging (TRANSCRIBED from _batched_experts_forward, static-decode branch) ----
    cap, _ = mbe._tile_cap(R, E)
    cu = torch.zeros(E + 1, device=dev, dtype=torch.long)
    cu[1:] = counts.cumsum(0)
    ridx = torch.arange(R, device=dev)
    tok_expert = torch.searchsorted(cu[1:], ridx, right=True).clamp_(max=E - 1)
    off = ridx - cu[tok_expert]
    if not (mbe._STATIC_DECODE and R <= mbe._STATIC_MAX_ROWS):
        raise RuntimeError("eager host transcribes the static-decode staging branch only")
    # `ceil(R/cap) + min(R, E)`: only an expert that received a row costs a partial tile, and at most
    # min(R, E) can have. Transcribed from `_batched_experts_forward`, which carries the argument.
    n_tiles = -(-R // cap) + min(R, E)
    n_tiles_e = (counts + cap - 1) // cap
    tile_cu = torch.zeros(E + 1, device=dev, dtype=torch.long)
    tile_cu[1:] = n_tiles_e.cumsum(0)
    tile_idx = tile_cu[tok_expert] + off // cap
    row_idx = off % cap
    tile_expert = torch.searchsorted(tile_cu[1:], torch.arange(n_tiles, device=dev), right=True).clamp_(max=E - 1)
    if not mbe._FLAT_STAGE:
        raise RuntimeError("eager host expects ISOEXEC_MOE_FLAT_STAGE=1 (the production flag set)")
    flat = mbe._flat_tile_offsets(tile_idx, row_idx, cap)
    xp_flat = permuted.new_zeros(n_tiles * cap, H)
    xp_flat.index_copy_(0, flat, permuted)
    xp = xp_flat.view(n_tiles, cap, H)
    pp_flat = permuted_probs.new_zeros(n_tiles * cap)
    pp_flat.index_copy_(0, flat, permuted_probs)
    pp = pp_flat.view(n_tiles, cap)

    # ---- the bmm pair + epilogue (== _batched_experts_gemm) ----
    w1 = gate_up.transpose(1, 2)  # [E, H, 2I]
    w2 = down.transpose(1, 2)  # [E, I, H]
    from ...ops.moe.moe_indexed_bmm import indexed_bmm, indexed_bmm_ready

    use_indexed = indexed_bmm_ready(dev)
    # n_leaves == _fc2_n_leaves(): PIK_LEAVES at ETP=1, G // ETP when shard() hands it down
    per_tile = max(cap * H, w1.shape[1] * w1.shape[2], cap * w1.shape[2])
    tiles_per_chunk = max(1, mbe._BMM_MAX_ELEMS // max(1, per_tile))
    outs = []
    for s in range(0, n_tiles, tiles_per_chunk):
        e = min(s + tiles_per_chunk, n_tiles)
        if use_indexed:
            inter = indexed_bmm(xp[s:e], w1, tile_expert[s:e])
        else:
            inter = torch.ops.aten.bmm(xp[s:e], w1[tile_expert[s:e]])
        x_glu, x_linear = torch.chunk(inter, 2, dim=-1)
        inter = F.silu(x_glu) * (x_linear + 0.0)
        original_dtype = inter.dtype
        inter = inter * pp[s:e].unsqueeze(-1)
        inter = inter.to(original_dtype)
        outs.append(mbe._leaftree_fc2(inter, None, n_leaves, w2_stack=w2, idx=tile_expert[s:e]))
    out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)
    output_local = out.reshape(n_tiles * cap, out.shape[-1]).index_select(0, flat)  # [R, H] fp32, expert order
    return ExpertOutputs(
        rows=output_local, layout="permuted", routing=routing, extra=sorted_indices, combine_rows=combine_rows
    )


def shared_glu_epilogue(inter: torch.Tensor) -> torch.Tensor:
    """mcore ``MLP.forward``'s glu closure at ``glu_linear_offset`` 0.0 over the fc1 output ``[T, 2F]``:
    ``silu(x_glu) * (x_linear + 0.0)`` -- three ATen roundings (silu, the offset add, the product).
    The ``+ 0.0`` is kept: it maps -0.0 to +0.0. This is the ``epilogue`` seam's eager value; the
    engine hands ``shared_expert_glu`` the one-launch twin (``moe_preamble_o12.engine_shared_glu_epilogue``),
    admitted per width by a bit compare against THIS function."""
    x_glu, x_linear = torch.chunk(inter, 2, dim=-1)
    return F.silu(x_glu) * (x_linear + 0.0)


def shared_expert_glu(
    x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, *, epilogue=shared_glu_epilogue
) -> torch.Tensor:
    """The shared expert's fc1 + glu epilogue: fused fc1 GEMM over the bind-time ``[gate|up]`` view
    (``mm``), then ``epilogue`` (``shared_glu_epilogue`` by default). ONE transcription, shared by
    ``shared_expert_megatron`` and the engine's owner-combine twin (``engine_shared_expert_owner``),
    so the two cannot drift in the half of the region that is not the K-reduction."""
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
    """Stock mcore ``SharedExpertMLP.forward`` at TP=1: fused fc1 GEMM over the bind-time
    ``[gate|up]`` view (``mm``), the glu epilogue, fc2 through pik row-parallel, then
    ``output * torch.sigmoid(F.linear(x, gate_weight))`` in bf16. ``row_parallel`` is the seam
    ``shard()`` fills at TP>1 with the group-bound ``collectives.row_parallel`` callable;
    ``glu_epilogue`` the seam the engine table fills with the admitted one-launch glu.

    ``tp_copy`` is the third seam, and it is on the fc1 input ONLY. fc1 is column-parallel, so this
    rank's ``dx`` through it is a partial and needs the TP SUM. The GATE GEMM is not: its weight is
    replicated (``[1, H]``, no ShardAxis), so ``dx`` through it is already complete, and wrapping the
    raw ``x`` a second time would double-count that term. ``shard()`` fills this seam on a TRAINER
    placement only."""
    h = shared_expert_glu(tp_copy(x), gate, up, epilogue=glu_epilogue)
    y = row_parallel(h, down)
    if expert_gate is not None:
        y = y * shared_expert_gate_score(x, expert_gate)
    return y


def combine_fixed_order(routed: ExpertOutputs, shared: torch.Tensor | None) -> torch.Tensor:
    """``moe_combine_backward.fused_combine`` (what the trainer's rebound ``unpermute`` runs:
    ascending-expert k-order fp32 sum, no rounding) then mcore ``MoELayer.postprocess``'s
    ``output + shared_expert_output`` (fp32 + bf16 -> fp32). The bf16 round is the residual seam's."""
    from ...ops.moe.moe_combine_backward import fused_combine

    if routed.layout != "permuted":
        raise ValueError(f"combine_fixed_order expects permuted expert rows, got layout {routed.layout!r}")
    T = routed.routing.indices.shape[0]
    from ...ops.moe.moe_combine_kernel import build_combine_rows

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
    """``logprobs.head``: the lm head GEMM (``ColumnParallelLinear`` -> ``aten::mm`` chain) in bf16.

    A36 FREEZES ``boundary_out_dtype="fp32"`` on this region, and that is satisfied: the region's
    boundary is where the logits reach ``logprobs.log_softmax``, and every host widens there --
    ``common/stack.compute_logits`` returns ``head_output(h).to(fp32)``; the vLLM and SGLang wrappers
    return ``gather_vocab(local, group).to(fp32)``; the Megatron host widens unless
    SCORING_LOGITS_BF16 defers it to ``ChunkedDistributedLogprob``, which widens per chunk.

    A36 does NOT ask for an fp32 head GEMM, and nothing in the reference stack has ever run one:
    * mcore's ``fp32_output`` is a ``Float16Module.forward`` keyword that applies
      ``float16_to_fp32`` to an ALREADY-bf16 output -- an exact widening, which is why
      ISOEXEC_SCORING_LOGITS_BF16 is classified DEPLOYMENT ("moves WHERE an exact widening
      happens, not whether it happens");
    * vLLM's ``head_dtype: float32`` is refused for generative runners in the pinned wheel
      ("currently only supports pooling models"); its ``LogitsProcessor._get_logits`` runs the head
      in model dtype and the sampler widens;
    * the A19 reference oracle itself binds this region as ``ref.head_bf16``
      (``common/reference.ref_head`` -> ``ref_mm``).
    So the GEMM dtype is an INTERIOR fact of the region and rides the ``gemm_dtype`` pin; the
    contract's frozen ``boundary_out_dtype`` describes what leaves it."""
    return mm_trainer(h, w)


def log_softmax_rowinv(logits_fp32: torch.Tensor, targets: torch.Tensor | None, temperature: float, *, group=None):
    """``ops/logprobs/rowinv.rowinv_sampled_logprobs`` (G=8, BLOCK=4096, Kahan fp32) -- the trainer's
    logprob chain at TP=1 (``model_utils._ix_try_rowinv_logprobs``, one chunk when T <= 1024).
    ``logits`` are the fp32 upcast of the bf16 head output: rowinv widens bf16 to fp32 itself, so the
    kernel input bits are identical. Returns per-token logprobs [T] fp32 (target = next token).
    ``group`` is the seam ``shard()`` fills at TP>1: ``logits`` are then this rank's contiguous vocab
    shard and the chain runs its leaf tree over the group (the probe's reference gathers the full row)."""
    from ...ops.logprobs.rowinv import rowinv_sampled_logprobs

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

    out = rowinv_sampled_logprobs(
        lg, tg, vocab_start_index=vs, vocab_end_index=ve, group=group, src_dtype=torch.bfloat16, reference=reference
    )
    if out is None:
        raise RuntimeError(
            "rowinv declined the layout; the trainer chain would have fallen back -- refusing silently different bits"
        )
    return out.squeeze(0)


@torch.no_grad()
def compute_full_logprobs_for_check(
    logits_fp32: torch.Tensor, temperature: float | torch.Tensor = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the trainer's full ``[N, V]`` logprob rows and exact fp32 temperature scalar.

    This check-only TP=1 seam is intentionally distinct from sampled ``compute_logprobs``. It
    reuses the production temperature expression, then asks rowinv's read-only observer to evaluate
    the already-tempered rows. The returned scalar is the exact tensor handed to
    ``temperature_divide``; the comparison artifact derives its integer bits from this producer
    value instead of reconstructing them from caller metadata.
    """
    temperature_fp32 = torch.as_tensor(temperature, dtype=torch.float32, device=logits_fp32.device)
    if temperature_fp32.ndim != 0:
        raise ValueError(f"temperature must be a scalar, got shape={tuple(temperature_fp32.shape)}")
    if not bool(torch.isfinite(temperature_fp32).item()) or not bool((temperature_fp32 > 0.0).item()):
        raise ValueError(f"temperature must be finite and positive, got {float(temperature_fp32.item())!r}")
    tempered = temperature_divide(logits_fp32, temperature_fp32).contiguous()

    from ...ops.logprobs.rowinv import rowinv_full_logprobs_for_check

    return rowinv_full_logprobs_for_check(tempered), temperature_fp32


def compute_full_logprobs_for_check_shard(
    logits_fp32: torch.Tensor,
    temperature: float | torch.Tensor = 1.0,
    *,
    vocab_start_index: int,
    vocab_end_index: int,
    group,
) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's ``[N, V_local]`` slice of the full logprob rows, plus the exact temperature scalar.

    The TP>1 counterpart of :func:`compute_full_logprobs_for_check`: the same production temperature
    expression, then rowinv's sharded read-only observer (global normalizer, local subtraction).
    """
    temperature_fp32 = torch.as_tensor(temperature, dtype=torch.float32, device=logits_fp32.device)
    if temperature_fp32.ndim != 0:
        raise ValueError(f"temperature must be a scalar, got shape={tuple(temperature_fp32.shape)}")
    if not bool(torch.isfinite(temperature_fp32).item()) or not bool((temperature_fp32 > 0.0).item()):
        raise ValueError(f"temperature must be finite and positive, got {float(temperature_fp32.item())!r}")
    tempered = temperature_divide(logits_fp32, temperature_fp32).contiguous()
    from ...ops.logprobs.rowinv import rowinv_full_logprobs_for_check_sharded

    rows = rowinv_full_logprobs_for_check_sharded(
        tempered, vocab_start_index=vocab_start_index, vocab_end_index=vocab_end_index, group=group
    )
    return rows, temperature_fp32


def lm_head_slice_identity(h: torch.Tensor) -> torch.Tensor:
    """``logprobs.lm_head_slice:identity``: the trainer scores every row, so the slice is the identity."""
    return h


def mm_impl_id() -> str:
    """The REGISTERED ``mm`` impl this process actually resolved, read off the installed object.

    ``install_mm_cublaslt`` REPLACES the vendored ``matmul_persistent`` with a wrapper that runs the pinned
    non-split-K cuBLASLt provider on the admitted (K,N) bf16 shapes and falls through to vLLM's
    stock Triton kernel everywhere else -- which is exactly what ``ops/mm/_register.py`` declares
    ``cublaslt_pinned`` to BE, so the fallthrough is inside that impl and not a second one. When the
    install did not happen (flag off, extension unbuildable, every shape dropped fail-closed) the
    process runs pure Triton and owes the OTHER registered id.

    The wrapper stamps ``_isoexec_cublaslt`` on itself, so this is a LIVE PREDICATE over the
    installed callable rather than a literal on the declaration -- the independence the
    ``fingerprint:mm:*`` exemption asked for as its removal condition. A process whose precision
    variant selected ``cublaslt_pinned`` but whose install failed now REFUSES instead of attesting
    a provider it does not run."""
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
    zc = {"convention": "rms_zero_centered"}
    norm = (
        OpBinding(rms_zero_centered, "eager_zero_centered", pins=zc)
        if cfg.norm == "rms_zero_centered"
        else OpBinding(rms_plain, "eager_torch_rms", pins={"convention": "rms"})
    )
    e = {
        # The impl id is READ off the installed provider (mm_impl_id), never written down here: the
        # two registered `mm` impls are selected by whether install_mm_cublaslt succeeded, and a
        # literal could attest cuBLASLt in a process running Triton.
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
        # `kv_dtype` is pinned here for the same reason the engine's PagedAttentionBinding pins it:
        # A36 puts the KV dtype on the `attention.core.*` ENTRY because the KV write lives inside
        # the attention binding rather than being a stage of its own. The trainer has no paged
        # cache, but it has the k/v this kernel reads, and they are bf16. Without the pin the
        # trainer's record answered "nothing" to a constant the contract pins, which is a
        # disagreement -- it was the sole content of the `attention.core.gqa:trainer_*` exemption.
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
        # `batched_bmm` IS the pik-fc2 path: its registered schedule declares "under
        # ISOEXEC_MOE_PIK_FC2 the fc2 bmm reduces the moe_intermediate as a fixed fp32 leaf
        # tree (leaves=8)". The "+pik_fc2_ingemm" suffix named no registered impl and so could
        # never match the manifest; the leaf plan it was trying to say is in the pins, which is
        # where `parallel.validate_placement` already reads it from.
        "moe.expert_mlp": OpBinding(
            expert_mlp_batched,
            "batched_bmm",
            pins={"leaves": PIK_LEAVES, "leaf_dtype": "fp32", "act": "silu_mul@1"},
        ),
        "moe.shared_expert": OpBinding(shared_expert_megatron, "eager"),
        "moe.combine": OpBinding(
            combine_fixed_order, "pik_leaf_tree", pins={"order": "ascending_expert", "accum": "fp32"}
        ),
        # The impl id is the REGISTERED one, never a description of the callable: it is compared
        # by string equality against the manifest, and `ops/*/_register.py` declares exactly one
        # impl for each of these three ops -- "eager". `bias_dropout_add_unfused` /
        # `eager_shared_mlp` / `F.embedding` name no impl any op registers, so the attestation
        # could never match the contract, on either side, for any deployment.
        "residual.add.attn": OpBinding(residual_add_megatron, "eager"),
        "residual.add.mlp": OpBinding(residual_add_megatron, "eager"),
        "embed.lookup": OpBinding(embed_lookup, "eager"),
        "logprobs.head": OpBinding(
            head_bf16, "eager", pins={"boundary_out_dtype": "fp32", "gemm_dtype": "bf16", "gemm_region": "mm"}
        ),
        "logprobs.log_softmax": OpBinding(
            log_softmax_rowinv, "rowinv_leaftree", pins={"leaves": 8, "block": 4096, "accum": "kahan_fp32"}
        ),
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
    from ...core.arch import ARCH
    if ARCH == "sm90" and routing:
        from ...ops.moe_sm90.integration import expert_mlp

        e["moe.expert_mlp"] = OpBinding(
            expert_mlp, "cuda_wgmma_v1",
            pins={"leaves": PIK_LEAVES, "leaf_dtype": "bf16", "act": "cuda_silu_mul_v1"},
        )
    return OpTable(e)


# ======================================================================================================
# the eager model == shard() at the trivial placement
# ======================================================================================================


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
    """Meta-construct, bind the trainer OpTable, and run the ONE shard transform at the trivial
    placement: ``shard(model, trivial_placement(side="trainer"), device, weights)``.

    ``placement`` overrides the trivial one. It exists because two gates (``gate_tensor_parallel``,
    ``gate_ep``) were already writing this function's three-line body out by hand in order to pass a
    TP>1 / EP>1 placement to the same composition -- the same ``build_unified_model``, the same
    ``trainer_op_table``, the same ``shard()``. A parameter is cheaper than a third transcription;
    ``placement=None`` is byte-for-byte the call this function always made.

    ``weights`` is a safetensors path/dir or an HF-keyed state dict. This host used to carry its own
    ``materialize_and_load`` -- a second transcription of the dialect map, the packing recipes and
    the value transforms, asserted to be bit-identical to ``shard()`` at TP=1 by a comment. It is
    the same code now, so it cannot drift: ``shard()``'s reader reads whole tensors at the trivial
    placement (every ``LocalSpec`` has ``dim is None`` or a full-extent range), applies the same
    ``fp32 - 1.0`` transform and the same cast, and attaches the same packing hook.
    ``install_trainer_kernels`` must have run."""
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
    # THE END OF INSTALL (see the Megatron host's twin). The eager host is the reference oracle, so
    # its state is what a gate compares an engine's handshake AGAINST: `check(engine, handshake(oracle))`
    # is the whole of gate_vllm_engine/gate_sglang_engine's composition half.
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
