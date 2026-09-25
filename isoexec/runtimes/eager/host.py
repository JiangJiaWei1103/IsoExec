"""Eager reference host using the trainer operators and shared weight-loading rules."""

from __future__ import annotations

import os
from typing import Any, Mapping

import torch

from ...common import Stack, build_unified_model
from ...core.bindings import OpBinding, OpTable
from ...ops.logprobs.temperature import temperature_divide

# Resolve shared operator implementations without importing Megatron into bindings.
#
# Every callable below is now DEFINED beside the family that owns its op id (migration step 2,
# ``docs/nn-component-api.md`` section 9). A host is where a table is assembled, not where
# arithmetic lives, and ``nn -> runtimes`` is a forbidden edge with no exemption -- so an
# implementation stated here was one the component tier provably could not resolve. The names are
# re-exported unchanged, so every existing importer of this module keeps working.
from ...ops.attention.attention_gate import attention_gate_sigmoid, attention_gate_swish
from ...ops.attention.mla_trainer import mla_core_absorbed
from ...ops.attention.rope import rope_apply_eager
from ...ops.attention.varlen_core import attention_core_varlen
from ...ops.collectives.trainer import row_parallel_trainer, tree_all_reduce_trainer
from ...ops.embed.eager import embed_lookup
from ...ops.gdn.trainer import conv_short_native, gdn_core_native_cpr
from ...ops.logprobs.eager import head_bf16, lm_head_slice_identity, log_softmax_rowinv
from ...ops.mlp.eager import silu_mul_megatron
from ...ops.mm.trainer import mm_impl_id, mm_trainer
from ...ops.moe.eager import (
    combine_fixed_order,
    route_mechanics_megatron,
    route_score_fp32,
    shared_expert_gate_score,
    shared_expert_glu,
    shared_expert_megatron,
    shared_glu_epilogue,
)
from ...ops.norms.eager import gated_out_norm_zero_centered, rms_plain, rms_zero_centered
from ...ops.residual.eager import residual_add_megatron
from ...schema import Attn, ModelConfig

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


def pik_leaves() -> int:
    """G, read off the plan the forward actually folds with (``pik_tp_invariant.get_plan()``).

    The bindings below used to declare the CONSTANT :data:`PIK_LEAVES` while
    ``row_parallel_trainer`` ran ``get_plan()``, which is built from ``ISOEXEC_PIK_LEAVES``. Set
    that variable to 16 and both peers' ``collectives.row_parallel`` / ``collectives.tree_all_reduce``
    inputs still said ``leaves=8`` while the arithmetic was G=16 -- a handshake that matched on a
    number neither side was using, which is the one failure mode the declared-input mechanism exists
    to make impossible. ``leaves`` is an input because the CALLER chooses it, so the caller has to
    read it back from the object it chose with, not from the default it usually leaves alone.

    Digest-neutral in the default environment: with ``ISOEXEC_PIK_LEAVES`` unset ``get_plan()``
    builds ``num_leaves == PIK_LEAVES == 8`` and every pin keeps the value it had.
    """
    from ...ops.collectives.pik_tp_invariant import get_plan

    return int(get_plan().num_leaves)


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
    rec: dict[str, Any] = {"env": applied}
    # Memoize only the device-derived part of normalization admission; preserve kernel selection.
    from ...ops.norms import install_native_rmsnorm_memo

    rec["native_norm_memo"] = bool(install_native_rmsnorm_memo())
    from ...ops.moe import moe_batch_invariant as _mbi

    _mbi._install_moe_matmul_invariance()  # aten::mm / aten::addmm -> mm_fwd_scope (returns None)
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


def _out_gate_kind(cfg) -> str:
    """The output-gate function this model declares, from the layer table (never a flag)."""
    kinds = {m.out_gate for m, _ in cfg.layers if isinstance(m, Attn)}
    kinds.discard(None)
    if len(kinds) > 1:
        raise ValueError(f"mixed attention out_gate kinds {sorted(kinds)}: the host binds one per model")
    return next(iter(kinds), "none")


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


def trainer_op_table(cfg: ModelConfig) -> OpTable:
    """The OpTable binding every v1 op id to the production trainer callable."""
    from ...ops.moe import integration as moe_provider

    zc = {"convention": "rms_zero_centered"}
    norm = (
        OpBinding(rms_zero_centered, "eager_zero_centered", pins=zc)
        if cfg.norm == "rms_zero_centered"
        else OpBinding(rms_plain, "eager_torch_rms", pins={"convention": "rms"})
    )
    # Every leaf-plan pin below is read off the plan the kernels fold with, never off the default
    # constant: the declared input has to be the one that executes (see ``pik_leaves``).
    leaves = pik_leaves()
    e = {
        # ``mm_impl_id()`` is a READBACK off the installed object, so a host that fell back to the
        # triton path says so in the impl id rather than in a literal beside it. A
        # ``pins={"provider": ...}`` stood here and was a literal: neither ``mm`` impl declares a
        # ``provider`` input, so the fold dropped it and no peer ever compared it.
        "mm": OpBinding(mm_trainer, mm_impl_id()),
        "collectives.row_parallel": OpBinding(
            row_parallel_trainer, "pik_tree", pins={"leaves": leaves, "leaf_dtype": "bf16"}
        ),
        # The K-reduction row_parallel folds with, contracted as a region of its own (the manifest
        # pins its leaves/leaf_dtype). shard() re-binds it to the placement's group at TP>1.
        "collectives.tree_all_reduce": OpBinding(
            tree_all_reduce_trainer, "pik_tree", pins={"leaves": leaves, "leaf_dtype": "bf16"}
        ),
        "norms.rms.pre_attn": norm,
        "norms.rms.pre_mlp": norm,
        "norms.rms.final": norm,
        "norms.qk": OpBinding(rms_zero_centered, "eager_zero_centered", pins=zc),
        "norms.gated_out": OpBinding(
            gated_out_norm_zero_centered, "eager", pins={"convention": "gated_rms_zero_centered"}
        ),
        "rope.apply": OpBinding(rope_apply_eager, "eager"),
        "attention.core.gqa": OpBinding(attention_core_varlen, "varlen_custom"),
        "attention.gate": (
            OpBinding(attention_gate_sigmoid, "compiled_sigmoid_gate_fp32")
            if _out_gate_kind(cfg) == "sigmoid"
            else OpBinding(attention_gate_swish, "eager_swish")
        ),
        "conv.short": OpBinding(conv_short_native, "causal_conv1d_fn"),
        # One callable computes the scan, the q/k l2norm and the gate, so it owns all three under
        # its own impl id; the conv stays a separate binding on this host.
        # No ``pins={"kernel": "cpr"}``: it was a literal on both sides rather than a readback, so
        # it could not have caught the divergence it looked like it was guarding. What does catch
        # it is ``gdn_sm90.gdn_batch_invariant.fla_pin_fingerprint()``, which attests the autotune
        # configs THIS process pinned and is compared at the weight-sync handshake.
        "gdn.core": OpBinding(
            gdn_core_native_cpr,
            "native_fused_sigmoid",
            owns={"gdn.l2norm": "native_fused_sigmoid", "gdn.gating": "native_fused_sigmoid"},
        ),
        "mlp.act": OpBinding(silu_mul_megatron, "eager"),  # see the note on the four below
        "moe.route_score": OpBinding(route_score_fp32, "deterministic_fp32_gemm"),
        "moe.route_mechanics": OpBinding(route_mechanics_megatron, "deterministic_sorted_topk"),
        "moe.expert_mlp": OpBinding(
            moe_provider.expert_mlp, moe_provider.IMPL,
            # The same plan: the expert fc2 folds `leaves // etp` of these leaves, and the MoE
            # kernels read `get_plan()` too (moe_pik_combine_owner, moe_batch_invariant).
            pins={"leaves": leaves, "leaf_dtype": "bf16", "act": "cuda_silu_mul_v1"},
        ),
        "moe.shared_expert": OpBinding(shared_expert_megatron, "eager"),
        "moe.combine": OpBinding(combine_fixed_order, "pik_leaf_tree"),
        # Use registered implementation IDs so compatibility checks can identify the binding.
        "residual.add.attn": OpBinding(residual_add_megatron, "eager"),
        "residual.add.mlp": OpBinding(residual_add_megatron, "eager"),
        "embed.lookup": OpBinding(embed_lookup, "eager"),
        "logprobs.head": OpBinding(head_bf16, "eager"),
        # The eager reference every caller supplies; the arch seam retags it to the selected recipe.
        "logprobs.log_softmax": OpBinding(log_softmax_rowinv, "aten_reference"),
        # A REGISTERED impl at the trainer sites, not an unnamed binding: `common/stack.compute_logits`
        # calls this stage unconditionally, so the trainer reaches the region and owes an entry.
        "logprobs.lm_head_slice": OpBinding(lm_head_slice_identity, "identity"),
    }
    from ...schema import MLA
    if any(isinstance(m, MLA) for m, _ in cfg.layers):
        e["norms.mla"] = OpBinding(rms_plain, "eager_torch_rms", pins={"convention": "rms"})
        e["attention.core.mla"] = OpBinding(mla_core_absorbed, "fa3_absorbed_ns1")
    routing = {m.routing for _, m in cfg.layers if m.is_moe}
    if routing == {"sigmoid_noaux_bias_select"}:
        from ...ops.moe.routing import sigmoid_noaux_bias_select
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
        # The default placement follows the live plan for the same reason the pins do: a trivial
        # placement carrying 8 against a table pinning 16 is a refusal about nothing.
        placement if placement is not None else trivial_placement(side="trainer", leaves=pik_leaves()),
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
    "pik_leaves",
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
