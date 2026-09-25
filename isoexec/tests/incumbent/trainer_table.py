"""The TRAINER's ``OpTable``: every v1 op id bound to the production trainer callable.

RETIRED AS A HOST BINDING, KEPT AS AN ORACLE. No host assembles a table any more -- a trainer and
both engines build an ``isoexec.nn`` model whose components resolve their own ops through the family
facades -- so this function has no production caller. It is here, and not deleted, because it is the
second derivation in the comparison that proves the first one right:

* ``checks/tests/test_tree_accelerator_cpu.py`` and ``checks/tests/resolver_biteq_gpu.py`` ask
  whether ``isoexec.nn.resolve`` selects the same implementation this table bound, for the same
  config on the same arch -- most often the very same function object, which is the strongest form
  the claim has.
* ``checks/tests/test_cross_host_digest_cpu.py`` and ``test_state_for_tree_cpu.py`` feed it to
  ``state_for(cfg=, table=)`` so the two SOURCE FORMS of a composition record can be digested
  against each other.
* ``runtimes/tests/test_{owner_seams,context_parallel_table,ep_combine_class}_cpu.py`` and
  ``ops/attention/rope_sm90/tests/`` build it to state what the incumbent bound at a site before
  ``table.py::sharded_op_table`` specialised it for a placement.

An oracle is only worth running while it cannot reach the thing it judges, so it lives here rather
than in ``runtimes/``: it answers from a ``ModelConfig`` and the installed arch, and it never reads
a component tree.

IT STILL DEPENDS ON THE PROCESS INSTALLS
========================================

``bind_arch_impls`` at the end selects the same architecture-specific recipe the component tier's
``ops/<family>/resolve.py`` selects, off the same ``ops/_dispatch.ARCH`` that
``runtimes/trainer_installs.install_trainer_kernels`` set. That shared ending is why the comparison
is worth making at all: the two sides are asked the same question through two different doors, and
a divergence is a real difference rather than a difference of setup.
"""

from __future__ import annotations

from isoexec.core.bindings import OpBinding, OpTable
from isoexec.runtimes.trainer_installs import pik_leaves
# Resolve shared operator implementations without importing Megatron into bindings.
#
# Every callable below is now DEFINED beside the family that owns its op id (migration step 2,
# ``docs/nn-component-api.md`` section 9). A host is where a table is assembled, not where
# arithmetic lives, and ``nn -> runtimes`` is a forbidden edge with no exemption -- so an
# implementation stated here was one the component tier provably could not resolve. The names are
# re-exported unchanged, so every existing importer of this module keeps working.
from isoexec.ops.attention.attention_gate import attention_gate_sigmoid, attention_gate_swish
from isoexec.ops.attention.mla_trainer import mla_core_absorbed
from isoexec.ops.attention.rope import rope_apply_eager
from isoexec.ops.attention.varlen_core import attention_core_varlen
from isoexec.ops.collectives.trainer import row_parallel_trainer, tree_all_reduce_trainer
from isoexec.ops.embed.eager import embed_lookup
from isoexec.ops.gdn.trainer import conv_short_native, gdn_core_native_cpr
from isoexec.ops.logprobs.eager import head_bf16, lm_head_slice_identity, log_softmax_rowinv
from isoexec.ops.mlp.eager import silu_mul_megatron
from isoexec.ops.mm.trainer import mm_impl_id, mm_trainer
from isoexec.ops.moe.eager import (
    combine_fixed_order,
    route_mechanics_megatron,
    route_score_fp32,
    shared_expert_gate_score,
    shared_expert_glu,
    shared_expert_megatron,
    shared_glu_epilogue,
)
from isoexec.ops.norms.eager import gated_out_norm_zero_centered, rms_plain, rms_zero_centered
from isoexec.ops.residual.eager import residual_add_megatron
from isoexec.schema import Attn, ModelConfig

def _out_gate_kind(cfg) -> str:
    """The output-gate function this model declares, from the layer table (never a flag)."""
    kinds = {m.out_gate for m, _ in cfg.layers if isinstance(m, Attn)}
    kinds.discard(None)
    if len(kinds) > 1:
        raise ValueError(f"mixed attention out_gate kinds {sorted(kinds)}: the host binds one per model")
    return next(iter(kinds), "none")


def trainer_op_table(cfg: ModelConfig) -> OpTable:
    """The OpTable binding every v1 op id to the production trainer callable."""
    from isoexec.ops.moe import integration as moe_provider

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
    from isoexec.schema import MLA
    if any(isinstance(m, MLA) for m, _ in cfg.layers):
        e["norms.mla"] = OpBinding(rms_plain, "eager_torch_rms", pins={"convention": "rms"})
        # The impl id is READ from the family's selection rather than spelled again here. This
        # table is the incumbent oracle, and the comparison it anchors is only meaningful while it
        # names no kernel the resolver would not pick. `cfg` states no segment span today, so this
        # is `fa3_absorbed_ns1`, unchanged.
        from isoexec.ops.attention.resolve import core_mla_impl

        e["attention.core.mla"] = OpBinding(mla_core_absorbed, core_mla_impl(None))
    routing = {m.routing for _, m in cfg.layers if m.is_moe}
    if routing == {"sigmoid_noaux_bias_select"}:
        from isoexec.ops.moe.routing import sigmoid_noaux_bias_select
        e["moe.route_mechanics"] = OpBinding(sigmoid_noaux_bias_select, "sigmoid_noaux_bias_select")
    elif routing - {"softmax_renorm"}:
        raise ValueError(f"mixed or unsupported router mechanics: {routing}")
    # Select the same architecture-specific recipe on both runtimes.
    from isoexec.ops._dispatch import bind_arch_impls

    bind_arch_impls(e, cfg)
    return OpTable(e)


__all__ = ["trainer_op_table"]
