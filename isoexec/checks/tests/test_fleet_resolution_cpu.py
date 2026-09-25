"""WHICH IMPL EACH FLEET MODEL RESOLVES on the accelerator arm, and which declared impls NOTHING does.

``test_tree_accelerator_cpu.py`` beside this file asks whether the component tier and the incumbent
host table state the SAME composition, for the two folders the incumbent still has a table for. This
file asks the other question, for all FIVE folders and against no second tier at all: given the
registry's 65 declared implementations, WHICH ONES CAN A PRODUCTION RUN SELECT?

Two claims, and the second is the one that could not be made before.

1. **The per-model map.** For each model folder, the ``{op id: impl id}`` a placed tree resolves on
   sm90 is written out here. It is the census a reader needs in order to say "the 35B trainer runs
   THIS kernel at THIS op", and writing it out is what turns a silent kernel swap -- a resolver
   default that moves, a fact a component stops passing -- into a named failure. The maps are taken
   at TP=1 (every collective is the ``none`` sentinel, so the map is the ARITHMETIC) and, for the
   35B, again at its shipped TP=4 x EP=8 production shape, where the collectives are real.

2. **The orphan closure.** ``declared - reachable`` is asserted to equal :data:`ORPHANS`, a CLOSED,
   hand-written set with the reason each entry is in it. An impl id in the registry that no arm can
   emit is not a spare part: it carries a version, it may carry a twin class, and the digest will
   happily compare two peers that both name it -- so the set of them is a fact about the system that
   has to be stated somewhere and checked, or it drifts every time a binder moves. This assertion is
   the statement. It is deliberately an EQUALITY and not a subset: an impl that becomes orphaned
   fails here, and so does one that stops being orphaned without its entry being removed.

WHAT THIS FILE DOES NOT CLAIM. Nothing here is about bits. A resolution names a kernel; whether that
kernel computes the right numbers is the twin batteries' claim and ``resolver_biteq_gpu.py``'s, and
an impl that appears in a map below is reachable, not proven. The two questions are separate and
this file answers only the first -- which is why it can run anywhere, on any host, with no device.

WHY THE PIN. ``live_arch`` reads ``ops/_dispatch.ARCH``; this file pins it to ``sm90`` so that the
census is the FLEET's arch rather than the test machine's. Resolution imports a kernel module and
builds a closure; it launches nothing, so the pin is honest on a CPU box (the same seam
``test_tree_accelerator_cpu.py`` and ``nn/tests/conftest.py`` already use).
"""

from __future__ import annotations

import pytest

from isoexec.core.registry_build import build_registry
from isoexec.nn import place, resolved_ops
from isoexec.schema import Axis, Placement

#: The arch every map below is a census of. See the module docstring.
ACCELERATOR = "sm90"

#: A placement only has to CARRY a group here; nothing in this file communicates.
GROUP = object()

#: ``{folder key: the module that ships Model/import_hf}``. The five folders `models/__init__.py`
#: routes a checkpoint to (``COMPONENT_FOLDERS``), read through that table rather than spelled out,
#: so a folder added there without a row here fails the coverage case at the bottom.
FLEET = ("qwen3_5_35b", "qwen3_5_9b", "qwen3_6_27b", "mimo_7b", "glm4_7_flash")


def _hf(model: str) -> dict:
    """The SHIPPED ``config.json`` of ``model``, through its own folder's test fixture.

    The real geometry and not a tiny synthetic: the SM90 norm recipe has a forward for a closed set
    of normalized widths and the tiny checkpoints are below it, so a census taken on one would be a
    census of the refusal. Each folder already states where its real config lives (``real_hf``), and
    reading it from there keeps this file from becoming a second copy of five paths.
    """
    import importlib

    return importlib.import_module(f"isoexec.models.{model}_experimental.tests._fixtures").real_hf()


def _model(model: str):
    """The folder's ``Model``, on meta, unplaced."""
    import importlib

    folder = importlib.import_module(f"isoexec.models.{model}_experimental")
    return folder.Model(folder.import_hf(dict(_hf(model))))


def _placement(*, side: str = "trainer", tp: int = 1, ep: int = 1, sp: bool = False, cp: int = 1) -> Placement:
    """A ``Placement`` at ``(side, tp, ep, sp, cp)``; ``etp`` is what ``Placement`` itself requires."""
    one = Axis(1, 0, None)
    tp_axis = Axis(tp, 0, GROUP) if tp > 1 else one
    ep_axis = Axis(ep, 0, GROUP) if ep > 1 else one
    etp = tp_axis if ep == 1 else one
    cp_axis = Axis(cp, 0, GROUP) if cp > 1 else one
    return Placement(tp=tp_axis, ep=ep_axis, dp=one, pp=one, etp=etp, cp=cp_axis, side=side, leaves=8, sp=sp)


def _census(model: str, **placement) -> dict[str, tuple[str, ...]]:
    """``{op id: every impl id the placed tree resolves for it}``, OWNED ids included.

    A TUPLE and not one id, because one op id legitimately takes two implementations in one tree:
    under sequence parallelism the mixer's ``collectives.tp_copy`` is the sequence all-gather while
    the mixture's fc1 copy is still the plain identity, and collapsing that to one value would have
    to pick a winner. Every other op in the fleet resolves one way, and the maps below say so by
    holding a one-element tuple -- which is the thing that fails if a row ever starts resolving two.
    """
    tree = _model(model)
    place(tree, _placement(**placement))
    out: dict[str, set[str]] = {}
    for slots in resolved_ops(tree).values():
        for resolved in slots.values():
            out.setdefault(resolved.op, set()).add(resolved.impl)
            for owned_op, owned_impl in (getattr(resolved, "owns", {}) or {}).items():
                out.setdefault(owned_op, set()).add(owned_impl)
    return {op: tuple(sorted(impls)) for op, impls in out.items()}


def _expected(written: dict[str, object]) -> dict[str, tuple[str, ...]]:
    """A written-out map, normalized: a bare string is the one-implementation case."""
    return {op: (value,) if isinstance(value, str) else tuple(sorted(value)) for op, value in written.items()}


# -- claim 1: the per-model map ---------------------------------------------------------------------

#: ``{folder: {op id: impl id, or the tuple of them}}`` at ``side=trainer, tp=1``. Every collective is ``none`` -- the
#: seam's recorded "no movement here" -- so what remains is the arithmetic each checkpoint selects.
#: ``collectives.cp_gather`` is among them for every folder with a softmax-attention row, and absent
#: from ``glm4_7_flash``, whose rows are all absorbed-latent and have no such slot to fill.
TRAINER_TP1: dict[str, dict[str, object]] = {
    # All-mixture hybrid: three GDN rows per softmax row, fused q/k-norm-plus-rope, a sigmoid output
    # gate, and the SM90 mixture. `mlp.act` is absent because no row runs a dense MLP.
    "qwen3_5_35b": {
        "attention.core.gqa": "varlen_custom",
        "attention.gate": "compiled_sigmoid_gate_fp32",
        "collectives.all_gather": "none",
        "collectives.cp_gather": "none",
        "collectives.row_parallel": "pik_tree",
        "collectives.sp_gather": "none",
        "collectives.sp_scatter": "none",
        "collectives.tp_copy": "none",
        "conv.short": "sm90_cuda_v1",
        "embed.lookup": "eager",
        "gdn.core": "cuda_recurrence_v1",
        "gdn.gating": "cuda_recurrence_v1",
        "gdn.l2norm": "cuda_recurrence_v1",
        "logprobs.head": "eager",
        "logprobs.lm_head_slice": "identity",
        "logprobs.log_softmax": "sm90_online_leaf8_v1",
        "mm": "triton_batch_invariant",
        "moe.combine": "pik_leaf_tree",
        "moe.expert_mlp": "cuda_wgmma_v1",
        "moe.route_mechanics": "deterministic_sorted_topk",
        "moe.route_score": "deterministic_fp32_gemm",
        "moe.shared_expert": "eager",
        "norms.gated_out": "sm90_gated_v1",
        "norms.qk": "sm90_qk_norm_rope_v1",
        "norms.rms.final": "sm90_rms_v1",
        "norms.rms.pre_attn": "sm90_rms_v1",
        "norms.rms.pre_mlp": "sm90_rms_v1",
        "residual.add.attn": "eager",
        "residual.add.mlp": "eager",
        "rope.apply": "sm90_qk_norm_rope_v1",
    },
    # The same hybrid, DENSE: `mlp.act` appears and the five `moe.*` do not.
    "qwen3_5_9b": {
        "attention.core.gqa": "varlen_custom",
        "attention.gate": "compiled_sigmoid_gate_fp32",
        "collectives.all_gather": "none",
        "collectives.cp_gather": "none",
        "collectives.row_parallel": "pik_tree",
        "collectives.tp_copy": "none",
        "conv.short": "sm90_cuda_v1",
        "embed.lookup": "eager",
        "gdn.core": "cuda_recurrence_v1",
        "gdn.gating": "cuda_recurrence_v1",
        "gdn.l2norm": "cuda_recurrence_v1",
        "logprobs.head": "eager",
        "logprobs.lm_head_slice": "identity",
        "logprobs.log_softmax": "sm90_online_leaf8_v1",
        "mlp.act": "eager",
        "mm": "triton_batch_invariant",
        "norms.gated_out": "sm90_gated_v1",
        "norms.qk": "sm90_qk_norm_rope_v1",
        "norms.rms.final": "sm90_rms_v1",
        "norms.rms.pre_attn": "sm90_rms_v1",
        "norms.rms.pre_mlp": "sm90_rms_v1",
        "residual.add.attn": "eager",
        "residual.add.mlp": "eager",
        "rope.apply": "sm90_qk_norm_rope_v1",
    },
    # The 9B's geometry with ONE key changed -- `output_gate_type: "swish"` -- and this map is where
    # that key becomes a different kernel. It is the ONLY row in the fleet that selects `eager_swish`.
    "qwen3_6_27b": {
        "attention.core.gqa": "varlen_custom",
        "attention.gate": "eager_swish",
        "collectives.all_gather": "none",
        "collectives.cp_gather": "none",
        "collectives.row_parallel": "pik_tree",
        "collectives.tp_copy": "none",
        "conv.short": "sm90_cuda_v1",
        "embed.lookup": "eager",
        "gdn.core": "cuda_recurrence_v1",
        "gdn.gating": "cuda_recurrence_v1",
        "gdn.l2norm": "cuda_recurrence_v1",
        "logprobs.head": "eager",
        "logprobs.lm_head_slice": "identity",
        "logprobs.log_softmax": "sm90_online_leaf8_v1",
        "mlp.act": "eager",
        "mm": "triton_batch_invariant",
        "norms.gated_out": "sm90_gated_v1",
        "norms.qk": "sm90_qk_norm_rope_v1",
        "norms.rms.final": "sm90_rms_v1",
        "norms.rms.pre_attn": "sm90_rms_v1",
        "norms.rms.pre_mlp": "sm90_rms_v1",
        "residual.add.attn": "eager",
        "residual.add.mlp": "eager",
        "rope.apply": "sm90_qk_norm_rope_v1",
    },
    # Dense softmax attention, no q/k gamma, no gate, no mixture: the smallest map in the fleet, and
    # the only one whose rotation has a standalone binding at every row (`sm90_table_v1`).
    "mimo_7b": {
        "attention.core.gqa": "varlen_custom",
        "collectives.all_gather": "none",
        "collectives.cp_gather": "none",
        "collectives.row_parallel": "pik_tree",
        "collectives.tp_copy": "none",
        "embed.lookup": "eager",
        "logprobs.head": "eager",
        "logprobs.lm_head_slice": "identity",
        "logprobs.log_softmax": "sm90_online_leaf8_v1",
        "mlp.act": "eager",
        "mm": "triton_batch_invariant",
        "norms.rms.final": "sm90_rms_v1",
        "norms.rms.pre_attn": "sm90_rms_v1",
        "norms.rms.pre_mlp": "sm90_rms_v1",
        "residual.add.attn": "eager",
        "residual.add.mlp": "eager",
        "rope.apply": "sm90_table_v1",
    },
    # The only MLA model and the only sigmoid/no-aux-bias router in the fleet: `attention.core.mla`,
    # `norms.mla` and `moe.route_mechanics:sigmoid_noaux_bias_select` have no other site anywhere.
    "glm4_7_flash": {
        "attention.core.mla": "fa3_absorbed_ns1",
        "collectives.row_parallel": "pik_tree",
        "collectives.sp_gather": "none",
        "collectives.sp_scatter": "none",
        "collectives.tp_copy": "none",
        "embed.lookup": "eager",
        "logprobs.head": "eager",
        "logprobs.lm_head_slice": "identity",
        "logprobs.log_softmax": "sm90_online_leaf8_v1",
        "mlp.act": "eager",
        "mm": "triton_batch_invariant",
        "moe.combine": "pik_leaf_tree",
        "moe.expert_mlp": "cuda_wgmma_v1",
        "moe.route_mechanics": "sigmoid_noaux_bias_select",
        "moe.route_score": "deterministic_fp32_gemm",
        "moe.shared_expert": "eager",
        "norms.mla": "sm90_rms_v1",
        "norms.rms.final": "sm90_rms_v1",
        "norms.rms.pre_attn": "sm90_rms_v1",
        "norms.rms.pre_mlp": "sm90_rms_v1",
        "residual.add.attn": "eager",
        "residual.add.mlp": "eager",
        "rope.apply": "sm90_table_v1",
    },
}

#: The 35B at its SHIPPED production shape -- ``megatron sm90 tp=4 ep=8 etp=1 pp=1 cp=1``, the row
#: ``checks/topology.ADMITTED`` calls "the 35B production shape" -- with and without sequence
#: parallelism. Only the collectives differ from :data:`TRAINER_TP1`, which is the statement: EP does
#: not change which mixture kernel runs, it changes what moves around it, and the component tier
#: records the movement as an input (``nn/moe.py::EP_DISPATCH``/``EP_FOLD``) rather than by minting
#: a second impl id.
PRODUCTION_35B_DELTA: dict[str, dict[str, object]] = {
    "trainer_tp4_ep8": {
        "collectives.all_gather": "nccl_bytes_tree_rs_bwd",
        "collectives.tp_copy": "identity_fwd_tree_sum_bwd",
    },
    "trainer_tp4_ep8_sp": {
        "collectives.all_gather": "nccl_bytes_tree_rs_bwd",
        # TWO implementations of each of these, and that is the shape of sequence parallelism: the
        # rows whose residual stream is sharded by tokens reduce-scatter and sequence-all-gather,
        # while the mixture's shared fc2 still reduces to the full root and its fc1 copy is still
        # the plain identity. A run that collapsed either pair to one spelling would be moving a
        # different amount of data than the peer it is compared against.
        "collectives.row_parallel": ("pik_tree", "pik_tree_rs"),
        "collectives.sp_gather": "seq_all_gather_replicated_fwd_slice_bwd",
        "collectives.sp_scatter": "seq_scatter_fwd_all_gather_bwd",
        "collectives.tp_copy": ("identity_fwd_tree_sum_bwd", "seq_all_gather_fwd_tree_rs_bwd"),
    },
}


# -- claim 2: the orphan closure --------------------------------------------------------------------

#: The placements the census below is taken over. Together they reach every collective the tier can
#: build: TP=1 (none), TP>1 without SP, TP>1 with SP, and the engine side (where the movement the
#: trainer owns is the engine's own and the seam records ``none``).
SURVEY: tuple[dict, ...] = (
    {"side": "trainer", "tp": 1},
    {"side": "trainer", "tp": 4, "sp": False},
    {"side": "trainer", "tp": 4, "sp": True},
    {"side": "trainer", "tp": 4, "ep": 8, "sp": False},
    {"side": "trainer", "tp": 4, "ep": 8, "sp": True},
    {"side": "trainer", "tp": 2, "ep": 2, "sp": False},
    # The trainer's qualified context-parallel shape (topology T06). Only a model whose every row is
    # dense softmax attention places here -- a GDN or mixture row states no CP form and refuses,
    # which the survey below skips -- so MiMo-7B is what reaches the gather and the hybrids do not.
    {"side": "trainer", "tp": 1, "cp": 2},
    {"side": "engine", "tp": 1},
    {"side": "engine", "tp": 4},
)

#: ``mm`` is the one op whose impl id is READ BACK off an installed object rather than selected
#: (``ops/mm/trainer.py::mm_impl_id``), so which of its two ids a census names is a property of
#: whether ``install_mm_cublaslt`` has run in THIS process -- not of any model or placement. Both are
#: reachable on the shipped trainer (``install_trainer_kernels`` runs the install and the readback
#: then names ``cublaslt_pinned``), so both are counted as reached and neither is an orphan.
INSTALL_DEPENDENT: frozenset[str] = frozenset({"mm:cublaslt_pinned", "mm:triton_batch_invariant"})

#: Declared ``op:impl`` pairs that NO model folder reaches at ANY placement in :data:`SURVEY`, each
#: with the reason it is here. The set is checked for EQUALITY below, so this is the one place the
#: fleet's orphan list lives.
#:
#: An entry is not automatically a defect, and the three prefixes say which kind each one is. That
#: distinction is the value of the list, because it is the sentence somebody has to keep true:
#:
#: ``ENGINE`` -- reachable in production, but not through a ``Placement``. A runtime adapter fills
#:   the slot after placement (``attach_core``), so a placed tree cannot be asked about it and this
#:   survey cannot see it. The binder is named.
#: ``LEGACY`` -- reachable only through ``runtimes/parallel.py::sharded_op_table``, the host
#:   ``OpTable`` arm that ``runtimes/eager``, ``runtimes/fsdp`` and ``runtimes/fsdp2`` still use and
#:   that the Megatron trainer and both engines no longer do. A run on the migrated hosts cannot
#:   select these.
#: ``DEAD`` -- no binder anywhere on any arch this tree qualifies. The id is declared, carries a
#:   version, in three cases carries a twin class, and nothing can emit it.
ORPHANS: dict[str, str] = {
    # -- ENGINE ------------------------------------------------------------------------------------
    "attention.core.gqa:torch_varlen_fa3_ns1_paged": (
        "ENGINE: the paged core both engines pin -- runtimes/vllm/bindings.py::PagedAttentionBinding "
        "and runtimes/sglang/bindings.py::TorchVarlenOverSGLangKV, attached at wrapper.py's attach_core"
    ),
    "logprobs.lm_head_slice:sampled_rows": (
        "ENGINE: runtimes/engine_ops.py::SLICE_IMPL, bound by runtimes/engine_surface.py -- the engine "
        "scores the sampled rows where the trainer retains every row"
    ),
    # -- LEGACY ------------------------------------------------------------------------------------
    # ``collectives.cp_gather:all_gather_unzigzag_fwd_sum_rs_bwd`` is NOT here any more, and its
    # absence is the census statement that the component tier implements context parallelism:
    # ``nn/_seams.py::cp_attention`` builds it and ``nn/attention.py`` records it, so the cp=2 row of
    # :data:`SURVEY` reaches it on MiMo-7B and the equality below fails if that ever stops.
    "collectives.tree_all_reduce:pik_tree": (
        "LEGACY: on this tier the backward K-reduction is folded into collectives.row_parallel; the "
        "standalone entry is runtimes/parallel.py::sharded_op_table's"
    ),
    "moe.expert_mlp:cuda_wgmma_v1_ep_owner_a2a": (
        "LEGACY: runtimes/parallel.py::make_expert_parallel still mints this id by concatenation at "
        "ep>1. nn/moe.py::_install_expert_parallel deliberately does not -- it keeps the base id and "
        "records ep_movement='owner_a2a' as an input -- so the migrated hosts never produce it"
    ),
    # -- UNGRADUATED -------------------------------------------------------------------------------
    "attention.core.mla:sm90_absorbed_segtree": (
        "UNGRADUATED: NOT dead -- ops/attention/resolve.py::core_mla_impl selects it and the kernel "
        "has its own passing GPU suite. It is unreached because the fact that selects it, seg_tokens, "
        "is a max-context no ModelConfig carries (glm4_7_flash_experimental/config.py discards "
        "max_position_embeddings as a capacity fact, not model numerics). Graduating it means giving "
        "the model folder that constant AND pinning ISOEXEC_MLA_SM90_PROFILE, whose default "
        "(--ftz=true) contradicts the schedule mla_sm90/spec.py documents (--ftz=false)"
    ),
    # -- DEAD --------------------------------------------------------------------------------------
    "attention.core.gqa:vllm_flash_ns1": (
        "DEAD: no binder. vLLM pins torch_varlen_fa3_ns1_paged; this id appears only in "
        "ops/attention/spec.py and in a GPU script pytest does not collect"
    ),
    "attention.core.gqa:sgl_fa3_kvcache_ns1": (
        "DEAD: runtimes/sglang/bindings.py::SGLangFA3Binding declares it, but wrapper.py instantiates "
        "TorchVarlenOverSGLangKV (or the MLA binding) and never this class"
    ),
    "moe.combine:pik_leaf_tree_ep_owner_fold": (
        "DEAD: both tiers now keep the base id at ep>1 (nn/moe.py::EP_FOLD is an input; "
        "runtimes/parallel.py::make_ep_combine keeps base.impl_id), so nothing mints it"
    ),
    "moe.route_mechanics:fused_o2": (
        "DEAD: ops/moe/resolve.py::MECHANICS maps both routings onto the eager selection functions; "
        "the fused O2 router's binder is called only by a GPU script pytest does not collect"
    ),
    "moe.route_score:sigmoid_fp32_gemm": (
        "DEAD: ops/moe/resolve.py returns SCORE_IMPL unconditionally, so even the sigmoid routing "
        "scores through deterministic_fp32_gemm"
    ),
    "conv.short:causal_conv1d_fn": (
        "DEAD on a qualified arch: the literal lives in runtimes/eager/host.py and conv_sm90's bind "
        "retags it to sm90_cuda_v1 on sm90, which is the only accelerator row there is"
    ),
    "conv.short:causal_conv1d_update": "DEAD: no binder reports it; the engine reports conv.short as sm90_cuda_v1",
    "conv.short:elementwise_shifted_sum": "DEAD: no binder anywhere",
    "gdn.core:native_fused_sigmoid": (
        "DEAD on a qualified arch: a superseded host-table literal, retagged to cuda_recurrence_v1 by "
        "gdn_sm90's bind (checks/engagement.py keeps it only for historical witnesses)"
    ),
    "gdn.gating:native_fused_sigmoid": "DEAD: as above (owned by the gdn.core id of the same name)",
    "gdn.l2norm:native_fused_sigmoid": "DEAD: as above (owned by the gdn.core id of the same name)",
    "logprobs.log_softmax:aten_reference": (
        "DEAD on a qualified arch: a host-table literal retagged by logprobs_sm90's bind; the resolver "
        "reads the id off the selected package and sm90 is the only row"
    ),
    "norms.gated_out:eager": "DEAD on a qualified arch: a host-table literal retagged by norms_sm90's bind",
    "norms.mla:eager_torch_rms": "DEAD on a qualified arch: as above, for the latent norm",
    "norms.qk:eager_zero_centered": (
        "DEAD on a qualified arch: ops/norms/resolve.py reaches QK_EAGER_IMPL only when the rope seam "
        "ships no fused kernel, and the one arch row with a norms package is sm90, which ships one"
    ),
    "norms.rms.final:eager_zero_centered": "DEAD on a qualified arch: a host-table literal retagged by norms_sm90's bind",
    "norms.rms.final:eager_torch_rms": "DEAD on a qualified arch: as above",
    "norms.rms.pre_attn:eager_zero_centered": "DEAD on a qualified arch: as above",
    "norms.rms.pre_attn:eager_torch_rms": "DEAD on a qualified arch: as above",
    "norms.rms.pre_mlp:eager_zero_centered": "DEAD on a qualified arch: as above",
    "norms.rms.pre_mlp:eager_torch_rms": "DEAD on a qualified arch: as above",
    "rope.apply:eager": (
        "DEAD on a qualified arch: ops/attention/resolve.py::_rope reaches ROPE_EAGER_IMPL only when "
        "the rope seam selects no package, which on a non-accelerator arch routes to ops/reference.py"
    ),
}

#: The three kinds :data:`ORPHANS` distinguishes, as the prefix each reason opens with.
ORPHAN_KINDS = ("ENGINE", "LEGACY", "DEAD", "UNGRADUATED")


@pytest.fixture(autouse=True)
def on_accelerator(monkeypatch):
    """Resolve as the fleet's 8xH100 node resolves, on whatever host this runs on.

    The ONE attribute ``nn/_resolve.live_arch`` and ``ops/_dispatch.selected`` both read, so nothing
    here can be half pinned. No device is touched: a resolution imports a module and builds a
    closure.
    """
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", ACCELERATOR)
    return ACCELERATOR


@pytest.mark.parametrize("model", FLEET)
def test_the_map_a_model_resolves_is_the_one_written_here(model):
    """Claim 1 at TP=1: the census is an EQUALITY, so a kernel swap in either direction fails."""
    assert _census(model, side="trainer", tp=1) == _expected(TRAINER_TP1[model])


@pytest.mark.parametrize("shape", sorted(PRODUCTION_35B_DELTA))
def test_the_35b_production_shape_changes_only_the_collectives(shape):
    """Claim 1 at the shipped 35B shape: EP and SP move data; they do not change the arithmetic.

    Stated as a DELTA against the TP=1 map rather than as a second full map, because that is the
    claim: if EP=8 ever changed which mixture kernel the trainer selects, the difference would land
    outside ``collectives.*`` and this fails naming the op.
    """
    sp = shape.endswith("_sp")
    got = _census("qwen3_5_35b", side="trainer", tp=4, ep=8, sp=sp)
    want = _expected({**TRAINER_TP1["qwen3_5_35b"], **PRODUCTION_35B_DELTA[shape]})
    assert got == want


def test_every_folder_in_the_component_table_has_a_map_here():
    """The fleet is read off ``models/__init__.COMPONENT_FOLDERS``, so a sixth folder fails here.

    Without this the coverage claim would be "every model I remembered to list", which is the shape
    of statement that goes quietly false.
    """
    from isoexec.models import COMPONENT_FOLDERS

    declared = {folder.removesuffix("_experimental") for folder in COMPONENT_FOLDERS.values()}
    assert declared == set(FLEET) == set(TRAINER_TP1)


def test_the_declared_impls_no_placement_reaches_are_exactly_the_orphan_list():
    """Claim 2: ``declared - reachable == ORPHANS``, both directions.

    A placement that refuses (MLA has no sequence-parallel form; a recurrent or mixture row refuses
    context parallelism) contributes nothing and is skipped rather than failing: this case is about
    what IS reached, and each refusal is a claim its own folder's tests make. What it may not do is
    swallow an error that is not a refusal, so only the tier's own two refusal types are caught.
    """
    from isoexec.nn._seams import SeamError
    from isoexec.nn.component import PlacementError

    reached: set[str] = set(INSTALL_DEPENDENT)
    surveyed = 0
    for model in FLEET:
        for placement in SURVEY:
            try:
                census = _census(model, **placement)
            except (PlacementError, SeamError):
                continue
            surveyed += 1
            reached.update(f"{op}:{impl}" for op, impls in census.items() for impl in impls if impl != "none")

    # A survey that placed nothing would report every impl orphaned and read as a green failure.
    assert surveyed >= len(FLEET), f"only {surveyed} placements survived the survey"

    registry = build_registry()
    declared = {f"{op}:{impl}" for op, spec in registry.ops.items() for impl in spec.impls}
    assert reached <= declared, f"a placement resolved an impl id no spec.py declares: {sorted(reached - declared)}"
    assert declared - reached == set(ORPHANS)


def test_every_orphan_says_which_kind_it_is():
    """The reasons are the deliverable, so their SHAPE is checked too.

    An ``ENGINE`` entry is reachable in production and a ``DEAD`` one is not; an entry whose reason
    began with neither would be an orphan nobody had classified, which is the state this list exists
    to replace.
    """
    unclassified = sorted(pair for pair, why in ORPHANS.items() if not why.startswith(ORPHAN_KINDS))
    assert not unclassified

