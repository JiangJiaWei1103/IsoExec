"""Pin each fleet model’s SM90 implementation map and the exact set of unreachable declarations.
These CPU checks establish reachability, not numerical equivalence.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import cast

import pytest

from isoexec.core.registry_build import build_registry
from isoexec.nn import place

from isoexec.checks.tests._trees import pin_arch, placement, resolutions

ACCELERATOR = "sm90"

# Canonical fleet keys; coverage below must track the model routing table.
FLEET = ("qwen3_5_35b", "qwen3_5_9b", "qwen3_6_27b", "mimo_7b", "glm4_7_flash")


def _hf(model: str) -> dict:
    """Use shipped checkpoint geometry; tiny fixtures include widths the SM90 recipes refuse."""
    import importlib

    return importlib.import_module(f"isoexec.models.{'qwen3_5_35b_a3b' if model == 'qwen3_5_35b' else model}.tests.components._fixtures").real_hf()


def _model(model: str):
    """The folder's ``Model``, on meta, unplaced."""
    import importlib

    folder = importlib.import_module(f"isoexec.models.{'qwen3_5_35b_a3b' if model == 'qwen3_5_35b' else model}")
    return folder.Model(importlib.import_module(folder.__name__ + ".component_config").import_hf(dict(_hf(model))))


def _census(model: str, **placement_kwargs) -> dict[str, tuple[str, ...]]:
    """Collect every implementation per op, including owned stages and distinct sequence-parallel
    seams.
    """
    tree = _model(model)
    place(tree, placement(**placement_kwargs))
    out: dict[str, set[str]] = {}
    for resolved in resolutions(tree):
        out.setdefault(resolved.op, set()).add(resolved.impl)
        for owned_op, owned_impl in (getattr(resolved, "owns", {}) or {}).items():
            out.setdefault(owned_op, set()).add(owned_impl)
    return {op: tuple(sorted(impls)) for op, impls in out.items()}


def _expected(written: dict[str, object]) -> dict[str, tuple[str, ...]]:
    """A written-out map, normalized: a bare string is the one-implementation case."""
    return {op: (value,) if isinstance(value, str) else tuple(sorted(cast(Iterable[str], value)))
            for op, value in written.items()}


# claim 1: the per-model map

# Expected trainer implementations at TP=1, including explicit identity seams.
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
        "gdn.core": "cuda_cpr_v1",
        "gdn.gating": "cuda_cpr_v1",
        "gdn.l2norm": "cuda_cpr_v1",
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
        "norms.qk": "sm90_qk_norm_rope_v2",
        "norms.rms.final": "sm90_rms_v1",
        "norms.rms.pre_attn": "sm90_rms_v1",
        "norms.rms.pre_mlp": "sm90_rms_v1",
        "residual.add.attn": "eager",
        "residual.add.mlp": "eager",
        "rope.apply": "sm90_qk_norm_rope_v2",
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
        "gdn.core": "cuda_cpr_v1",
        "gdn.gating": "cuda_cpr_v1",
        "gdn.l2norm": "cuda_cpr_v1",
        "logprobs.head": "eager",
        "logprobs.lm_head_slice": "identity",
        "logprobs.log_softmax": "sm90_online_leaf8_v1",
        "mlp.act": "eager",
        "mm": "triton_batch_invariant",
        "norms.gated_out": "sm90_gated_v1",
        "norms.qk": "sm90_qk_norm_rope_v2",
        "norms.rms.final": "sm90_rms_v1",
        "norms.rms.pre_attn": "sm90_rms_v1",
        "norms.rms.pre_mlp": "sm90_rms_v1",
        "residual.add.attn": "eager",
        "residual.add.mlp": "eager",
        "rope.apply": "sm90_qk_norm_rope_v2",
    },
    # The swish field names the GDN SiLU gate; full attention still uses sigmoid.
    "qwen3_6_27b": {
        "attention.core.gqa": "varlen_custom",
        "attention.gate": "compiled_sigmoid_gate_fp32",
        "collectives.all_gather": "none",
        "collectives.cp_gather": "none",
        "collectives.row_parallel": "pik_tree",
        "collectives.tp_copy": "none",
        "conv.short": "sm90_cuda_v1",
        "embed.lookup": "eager",
        "gdn.core": "cuda_cpr_v1",
        "gdn.gating": "cuda_cpr_v1",
        "gdn.l2norm": "cuda_cpr_v1",
        "logprobs.head": "eager",
        "logprobs.lm_head_slice": "identity",
        "logprobs.log_softmax": "sm90_online_leaf8_v1",
        "mlp.act": "eager",
        "mm": "triton_batch_invariant",
        "norms.gated_out": "sm90_gated_v1",
        "norms.qk": "sm90_qk_norm_rope_v2",
        "norms.rms.final": "sm90_rms_v1",
        "norms.rms.pre_attn": "sm90_rms_v1",
        "norms.rms.pre_mlp": "sm90_rms_v1",
        "residual.add.attn": "eager",
        "residual.add.mlp": "eager",
        "rope.apply": "sm90_qk_norm_rope_v2",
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

# Production 35B topology with and without sequence parallelism. EP changes movement, not the
# mixture implementation ID.
PRODUCTION_35B_DELTA: dict[str, dict[str, object]] = {
    "trainer_tp4_ep8": {
        "collectives.all_gather": "nccl_bytes_tree_rs_bwd",
        "collectives.tp_copy": "identity_fwd_tree_sum_bwd",
    },
    "trainer_tp4_ep8_sp": {
        "collectives.all_gather": "nccl_bytes_tree_rs_bwd",
        # Sequence parallelism changes mixer seams while shared-expert fc1/fc2 retain their own
        # movement.
        "collectives.row_parallel": ("pik_tree", "pik_tree_rs"),
        "collectives.sp_gather": "seq_all_gather_replicated_fwd_slice_bwd",
        "collectives.sp_scatter": "seq_scatter_fwd_all_gather_bwd",
        "collectives.tp_copy": ("identity_fwd_tree_sum_bwd", "seq_all_gather_fwd_tree_rs_bwd"),
    },
}


# claim 2: the orphan closure

# Survey identity, TP, sequence-parallel, and engine-owned seam layouts.
SURVEY: tuple[dict, ...] = (
    {"side": "trainer", "tp": 1},
    {"side": "trainer", "tp": 4, "sp": False},
    {"side": "trainer", "tp": 4, "sp": True},
    {"side": "trainer", "tp": 4, "ep": 8, "sp": False},
    {"side": "trainer", "tp": 4, "ep": 8, "sp": True},
    {"side": "trainer", "tp": 2, "ep": 2, "sp": False},
    # Only dense softmax models admit this context-parallel shape; hybrid rows refuse.
    {"side": "trainer", "tp": 1, "cp": 2},
    {"side": "engine", "tp": 1},
    {"side": "engine", "tp": 4},
)

# mm identity is read from the installed callable. Both installed cuBLASLt and Triton paths are
# reachable.
INSTALL_DEPENDENT: frozenset[str] = frozenset({"mm:cublaslt_pinned", "mm:triton_batch_invariant"})

# Exact declarations unreachable by placement. Engine bindings and alternative adapters attach
# outside the model placement survey; the combine counterpart supports runtime EP admission.
ORPHANS: dict[str, str] = {
    "attention.gate:eager_swish": (
        "ALTERNATIVE: generic Attention specs may request a swish output gate; "
        "the Qwen profiles keep sigmoid attention and use swish only as a GDN SiLU alias"
    ),
    "attention.core.gqa:torch_varlen_fa3_ns1_paged": (
        "ENGINE: runtimes/vllm/bindings.py::PagedAttentionBinding and "
        "runtimes/sglang/bindings.py::TorchVarlenOverSGLangKV attach the paged core at runtime"
    ),
    "logprobs.lm_head_slice:sampled_rows": (
        "ENGINE: runtimes/engine_ops.py::SLICE_IMPL is bound by runtimes/engine_surface.py; "
        "the engine scores sampled rows while the trainer retains every row"
    ),
    "attention.core.gqa:vllm_flash_ns1": (
        "ALTERNATIVE: retained vLLM attention proof counterpart, qualified by "
        "ops/attention/tests/varlen_vllm_flash_ns1_gpu.py; current wrappers use the paged core"
    ),
    "attention.core.gqa:sgl_fa3_kvcache_ns1": (
        "ALTERNATIVE: runtimes/sglang/bindings.py::SGLangFA3Binding remains available; "
        "the current wrapper selects TorchVarlenOverSGLangKV or MLA instead"
    ),
    "moe.combine:pik_leaf_tree_ep_owner_fold": (
        "PROOF: runtimes/parallel.py::combine_twin_members reads moe.combine.korder_fp32 "
        "for EP admission. This historical fold is its proof counterpart; current placements "
        "keep pik_leaf_tree and record owner movement separately"
    ),
    "attention.core.mla:sm90_absorbed_segtree": (
        "UNGRADUATED: ops/attention/resolve.py::core_mla_impl selects this tested alternative "
        "when seg_tokens is present. models/glm4_7_flash/component_config.py does not carry "
        "that capacity fact, so the fleet selects fa3_absorbed_ns1"
    ),
}

ORPHAN_KINDS = ("ENGINE", "ALTERNATIVE", "PROOF", "UNGRADUATED")


@pytest.fixture(autouse=True)
def on_accelerator(monkeypatch):
    """Resolve as the fleet's 8xH100 node resolves, on whatever host this runs on.

    The ONE attribute ``ops/table.live_arch`` and ``ops/_dispatch.selected`` both read, so nothing
    here can be half pinned. No device is touched: a resolution imports a module and builds a
    closure.
    """
    return pin_arch(monkeypatch, ACCELERATOR)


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
    """The fleet is read off ``models/__init__.SUPPORTED``, so a sixth folder fails here.

    Without this the coverage claim would be "every model I remembered to list", which is the shape
    of statement that goes quietly false.
    """
    from isoexec.models import SUPPORTED

    declared = {"qwen3_5_35b" if folder == "qwen3_5_35b_a3b" else folder for folder in SUPPORTED}
    assert declared == set(FLEET) == set(TRAINER_TP1)


def test_the_declared_impls_no_placement_reaches_are_exactly_the_orphan_list():
    """Check the exact orphan set across admitted placements; skip only explicit placement
    refusals.
    """
    from isoexec.nn._seams import SeamError
    from isoexec.nn.component import PlacementError

    reached: set[str] = set(INSTALL_DEPENDENT)
    surveyed = 0
    for model in FLEET:
        for topology in SURVEY:
            try:
                census = _census(model, **topology)
            except (PlacementError, SeamError):
                continue
            surveyed += 1
            reached.update(f"{op}:{impl}" for op, impls in census.items() for impl in impls if impl != "none")

    assert surveyed >= len(FLEET), f"only {surveyed} placements survived the survey"

    registry = build_registry()
    declared = {f"{op}:{impl}" for op, spec in registry.ops.items() for impl in spec.impls}
    assert reached <= declared, f"a placement resolved an impl id no spec.py declares: {sorted(reached - declared)}"
    assert declared - reached == set(ORPHANS)


def test_every_orphan_says_which_kind_it_is():
    """The reasons are the deliverable, so their SHAPE is checked too.

    Reasons distinguish runtime attachment, retained alternatives, proof dependencies and
    ungraduated model configuration. Every remaining declaration needs one of these reasons.
    """
    unclassified = sorted(pair for pair, why in ORPHANS.items() if not why.startswith(ORPHAN_KINDS))
    assert not unclassified
