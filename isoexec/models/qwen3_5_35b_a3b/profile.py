"""Qwen3.5 profile: claims, evidence, tolerances, published precision variants, model-specific
structural constraints, and the sharp-edge index. Data only (round-4 D1: no per-model contract.py).

The claim/evidence/tolerance rows are today's ``models/qwen3_5.py`` facts ported verbatim as data
(they reuse the shipped fact dataclasses from ``models/profile.py``, which validate themselves).
"""

from __future__ import annotations

from dataclasses import dataclass

from ...schema import GDN, Attn, ModelConfig, decoder_rows, mtp_rows
from ..precision import ForwardPrecision

MODEL_ID = "qwen3_5"

# CPR chunk C: the single source (schema ``GDN.chunk_size``). Equals today's
# models/profile.py::ModelProfile.gdn_chunk_size (64) and vLLM's FLA_CHUNK_SIZE (64); the test
# suite pins the equality with the legacy profile.
CPR_CHUNK_SIZE = 64
# Recurrent-state dtype: a region pin of gdn.core / the "ssm" StateSpec, never a config knob.
SSM_STATE_DTYPE = "fp32"
# TP-independent vocab padding granule (sharp edge 12). 128, not mcore's `make_vocab_size_divisible_by
# * TP` (layout-dependent, forbidden by invariant 7) and not 1024: the TP=1 Megatron oracle serves the
# UNPADDED 248320-row head (real-weight 9B gate), and any zero-weight row the head grows enters the
# softmax normalizer of every logprob, so the padding must not exceed what the oracle executes.
# 248320 is already a multiple of 128 (and of 8, so 248320 / TP is whole at TP 1/2/4/8): Qwen3.5
# gets no padding; shard() carries the per-TP divisibility.
VOCAB_PAD_MULTIPLE = 128

# --------------------------------------------------------------------------------------------------
# published precision variants: RunConfig.precision_variant selects one; it materializes into
# ModelConfig.precision (wildcards expand over the census at serialization). `logprobs.head` is the
# frozen fp32-out region (A36); router scoring is fp32 (never quantized).
# --------------------------------------------------------------------------------------------------


# ------------------------------------------------------------------------------------------------
# Claim facts. Inlined from the deleted bridge-era ``models/profile.py`` (its ``ModelProfile`` --
# the structural-facts record that drove the old ``policy.derive_selections`` -- is superseded by
# the canonical ``ModelConfig`` plus the generic ``build_contract``; only the CLAIM records, which
# are evidence about this model, survive).
# ------------------------------------------------------------------------------------------------


class ProfileError(ValueError):
    """Raised on a malformed claim: one that would hash as evidence while constraining nothing."""


@dataclass(frozen=True)
class TopologyAxisFact:
    """One parallelism axis's proven envelope, declared with the gate that proved it.

    ``kind="invariant"`` needs a ``domain`` and a ``proof``; ``kind="pinned"`` one ``degree`` and its
    ``collective_plan``. An absent axis means "no claim", never "any value".
    """

    axis: str
    kind: str
    degree: "int | None" = None
    collective_plan: "str | None" = None
    domain: tuple = ()
    proof: "str | None" = None

    def __post_init__(self) -> None:
        if self.kind not in ("pinned", "invariant"):
            raise ProfileError(f"topology axis {self.axis!r}: unknown kind {self.kind!r}")
        if self.proof is not None and not self.proof.strip():
            raise ProfileError(f"topology axis {self.axis!r}: empty proof ref names no gate")
        if self.kind == "pinned":
            if self.degree is None or self.collective_plan is None:
                raise ProfileError(f"topology axis {self.axis!r}: pinned requires degree and collective_plan")
            if self.degree < 1:
                raise ProfileError(
                    f"topology axis {self.axis!r}: pinned degree {self.degree} is not a deployable degree (>= 1); "
                    "a runtime reporting it would MATCH the claim"
                )
        elif not self.domain or not self.proof:
            raise ProfileError(
                f"topology axis {self.axis!r}: invariant requires a non-empty proven domain AND a proof ref "
                "(the colocated gate that measured it); an unproven domain is not declarable"
            )
        elif len(set(self.domain)) < 2:
            raise ProfileError(
                f"topology axis {self.axis!r}: invariance over the single degree {sorted(set(self.domain))} is a "
                "tautology, not an invariance claim; pin the axis instead"
            )


@dataclass(frozen=True)
class StateFact:
    """One engine-side state pool's lifecycle fact: what invalidates it, and the ``ref`` naming the
    existing hook (``"path/inside/isoexec.py::symbol"``) that implements the invalidation."""

    state_id: str
    invalidated_by: tuple
    replay_safe: bool
    ref: str

    def __post_init__(self) -> None:
        if not self.state_id or not self.invalidated_by or not self.ref:
            raise ProfileError(
                f"state fact {self.state_id!r}: requires a non-empty invalidated_by and a ref naming the "
                "existing hook (a claim with no implementing hook is prose)"
            )


@dataclass(frozen=True)
class ToleranceFact:
    """An accepted numeric envelope for one case pair. Bounds are decimal STRINGS (threshold text,
    hashed as declared), never parsed floats."""

    case_pair: tuple
    bounds: tuple
    attributed_to: tuple = ()

    def __post_init__(self) -> None:
        import math

        if len(self.case_pair) != 2 or not self.bounds:
            raise ProfileError(f"tolerance fact {self.case_pair!r}: requires a 2-case pair and bounds")
        for k, v in self.bounds:
            try:
                parsed = float(v)
            except (TypeError, ValueError):
                raise ProfileError(f"tolerance fact {self.case_pair!r}: bound {k}={v!r} is not a decimal string")
            if not math.isfinite(parsed):  # "nan"/"inf" parse fine and make the gate's comparison vacuous
                raise ProfileError(
                    f"tolerance fact {self.case_pair!r}: bound {k}={v!r} is not a finite threshold; "
                    "a gate comparing against it admits everything"
                )


def _variant(gemm_impl: str) -> dict[str, ForwardPrecision]:
    return {
        "*": ForwardPrecision(gemm_impl=gemm_impl),
        "logprobs.head": ForwardPrecision(gemm_impl=gemm_impl, boundary_out_dtype="fp32"),
        "moe.route_score": ForwardPrecision(gemm_impl=gemm_impl, boundary_out_dtype="fp32"),
    }


precision_variants: dict[str, dict[str, ForwardPrecision]] = {
    "bf16_triton": _variant("triton_batch_invariant"),
    "bf16_cublaslt": _variant("cublaslt_pinned"),
}

# --------------------------------------------------------------------------------------------------
# claims (ported from models/qwen3_5.py::PROFILE / CPR_PROFILE)
# --------------------------------------------------------------------------------------------------

TOPOLOGY: tuple[TopologyAxisFact, ...] = (
    TopologyAxisFact(
        axis="TP",
        kind="invariant",
        domain=(1, 2, 4, 8),
        proof="ops/collectives/tests/test_bf16_leaf_scheme_cpu.py",
    ),
    TopologyAxisFact(
        axis="SP",
        kind="invariant",
        domain=(0, 1),
        proof="ops/collectives/tests/test_tree_reduce_scatter_cpu.py",
    ),
    TopologyAxisFact(axis="PP", kind="pinned", degree=1, collective_plan="none"),
    TopologyAxisFact(
        axis="CP",
        kind="pinned",
        degree=1,
        collective_plan="none",
        proof="ops/gdn/gdn_sm90/tests/test_packed_meta_cache_cpu.py",
    ),
)

STATES: tuple[StateFact, ...] = (
    StateFact(
        state_id="engine_prefix_cache",
        invalidated_by=("weight_sync",),
        replay_safe=True,
        ref="lifecycle/ordering.py::check_prefix_cache_flush_on_sync",
    ),
    StateFact(
        state_id="gdn_recurrent_state",
        invalidated_by=("weight_sync", "sleep_wake"),
        replay_safe=True,
        ref="ops/gdn/gdn_sm90/gdn_cpr_sleep.py::_reset_layer",
    ),
)

# --------------------------------------------------------------------------------------------------
# graph replay
# --------------------------------------------------------------------------------------------------
# The replay-neutrality evidence a capturing host needs. ``build_contract`` refuses any non-eager
# regime the profile publishes no claim for, so an ABSENT field -- which is what this was -- forced
# every buildable contract eager before any host was consulted.
#
# ``engine_decode`` under ``full`` is the one regime measured. It is what vLLM's FULL_DECODE_ONLY
# dispatches: the graph wraps ``GPUModelRunner.model.__call__`` and is replayed for PURE-DECODE
# batches only; anything carrying a prefill runs eager, which is why there is no ``engine_prefill``
# claim and a run that asked for one would be refused rather than silently unclaimed.
#
# The claim is not an assumption that replay is bit-neutral. Section 2.9 argues it should be -- our
# kernels are batch-invariant, so pad-and-replay cannot perturb a real row's reduction order -- but
# that is a claim ABOUT OUR KERNELS, so the ref names the gate that measured it end to end rather
# than the argument that predicts it: gate_vllm_engine compares engine logprobs against the eager
# host's ``trainer_score`` bitwise, and with ``--cudagraph`` it does so through the captured graph.
#
# v3 RESIDUE: this whole field, and the ``graph_replay_bitwise`` claim machinery under it, belong to
# the schema-v3 capture-declaration design. Design v4 (2026-09-05) deletes ``ImplSpec.capture`` and
# states capture as host-owned with no per-impl declaration, so the migration should reconsider
# whether a profile-published replay claim survives at all. Kept here at its minimum -- one tuple --
# because it is what the shipped builder demands, not because it is being invested in.
# One claim per (case, regime) -- `contract/validate` refuses a duplicate -- so the ref names BOTH
# gates that measured this regime rather than carrying a second triple.
GRAPH_REPLAY: tuple[tuple[str, str, str], ...] = (
    (
        "engine_decode",
        "full",
        "debug branch: examples/validation/gate_vllm_engine.py --cudagraph: engine==trainer_score bitwise "
        "with vLLM FULL_DECODE_ONLY capture, all four batch compositions. AND "
        "debug branch: examples/validation/gate_sglang_engine.py --capture (M7-S1 part 3): SGLang whole-graph "
        "DECODE capture (cuda_graph_backend_decode='full', prefill 'disabled', no padding) == the "
        "same gate with capture off == trainer_score, bitwise on tiny_qwen35_{attn,moe,dense}; the "
        "two hybrids run the pre-forward cpr boundary driver, and the negative control (driver "
        "installed, servicing nothing) reds exactly the two chunk-boundary sequences",
    ),
)

# CPR is the only contracted GDN algorithm (schema section 3): the exact-zero envelope.
TOLERANCES: tuple[ToleranceFact, ...] = (
    ToleranceFact(
        case_pair=("engine_decode", "trainer_score"),
        bounds=(("abs_diff_max_max", "0.0"), ("abs_diff_mean_max", "0.0")),
    ),
)

EVIDENCE: tuple[tuple[str, str], ...] = (
    (
        "hf_modeling",
        "transformers 5.8.0 models/qwen3_5_moe/modeling_qwen3_5_moe.py (q_proj per-head q|gate, "
        "fp32 softmax->topk->renorm router, (1+w) norms, ones-centered RMSNormGated, neox partial rope)",
    ),
    (
        "checkpoint",
        "Qwen/Qwen3.5-35B-A3B-Base@0f08130 model.safetensors.index.json (LM key set; A_log fp32, "
        "dt_bias bf16, linear_attn.norm fp32 mean~0.88, experts stacked [E,2I,H]/[E,H,I], mtp per-expert)",
    ),
    (
        "legacy_profile",
        "models/qwen3_5.py (topology/state/tolerance facts; gdn_chunk_size 64)",
    ),
)

# --------------------------------------------------------------------------------------------------
# model-specific structural constraints (01 section 1: declared in the profile, never universal)
# --------------------------------------------------------------------------------------------------

#: The ``full_attention_interval`` values a Qwen3.5 HF config may state and this profile admits: row
#: ``i`` is softmax attention iff ``(i + 1) % k == 0`` (``config.py`` materializes the row table that
#: way, and ``make_tiny_qwen35.py`` writes ``layer_types`` from the same expression).
#:
#: ``4`` is the released 35B and 9B checkpoints' 3:1 hybrid. ``1`` is uniform full attention, and it
#: is admitted because a real HF config can state it and the design admits a config when a checkpoint
#: reads it -- not as a special case for a test fixture. It is the shape the prefix-caching and
#: chunked-prefill L3 cases land on first: with no GDN rows there is no recurrent state to resume, so
#: the joint-lattice question those cases exist to answer is separable from the attention one.
#:
#: DEVIATION from the v3 profile, which admitted 4 alone.
ADMITTED_FULL_ATTENTION_INTERVALS: tuple[int, ...] = (1, 4)

#: The interval of the released checkpoints; the one a violating table is reported against.
HYBRID_FULL_ATTENTION_INTERVAL = 4

STRUCTURAL_CONSTRAINTS: tuple[tuple[str, str], ...] = (
    (
        "attention_interval",
        "decoder rows are GDN except every k-th (index (i+1) % k == 0), which is softmax attention, "
        f"for one k in {ADMITTED_FULL_ATTENTION_INTERVALS} stated by the HF config's "
        "full_attention_interval: 4 (the released 3:1 hybrid) or 1 (uniform full attention)",
    ),
    (
        "uniform_mlp",
        "every row (decoder and MTP) has the same MLP kind and geometry",
    ),
    (
        "mtp_mirrors_last",
        "each MTP row equals the last decoder row",
    ),
    (
        "vocab_pad_128",
        f"padded_vocab is a multiple of {VOCAB_PAD_MULTIPLE} and TP-independent",
    ),
    ("cpr_chunk", f"every GDN row pins chunk_size={CPR_CHUNK_SIZE}"),
)


def full_attention_interval(cfg: ModelConfig) -> int | None:
    """The ``full_attention_interval`` this row table states, or ``None`` when it states none.

    Read back off the MATERIALIZED rows rather than off the HF config, because the row table is what
    every host executes and ``ModelConfig`` is the only thing this check is given. The two are the
    same statement: ``config.py`` builds row ``i`` as attention iff ``(i + 1) % k == 0``.
    """
    dec = decoder_rows(cfg)
    if not dec:
        return None
    for k in ADMITTED_FULL_ATTENTION_INTERVALS:
        if all(isinstance(m, Attn) == ((i + 1) % k == 0) for i, (m, _) in enumerate(dec)):
            return k
    return None


def check_structural_constraints(cfg: ModelConfig) -> list[str]:
    """Violations of STRUCTURAL_CONSTRAINTS (empty list == conforming)."""
    bad: list[str] = []
    dec = decoder_rows(cfg)
    if dec and full_attention_interval(cfg) is None:
        # No admitted interval describes this table. Report it against the released checkpoints'
        # 3:1 hybrid, per row, because that is the shape a drifting importer is nearly always
        # missing -- a table that is entirely attention has already been admitted above.
        for i, (mixer, _) in enumerate(dec):
            want_attn = (i + 1) % HYBRID_FULL_ATTENTION_INTERVAL == 0
            if want_attn and not isinstance(mixer, Attn):
                bad.append(f"attention_interval: layer {i} should be softmax attention")
            if not want_attn and not isinstance(mixer, GDN):
                bad.append(f"attention_interval: layer {i} should be GDN")
    for i, (mixer, _) in enumerate(dec):
        if isinstance(mixer, GDN) and mixer.chunk_size != CPR_CHUNK_SIZE:
            bad.append(f"cpr_chunk: layer {i} chunk_size {mixer.chunk_size} != {CPR_CHUNK_SIZE}")
    mlps = {mlp for _, mlp in cfg.layers}
    if len(mlps) != 1:
        bad.append("uniform_mlp: MLP kind or geometry differs across rows")
    if cfg.mtp is not None and dec:
        last = dec[-1]
        for d, layer in enumerate(mtp_rows(cfg)):
            if layer != last:
                bad.append(f"mtp_mirrors_last: mtp row {d} differs from the last decoder row")
    if cfg.padded_vocab % VOCAB_PAD_MULTIPLE != 0:
        bad.append(f"vocab_pad_128: padded_vocab {cfg.padded_vocab} not a multiple of {VOCAB_PAD_MULTIPLE}")
    return bad


SHARP_EDGES: tuple[str, ...] = (
    "decoder/qk/final/MTP norms are zero-centered (1+w); checkpoint stores w = gamma-1",
    "GDN out_norm (linear_attn.norm) is ones-centered fp32 in the checkpoint; HELD zero-centered bf16 (gamma-1), executed (1+w)",
    "A_log fp32 and dt_bias bf16 in the checkpoint; both HELD bf16 (production params_dtype); -exp(A_log) is a derived cache",
    "ssm recurrent state fp32 (mamba_ssm_dtype) -- region pin, not a knob",
    "partial rotary 0.25 (64 of 256 dims), neox; mrope (11,11,10) reduces to 1-D rope for text",
    "q_proj packs q|gate PER HEAD (gqa_grouped, one head per group)",
    "in_proj_qkv is q|k|v concat; z/a/b separate; conv_w channel axis mirrors the concat",
    "decoder experts stacked [E,2I,H] / [E,H,I]; MTP experts per-expert 2-D",
    "router: fp32 softmax -> topk -> renormalize (unconditional); router weight held fp32",
    "MTP glue: pre_fc_norm_embedding=enorm, pre_fc_norm_hidden=hnorm, fc=fused_eh proj, norm=final; depth 1 only",
    "tie_word_embeddings=false; ties=()",
    "vocab padding round_up(vocab, 128), TP-independent: 248320 -> 248320 (no padding; the TP=1 oracle serves the unpadded head)",
)


@dataclass(frozen=True)
class UnifiedProfile:
    model_id: str
    topology: tuple[TopologyAxisFact, ...]
    states: tuple[StateFact, ...]
    tolerances: tuple[ToleranceFact, ...]
    #: ``(case, regime, gate ref)`` triples -- the ``graph_replay_bitwise`` evidence a capturing host
    #: needs from ``build_contract``. Empty means "this model has never been measured under capture",
    #: which is a refusal, not a default.
    graph_replay: tuple[tuple[str, str, str], ...]
    evidence: tuple[tuple[str, str], ...]
    precision_variants: dict[str, dict[str, ForwardPrecision]]
    structural_constraints: tuple[tuple[str, str], ...]
    sharp_edges: tuple[str, ...]


PROFILE = UnifiedProfile(
    model_id=MODEL_ID,
    topology=TOPOLOGY,
    states=STATES,
    tolerances=TOLERANCES,
    graph_replay=GRAPH_REPLAY,
    evidence=EVIDENCE,
    precision_variants=precision_variants,
    structural_constraints=STRUCTURAL_CONSTRAINTS,
    sharp_edges=SHARP_EDGES,
)


def gemm_census(config, *, tp: int, etp: int) -> list:
    """Every dense 2-D GEMM this model runs through the batch-invariant matmul, at a concrete
    ``(tp, etp)`` -- DERIVED FROM THE CANONICAL CONFIG, never hard-coded dims.

    (The bridge-era census in the deleted ``models/qwen3_5.py`` hard-coded the 35B-A3B widths, so on
    any other checkpoint it censused shapes that never ran and missed the ones that did -- the
    ``(2048,1) shexp.gate`` self-check failure the tiny-model runs kept reporting.)

    Row-parallel sites are absent (pik calls cuBLASLt directly), as are the routed experts (the
    batched/indexed expert kernels consume them).
    """
    from ...ops.mm.mm_shapes import GemmSite, dtype_of
    from ...schema import MLA

    bf16, fp32 = dtype_of("bf16"), dtype_of("fp32")
    tp, etp = max(1, int(tp)), max(1, int(etp or tp))
    if any(isinstance(mixer, MLA) and mixer.num_q_heads % tp for mixer, _ in decoder_rows(config)):
        raise ValueError('MLA head count must be divisible by TP before deriving GEMM shapes')
    h = config.hidden
    sites: dict[tuple, GemmSite] = {}

    def add(name, K, N, dtype, axis, calls):
        if N <= 0:
            return
        key = (name, K, N, dtype, axis)
        prev = sites.get(key)
        sites[key] = GemmSite(name, K, N, dtype, axis, (prev.calls if prev else 0) + calls)

    for mixer, mlp in decoder_rows(config):
        if isinstance(mixer, Attn):
            width = mixer.num_q_heads * mixer.head_dim + 2 * mixer.num_kv_heads * mixer.head_dim
            if mixer.out_gate is not None:
                width += mixer.num_q_heads * mixer.head_dim  # Qwen3.5 gates its attention output
            add("attn.qkv", h, width // tp, bf16, "tp", 1)
        elif isinstance(mixer, GDN):
            width = 2 * mixer.key_dim + 2 * mixer.value_dim + 2 * mixer.num_value_heads  # q,k | v,z | beta,alpha
            add("gdn.in_proj_qkvzba", h, width // tp, bf16, "tp", 1)
        elif isinstance(mixer, MLA):
            add("mla.q_down", h, mixer.q_lora_rank, bf16, "none", 1)
            add("mla.q_up", mixer.q_lora_rank, mixer.num_q_heads * mixer.head_dim // tp, bf16, "tp", 1)
            add("mla.kv_down", h, mixer.kv_lora_rank + mixer.qk_rope_head_dim, bf16, "none", 1)
        if mlp.is_moe:
            add("moe.router", h, mlp.num_experts, fp32, "none", 1)
            if mlp.shared_intermediate:
                if mlp.shared_expert_gate:
                    add("shexp.gate", h, 1, bf16, "none", 1)
                add("shexp.fc1", h, 2 * mlp.shared_intermediate // tp, bf16, "tp", 1)
        else:
            add("mlp.fc1", h, 2 * mlp.intermediate_size // tp, bf16, "tp", 1)

    add("lm_head", h, config.padded_vocab // tp, bf16, "tp", 1)
    return sorted(sites.values(), key=lambda g: (g.name, g.K, g.N))


__all__ = [
    "MODEL_ID",
    "CPR_CHUNK_SIZE",
    "SSM_STATE_DTYPE",
    "VOCAB_PAD_MULTIPLE",
    "precision_variants",
    "TOPOLOGY",
    "STATES",
    "TOLERANCES",
    "GRAPH_REPLAY",
    "EVIDENCE",
    "STRUCTURAL_CONSTRAINTS",
    "check_structural_constraints",
    "full_attention_interval",
    "ADMITTED_FULL_ATTENTION_INTERVALS",
    "HYBRID_FULL_ATTENTION_INTERVAL",
    "SHARP_EDGES",
    "UnifiedProfile",
    "PROFILE",
    "gemm_census",
]
