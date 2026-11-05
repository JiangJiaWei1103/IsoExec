"""Qwen3.5 profile: published precision variants, model-specific structural constraints and the
dense GEMM census.
"""

from __future__ import annotations

from ...schema import GDN, Attn, ModelConfig, decoder_rows, mtp_rows
from ..precision import ForwardPrecision

MODEL_ID = "qwen3_5"

# CPR chunk C: the single source (schema ``GDN.chunk_size``). Equals today's
# models/profile.py::ModelProfile.gdn_chunk_size (64) and vLLM's FLA_CHUNK_SIZE (64); the test
# suite pins the equality with the legacy profile.
CPR_CHUNK_SIZE = 64
# TP-independent vocab padding granule. 128, not mcore's `make_vocab_size_divisible_by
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
    """Violations of this profile's structural constraints (empty list == conforming).

    ``attention_interval``: decoder rows are GDN except every k-th row, ``(i + 1) % k == 0``, for one
    k in ``ADMITTED_FULL_ATTENTION_INTERVALS``. ``uniform_mlp``: every row has the same MLP kind and
    geometry. ``mtp_mirrors_last``: each MTP row equals the last decoder row. ``vocab_pad_128``:
    ``padded_vocab`` is a TP-independent multiple of ``VOCAB_PAD_MULTIPLE``. ``cpr_chunk``: every
    GDN row pins ``chunk_size=CPR_CHUNK_SIZE``.
    """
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
    "VOCAB_PAD_MULTIPLE",
    "precision_variants",
    "check_structural_constraints",
    "full_attention_interval",
    "ADMITTED_FULL_ATTENTION_INTERVALS",
    "HYBRID_FULL_ATTENTION_INTERVAL",
    "gemm_census",
]
