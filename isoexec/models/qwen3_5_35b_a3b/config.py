"""Qwen3.5 canonical config: the one-way HF importer for ``qwen3_5_moe`` (35B-A3B: GDN 3:1 hybrid +
softmax-renorm MoE + 1 MTP row) and ``qwen3_5`` (9B: same hybrid, dense MLP), plus the two tiny
synthetic variants the oracle track uses.

Every HF key is read explicitly with a pinned default (lint L3); unknown architecture-relevant keys
refuse with the key name; the HF dict is never mutated (L5). The result is a fully materialized layer
table -- ``full_attention_interval`` / ``layer_types`` are importer inputs only.

``import_hf(hf)`` returns the config. The defaults it filled and the keys it ignored are NOT on the
config: they are import provenance, not model definition, and carrying them there put a dict of prose
inside the digest of what the model IS. ``import_hf_report(hf)`` returns ``(cfg, assumed_defaults)``
for the caller that wants them.

Text-only v1: ``vision_config`` is recorded as ignored-by-design; the MRoPE facts ARE kept on the
config (``Attn.mrope_section`` / ``mrope_interleaved``) because a multimodal forward reads them, and
for text-only inputs all three position rows coincide so interleaved MRoPE reduces exactly to the
1-D rope the text layers run.
"""

from __future__ import annotations

from typing import Any, Mapping

from ...schema import GDN, Attn, Mlp, ModelConfig, Mtp, Row, validate_config
from ..dialect import (
    DialectError,
    HFConfigReader,
    expand_layer_types,
    normalize_rope,
    round_up,
)
from ..precision import ForwardPrecision, expand_precision
from .profile import (
    CPR_CHUNK_SIZE,
    VOCAB_PAD_MULTIPLE,
    check_structural_constraints,
    precision_variants,
)

HF_DIALECT = "hf_qwen3_5"

# model_type of the (text) config -> MoE?
_TEXT_MODEL_TYPES: dict[str, bool] = {
    "qwen3_5_moe_text": True,
    "qwen3_5_text": False,
    "qwen3_5_moe": True,  # a text config handed over bare with the composite type
    "qwen3_5": False,
}
_COMPOSITE_MODEL_TYPES: dict[str, bool] = {"qwen3_5_moe": True, "qwen3_5": False}
_KNOWN_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5ForCausalLM",
    }
)


def _rope_fields(rope: dict[str, Any], head_dim: int) -> dict[str, Any]:
    """The rope half of an ``Attn`` row, checked against the head geometry it will run on."""
    if rope["rope_type"] != "default" or rope["scaling"] is not None:
        raise DialectError(
            f"{HF_DIALECT}: rope_type {rope['rope_type']!r} / scaling not supported for Qwen3.5 (default only)"
        )
    out: dict[str, Any] = {
        "rope_theta": float(rope["rope_theta"]),
        "partial_rotary": float(rope["partial_rotary_factor"]),
        "rope_style": "neox",
        "mrope_section": None,
        "mrope_interleaved": False,
    }
    if rope["mrope_section"] is not None:
        rotary_half = int(head_dim * rope["partial_rotary_factor"]) // 2
        if sum(rope["mrope_section"]) != rotary_half:
            raise DialectError(
                f"{HF_DIALECT}: mrope_section {rope['mrope_section']} sums to {sum(rope['mrope_section'])}, expected "
                f"rotary_dim/2 = {rotary_half}"
            )
        if rope["mrope_interleaved"] is None:
            raise DialectError(f"{HF_DIALECT}: mrope_section without mrope_interleaved; the layout is never inferred")
        out["mrope_section"] = tuple(rope["mrope_section"])
        out["mrope_interleaved"] = bool(rope["mrope_interleaved"])
    return out


def import_hf_report(
    hf_config: Mapping[str, Any], *, dialect: str = HF_DIALECT
) -> tuple[ModelConfig, dict[str, object]]:
    """``import_hf`` plus the import provenance: every default the importer filled and every key it
    ignored by design, keyed by its dotted HF path."""
    if dialect != HF_DIALECT:
        raise DialectError(f"unknown dialect {dialect!r}; this importer speaks {HF_DIALECT!r}")
    root = HFConfigReader(hf_config, dialect=dialect)
    assumed = root.assumed_defaults

    model_type = root.take("model_type")
    if root.has("text_config"):
        if model_type not in _COMPOSITE_MODEL_TYPES:
            raise DialectError(f"{dialect}: unknown model_type {model_type!r}; known {sorted(_COMPOSITE_MODEL_TYPES)}")
        text = root.sub("text_config")
        text_type = text.take("model_type", f"{model_type}_text")
        if text_type not in _TEXT_MODEL_TYPES or _TEXT_MODEL_TYPES[text_type] != _COMPOSITE_MODEL_TYPES[model_type]:
            raise DialectError(
                f"{dialect}: text_config.model_type {text_type!r} does not match model_type {model_type!r}"
            )
        is_moe = _COMPOSITE_MODEL_TYPES[model_type]
        root.ignore(
            "vision_config",
            "vision tower not modeled in text-only v1 (multimodal=None)",
        )
        root.ignore(
            "language_model_only",
            "composite-checkpoint flag (whether the vision tower ships); text-only v1 models the text half either way",
        )
    else:
        if model_type not in _TEXT_MODEL_TYPES:
            raise DialectError(f"{dialect}: unknown model_type {model_type!r}; known {sorted(_TEXT_MODEL_TYPES)}")
        text = root
        is_moe = _TEXT_MODEL_TYPES[model_type]

    archs = tuple(root.take("architectures", ()))
    unknown_archs = sorted(set(archs) - _KNOWN_ARCHITECTURES)
    if unknown_archs:
        raise DialectError(f"{dialect}: unknown architectures {unknown_archs}; known {sorted(_KNOWN_ARCHITECTURES)}")
    assumed["architectures"] = list(archs)

    # tie_word_embeddings may sit at either level (v4 vs v5 layouts); both must agree.
    tie_root = root.take("tie_word_embeddings", None, record=False) if root.has("tie_word_embeddings") else None
    tie_text = (
        text.take("tie_word_embeddings", None, record=False)
        if text is not root and text.has("tie_word_embeddings")
        else None
    )
    if tie_root is not None and tie_text is not None and tie_root != tie_text:
        raise DialectError(
            f"{dialect}: tie_word_embeddings disagrees between root ({tie_root}) and text_config ({tie_text})"
        )
    tie = tie_root if tie_root is not None else tie_text
    if tie is None:
        tie = False
        assumed["tie_word_embeddings"] = False
    tie = bool(tie)

    # --- geometry -------------------------------------------------------------------------------
    hidden = int(text.take("hidden_size"))
    num_layers = int(text.take("num_hidden_layers"))
    num_heads = int(text.take("num_attention_heads"))
    num_kv = int(text.take("num_key_value_heads"))
    head_dim = int(text.take("head_dim", hidden // num_heads))
    vocab = int(text.take("vocab_size"))
    eps = float(text.take("rms_norm_eps"))
    if bool(text.take("attention_bias", False)):
        raise DialectError(f"{dialect}: attention_bias is False on every Qwen3.5 checkpoint; a biased QKV has no impl")
    text.take_pinned(
        "hidden_act",
        ("silu",),
        "silu",
        why="activation is silu_mul in every Qwen3.5 MLP",
    )
    text.take_pinned(
        "attn_output_gate",
        (True,),
        True,
        why="HF 5.8 Qwen3.5 attention gates its output unconditionally",
    )
    # The GATE FUNCTION is architecture, not a default: Qwen3.5 (35B-A3B, 9B) applies sigmoid, while
    # Qwen3.6-27B declares `output_gate_type: "swish"`. Reading it explicitly is the point of lint L3 --
    # inferring "sigmoid" because the older checkpoints used it would execute the wrong function on
    # 3.6 and every logprob would be wrong while every gate still looked green.
    out_gate = text.take_pinned(
        "output_gate_type",
        ("sigmoid", "swish"),
        "sigmoid",
        why="absent on Qwen3.5 checkpoints, whose gate is sigmoid; Qwen3.6 states it",
    )
    text.take_pinned(
        "mamba_ssm_dtype",
        ("float32",),
        "float32",
        why="ssm state dtype is a gdn.core region pin (fp32)",
    )
    text.ignore(
        "max_position_embeddings",
        "capacity fact (host/engine sizing), not model numerics",
    )
    text.ignore("router_aux_loss_coef", "trainer-side loss coefficient, not model numerics")

    lin_kh = int(text.take("linear_num_key_heads"))
    lin_vh = int(text.take("linear_num_value_heads"))
    lin_kd = int(text.take("linear_key_head_dim"))
    lin_vd = int(text.take("linear_value_head_dim"))
    lin_conv = int(text.take("linear_conv_kernel_dim"))

    # mlp_only_layers appears in BOTH the MoE and the dense configs (always empty); a non-empty list
    # would make those layers dense with a geometry the MoE config cannot express.
    mlp_only = text.take("mlp_only_layers", [])
    if list(mlp_only) != []:
        raise DialectError(
            f"{dialect}: mlp_only_layers={list(mlp_only)} not supported (Qwen3.5 has a uniform MLP kind)"
        )

    layer_types = expand_layer_types(text, num_layers)
    if "sliding_attention" in layer_types:
        raise DialectError(f"{dialect}: sliding_attention layers are not part of Qwen3.5")

    rope = normalize_rope(text, default_partial_rotary_factor=1.0)
    rope_fields = _rope_fields(rope, head_dim)

    mtp_depth = int(text.take("mtp_num_hidden_layers", 0))
    text.take_pinned(
        "mtp_use_dedicated_embeddings",
        (False,),
        False,
        why="MTP reads lm.embed.weight as a declared replica (A29)",
    )

    # --- MLP -----------------------------------------------------------------------------------
    if is_moe:
        num_experts = int(text.take("num_experts"))
        top_k = int(text.take("num_experts_per_tok"))
        expert_inter = int(text.take("moe_intermediate_size"))
        shared_inter = int(text.take("shared_expert_intermediate_size"))
        # HF 5.8 renormalizes unconditionally and has no norm_topk_prob key; if a config spells one
        # it must say True. decoder_sparse_step / mlp_only_layers select dense layers -- none here.
        text.take_pinned(
            "norm_topk_prob",
            (True,),
            True,
            why="Qwen3.5 renormalizes top-k probs unconditionally",
        )
        text.take_pinned("decoder_sparse_step", (1,), 1, why="every Qwen3.5 layer is MoE")
        mlp = Mlp(
            intermediate_size=expert_inter,
            num_experts=num_experts,
            top_k=top_k,
            shared_intermediate=shared_inter,
            routing="softmax_renorm",
            activation="silu_mul",
        )
    else:
        mlp = Mlp(intermediate_size=int(text.take("intermediate_size")), activation="silu_mul")

    # --- mixers ---------------------------------------------------------------------------------
    attn = Attn(
        num_q_heads=num_heads,
        num_kv_heads=num_kv,
        head_dim=head_dim,
        qk_norm="rms_zero_centered",
        out_gate=out_gate,
        **rope_fields,
    )
    gdn = GDN(
        num_key_heads=lin_kh,
        num_value_heads=lin_vh,
        key_head_dim=lin_kd,
        value_head_dim=lin_vd,
        conv_kernel=lin_conv,
        chunk_size=CPR_CHUNK_SIZE,
        out_norm="gated_rms_zero_centered",  # sharp edge 2: held as gamma-1 (bf16), executed (1+w)
    )
    assumed["linear_attn.chunk_size"] = CPR_CHUNK_SIZE
    assumed["linear_attn.out_norm"] = (
        "gated_rms_zero_centered: HF RMSNormGated stores ones-centered fp32 gamma; the model holds bf16 "
        "(gamma - 1) and executes (1 + w) -- the production trainer/engine numerics (weights.py sharp edge 2)"
    )

    rows: tuple[Row, ...] = tuple((attn if lt == "full_attention" else gdn, mlp) for lt in layer_types)
    mtp = None
    if mtp_depth > 0:
        # MTP rows MIRROR the last decoder row (mcore's clone-of-last convention; HF ships no MTP
        # geometry), and they are appended to the one layer table rather than held in a second one.
        rows = rows + tuple(rows[-1] for _ in range(mtp_depth))
        mtp = Mtp(depth=mtp_depth, proj="fused_eh", share_weights=False)
        assumed["mtp.row"] = "mirrors the last decoder row (mcore clone-of-last; HF ships no MTP config)"
        assumed["mtp.proj"] = "fused_eh (mtp.fc over concat(enorm(embed), hnorm(hidden)))"

    assumed["padded_vocab"] = f"round_up(vocab_size, {VOCAB_PAD_MULTIPLE}); TP-independent"

    text.finish()
    if text is not root:
        root.finish()

    cfg = ModelConfig(
        model_id=f"{model_type}/{num_layers}x{hidden}",
        hidden=hidden,
        vocab=vocab,
        padded_vocab=round_up(vocab, VOCAB_PAD_MULTIPLE),
        norm="rms_zero_centered",
        rms_eps=eps,
        tied_head=tie,
        mtp=mtp,
        layers=rows,
    )
    validate_config(cfg)
    bad = check_structural_constraints(cfg)
    if bad:
        raise DialectError(f"{dialect}: imported config violates Qwen3.5 structural constraints: {bad}")
    return cfg, dict(sorted(assumed.items()))


def import_hf(hf_config: Mapping[str, Any], *, dialect: str = HF_DIALECT) -> ModelConfig:
    """One-way import of a Qwen3.5 HF ``config.json`` dict into the canonical ``ModelConfig``."""
    return import_hf_report(hf_config, dialect=dialect)[0]


config_from_hf = import_hf


def precision_for(cfg: ModelConfig, variant: str) -> dict[str, ForwardPrecision]:
    """A published precision variant materialized over this config's census (wildcards expanded).
    Precision is a variant chosen beside the model, never a field of it."""
    if variant not in precision_variants:
        raise KeyError(f"unknown precision variant {variant!r}; published: {sorted(precision_variants)}")
    return expand_precision(precision_variants[variant], cfg)


# --------------------------------------------------------------------------------------------------
# tiny synthetic variants (oracle track) -- built THROUGH import_hf from literal HF-style dicts
# --------------------------------------------------------------------------------------------------

_TINY_TEXT_COMMON: dict[str, Any] = {
    "attention_bias": False,
    "attn_output_gate": True,
    "hidden_size": 256,
    "num_hidden_layers": 4,
    "full_attention_interval": 4,  # -> [linear, linear, linear, full]
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 8,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "linear_conv_kernel_dim": 4,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-6,
    "vocab_size": 2048,
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": False,
    "mamba_ssm_dtype": "float32",
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000000.0,
        "partial_rotary_factor": 0.25,
        "mrope_section": [3, 3, 2],  # sums to rotary_dim/2 = 8
        "mrope_interleaved": True,
    },
}

TINY_MOE_HF: dict[str, Any] = {
    "architectures": ["Qwen3_5MoeForCausalLM"],
    "model_type": "qwen3_5_moe",
    "tie_word_embeddings": False,
    "text_config": {
        **_TINY_TEXT_COMMON,
        "model_type": "qwen3_5_moe_text",
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 128,
        "shared_expert_intermediate_size": 128,
    },
}

TINY_DENSE_HF: dict[str, Any] = {
    "architectures": ["Qwen3_5ForCausalLM"],
    "model_type": "qwen3_5",
    "tie_word_embeddings": False,
    "text_config": {
        **_TINY_TEXT_COMMON,
        "model_type": "qwen3_5_text",
        "intermediate_size": 512,
    },
}


def tiny_configs() -> dict[str, ModelConfig]:
    """``{"tiny_moe": ..., "tiny_dense": ...}`` -- the oracle track's synthetic variants."""
    return {"tiny_moe": import_hf(TINY_MOE_HF), "tiny_dense": import_hf(TINY_DENSE_HF)}


__all__ = [
    "HF_DIALECT",
    "import_hf",
    "import_hf_report",
    "config_from_hf",
    "precision_for",
    "TINY_MOE_HF",
    "TINY_DENSE_HF",
    "tiny_configs",
]
