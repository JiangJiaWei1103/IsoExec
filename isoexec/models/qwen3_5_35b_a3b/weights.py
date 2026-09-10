"""Qwen3.5 weights: the logical sub-tensor table (with a ``ShardAxis`` each), the HF dialect map,
the packing recipes for HF's fused tensors, and the mandatory sharp-edges block.

Everything here is DATA over a ``ModelConfig`` (01 section 3): logical FQNs are the only names; HF
names reach them through ``DialectMap.renames`` (logical-or-physical name, HF key) plus
``PackingRecipe``s that split HF's fused physical tensors member-wise. Rows are MATERIALIZED per
layer (never patterns), so the deployment digest covers exactly the key set the loader will accept.

Logical FQN scheme (01 section 3.1; MTP namespace "mtp.{d}.*"):
  lm.embed.weight                         lm.final_norm.weight            lm.head.weight
  lm.layers.{i}.pre_attn_norm.weight      lm.layers.{i}.pre_mlp_norm.weight
  lm.layers.{i}.mixer.{q,gate,k,v,o,q_norm,k_norm}                       (softmax_gqa)
  lm.layers.{i}.mixer.{q,k,v,z,beta,alpha,conv_w,A_log,dt_bias,out_norm,o}   (linear_gdn)
  lm.layers.{i}.mlp.router.weight  lm.layers.{i}.mlp.experts.{e}.{gate,up,down}
  lm.layers.{i}.mlp.shared.{gate,up,down,expert_gate}                    (moe_topk)
  lm.layers.{i}.mlp.{gate,up,down}                                       (dense_mlp)
  mtp.{d}.{enorm,hnorm,final_norm}.weight  mtp.{d}.proj.weight  mtp.{d}.layers.<same vocabulary>

=====================================================================================================
SHARP EDGES (the numbers below protect bits; read before touching any of them)
=====================================================================================================
1. ZERO-CENTERED NORMS. Every decoder RMSNorm (input_layernorm, post_attention_layernorm, final
   norm, q_norm, k_norm, and the MTP enorm/hnorm/norm) is HF `Qwen3_5*RMSNorm`, which computes
   `x_hat * (1 + w)` with `w` initialized to ZERO. The checkpoint stores w = gamma - 1 (means ~0.03,
   0.32, ...); the logical tensor holds exactly the stored w and the op executes (1 + w). Never
   "fix" the weights by adding 1, and never load them into a plain RMSNorm.
2. GDN OUTPUT NORM IS *NOT* ZERO-CENTERED IN THE CHECKPOINT BUT IS HELD ZERO-CENTERED. HF
   `linear_attn.norm.weight` is `RMSNormGated` (weight initialized to ONES, `w * x_hat * silu(z)`),
   stored fp32 with mean ~0.88. The PRODUCTION numerics (Megatron trainer via Megatron-Bridge's
   RMSNorm2ZeroCenteredRMSNormMapping, and the engine after the first weight sync) are
   `(1 + w') * x_hat * silu(z)` with `w' = bf16(w_fp32 - 1)`. The unified model declares
   `out_norm="gated_rms_zero_centered"`, holds bf16 `gamma - 1`, and the loader applies the
   `ones_centered_to_zero_centered` VALUE TRANSFORM (subtract 1 in fp32, then cast). The M2 oracle
   gate decided this (M1 had held fp32 gamma as stored, which is a different rounding schedule).
3. A_log IS fp32 IN THE CHECKPOINT BUT HELD bf16; dt_bias IS bf16 IN BOTH. The production trainer
   holds A_log as a bf16 parameter (params_dtype) and syncs that value to the engine, so bf16 IS the
   production semantics; the kernel computes `g = -exp(A_log.float()) * softplus(a.float() + dt_bias)`
   in fp32 from the bf16 values. The loader casts fp32 -> bf16 (RNE) at load. The derived `-exp(A_log)`
   cache is a derived-from-weights cache: declared and invalidated on weight_version change.
4. SSM RECURRENT STATE IS fp32 (`mamba_ssm_dtype: float32`) -- a region pin of gdn.core / the "ssm"
   StateSpec dtype, never a config knob.
5. PARTIAL ROTARY 0.25: rope acts on the first head_dim*0.25 = 64 of 256 dims of q and k (neox
   rotate_half layout), the remaining 192 dims pass through. The mrope_section (11,11,10) sums to
   32 = 64/2 rotary pairs; for text-only inputs the three mrope position rows are identical, so
   interleaved MRoPE reduces exactly to 1-D RoPE (text-only v1 binds pos="attn").
6. q_proj CARRIES THE OUTPUT GATE PER HEAD: HF q_proj is [heads * head_dim * 2, H], viewed
   [heads, 2*head_dim] and chunked -> per head: head_dim rows of q, then head_dim rows of gate.
   The recipe is `gqa_grouped` with ONE HEAD PER GROUP (see PACKING_NOTES); a plain concat split
   silently swaps q and gate for every head but the first.
7. GDN in_proj_qkv IS q | k | v CONCAT (key_dim, key_dim, value_dim = 2048, 2048, 4096); z, a
   (alpha, decay) and b (beta, update gate) are SEPARATE tensors in Qwen3.5 (Qwen3-Next fused them
   as in_proj_qkvz / in_proj_ba -- a different dialect; those keys REFUSE here). conv1d.weight
   [8192, 1, 4] runs over the same q|k|v channel concat: shard() must split conv_w SEGMENT-WISE
   (CONV_W_SEGMENTS), never as one uniform column split.
8. ROUTED EXPERTS ARE STACKED 3-D IN THE DECODER BUT PER-EXPERT 2-D UNDER mtp.: decoder
   `mlp.experts.gate_up_proj` is [E, 2*I, H] (per expert: I rows of gate then I rows of up) and
   `mlp.experts.down_proj` is [E, H, I]; `mtp.layers.0.mlp.experts.{e}.{gate,up,down}_proj.weight`
   are ordinary 2-D. Both feed the SAME logical per-expert tensors.
9. ROUTER: fp32 softmax -> top-k -> renormalize (unconditional in HF 5.8; there is no
   norm_topk_prob key) -> cast. The router weight is held fp32 (exact upcast of the bf16 checkpoint
   value) because the contracted router GEMM runs fp32 today (models/qwen3_5.py gemm_census).
10. MTP: HF names are `mtp.pre_fc_norm_embedding` (enorm), `mtp.pre_fc_norm_hidden` (hnorm),
    `mtp.fc` (fused_eh projection [H, 2H] over concat(enorm(embed), hnorm(hidden))), `mtp.norm`
    (final norm), `mtp.layers.0.*`; the HF glue names carry NO depth index, so this dialect can
    express depth 1 only. `mtp_use_dedicated_embeddings=false`: MTP reads lm.embed.weight (a
    declared replica under the TieDecl rule; there is no mtp embed tensor).
11. tie_word_embeddings IS FALSE: lm_head.weight is its own [248320, 2048] tensor; ties=().
12. VOCAB PADDING IS TP-INDEPENDENT: padded_vocab_size = round_up(248320, 128) = 248320 at import
    (NO padding for Qwen3.5); shard() handles per-TP divisibility (248320 / 8 = 31040). mcore's
    `make_vocab_size_divisible_by * TP` rule would make the padding vary with layout -- forbidden
    (invariant 7). The granule is 128, not 1024, because the TP=1 Megatron oracle serves the
    unpadded head and every padded zero-weight row would enter the softmax normalizer of every
    logprob (real-weight 9B gate: 248832 rows would change all of them).
=====================================================================================================
"""

from __future__ import annotations

from ...schema import (
    GDN,
    Attn,
    DialectMap,
    ModelConfig,
    PackingRecipe,
    Row,
    decoder_rows,
    layer_ns,
    n_decoder,
)
from ..dialect import DialectError

HF_DIALECT_NAME = "hf_qwen3_5"

# HF key prefixes that are KNOWN and IGNORED BY DESIGN (text-only v1 models no vision tower).
IGNORED_HF_PREFIXES: tuple[str, ...] = ("model.visual.",)

# conv1d's channel axis is the in_proj_qkv concat; shard() splits it per segment (sharp edge 7).
CONV_W_SEGMENTS: tuple[str, ...] = ("q", "k", "v")

PACKING_NOTES: dict[str, str] = {
    "q_gate_packed": "gqa_grouped with num_q_heads groups; per group: head_dim rows of q then head_dim rows of gate",
    "qkv_packed": "concat along dim 0: q [key_dim], k [key_dim], v [value_dim]",
    "gate_up_packed": "concat along dim 0 of (e.gate, e.up) for e in 0..E-1, viewed as [E, 2*I, H]",
    "down_packed": "concat along dim 0 of e.down for e in 0..E-1, viewed as [E, H, I]",
}


# The per-kind sub-tensor vocabularies (with ShardAxis and held dtype) are OWNED BY THE KIND in
# ``common/vocabulary.py`` (01 section 4.2 registration gate); this module re-exports them so the HF
# dialect map below is derived against the very rows the meta-constructed model registers.
from ...common.vocabulary import (  # noqa: E402
    LogicalTensor,
    attention_vocabulary,
    dense_vocabulary,
    gdn_vocabulary,
    moe_vocabulary,
    row_vocabulary,
    sub_tensor_table,
)

# Value transforms the HF dialect needs beyond renames/recipes (applied by the loader in fp32 BEFORE
# the cast to the held dtype; the inverse applies on export). Keyed by transform id.
ONES_TO_ZERO_CENTERED = "ones_centered_to_zero_centered"  # w_logical = w_hf - 1  (sharp edge 2)
VALUE_TRANSFORMS: dict[str, str] = {ONES_TO_ZERO_CENTERED: "logical = hf - 1.0 (fp32), then cast to the held dtype"}


def hf_value_transforms(cfg: ModelConfig) -> dict[str, str]:
    """logical FQN -> transform id, for every logical tensor whose HF value is not held as-is.
    Qwen3.5: every GDN ``out_norm`` (HF ones-centered gamma -> held zero-centered gamma - 1)."""
    out: dict[str, str] = {}
    for i, (mixer, _) in enumerate(cfg.layers):
        if isinstance(mixer, GDN) and mixer.out_norm == "gated_rms_zero_centered":
            out[f"{layer_ns(cfg, i)}.mixer.out_norm"] = ONES_TO_ZERO_CENTERED
    return out


# --------------------------------------------------------------------------------------------------
# the HF dialect map (materialized per config)
# --------------------------------------------------------------------------------------------------


def _hf_layer_prefix(cfg: ModelConfig, i: int) -> str:
    """The HF key prefix of row ``i``: a decoder layer, or the MTP row at its depth."""
    n = n_decoder(cfg)
    return f"model.language_model.layers.{i}." if i < n else f"mtp.layers.{i - n}."


def _row_rows(cfg: ModelConfig, i: int, layer: Row) -> tuple[list[tuple[str, str]], list[PackingRecipe]]:
    ns, hf = layer_ns(cfg, i), _hf_layer_prefix(cfg, i)
    in_mtp = i >= n_decoder(cfg)
    m, mlp = layer
    renames: list[tuple[str, str]] = [(f"{ns}.pre_attn_norm.weight", f"{hf}input_layernorm.weight")]
    recipes: list[PackingRecipe] = []
    if isinstance(m, Attn):
        if m.out_gate is not None:
            renames.append((f"{ns}.mixer.q_gate_packed", f"{hf}self_attn.q_proj.weight"))
            recipes.append(
                PackingRecipe(
                    f"{ns}.mixer.q_gate_packed",
                    (f"{ns}.mixer.q", f"{ns}.mixer.gate"),
                    "gqa_grouped",
                )
            )
        else:
            renames.append((f"{ns}.mixer.q", f"{hf}self_attn.q_proj.weight"))
        renames += [
            (f"{ns}.mixer.k", f"{hf}self_attn.k_proj.weight"),
            (f"{ns}.mixer.v", f"{hf}self_attn.v_proj.weight"),
            (f"{ns}.mixer.o", f"{hf}self_attn.o_proj.weight"),
            (f"{ns}.mixer.q_norm", f"{hf}self_attn.q_norm.weight"),
            (f"{ns}.mixer.k_norm", f"{hf}self_attn.k_norm.weight"),
        ]
    elif isinstance(m, GDN):
        renames.append((f"{ns}.mixer.qkv_packed", f"{hf}linear_attn.in_proj_qkv.weight"))
        recipes.append(
            PackingRecipe(
                f"{ns}.mixer.qkv_packed",
                (f"{ns}.mixer.q", f"{ns}.mixer.k", f"{ns}.mixer.v"),
                "concat",
            )
        )
        renames += [
            (f"{ns}.mixer.z", f"{hf}linear_attn.in_proj_z.weight"),
            (f"{ns}.mixer.alpha", f"{hf}linear_attn.in_proj_a.weight"),
            (f"{ns}.mixer.beta", f"{hf}linear_attn.in_proj_b.weight"),
            (f"{ns}.mixer.conv_w", f"{hf}linear_attn.conv1d.weight"),
            (f"{ns}.mixer.A_log", f"{hf}linear_attn.A_log"),
            (f"{ns}.mixer.dt_bias", f"{hf}linear_attn.dt_bias"),
            (f"{ns}.mixer.out_norm", f"{hf}linear_attn.norm.weight"),
            (f"{ns}.mixer.o", f"{hf}linear_attn.out_proj.weight"),
        ]
    else:
        raise DialectError(f"{ns}: no HF rows for mixer {type(m).__name__}")
    renames.append((f"{ns}.pre_mlp_norm.weight", f"{hf}post_attention_layernorm.weight"))
    if mlp.is_moe:
        renames.append((f"{ns}.mlp.router.weight", f"{hf}mlp.gate.weight"))
        E = mlp.num_experts
        if in_mtp:  # per-expert 2-D under mtp. (sharp edge 8)
            for e in range(E):
                renames += [
                    (
                        f"{ns}.mlp.experts.{e}.gate",
                        f"{hf}mlp.experts.{e}.gate_proj.weight",
                    ),
                    (f"{ns}.mlp.experts.{e}.up", f"{hf}mlp.experts.{e}.up_proj.weight"),
                    (
                        f"{ns}.mlp.experts.{e}.down",
                        f"{hf}mlp.experts.{e}.down_proj.weight",
                    ),
                ]
        else:  # stacked 3-D in the decoder
            renames += [
                (f"{ns}.mlp.experts.gate_up_packed", f"{hf}mlp.experts.gate_up_proj"),
                (f"{ns}.mlp.experts.down_packed", f"{hf}mlp.experts.down_proj"),
            ]
            gate_up = tuple(x for e in range(E) for x in (f"{ns}.mlp.experts.{e}.gate", f"{ns}.mlp.experts.{e}.up"))
            down = tuple(f"{ns}.mlp.experts.{e}.down" for e in range(E))
            recipes += [
                PackingRecipe(f"{ns}.mlp.experts.gate_up_packed", gate_up, "concat"),
                PackingRecipe(f"{ns}.mlp.experts.down_packed", down, "concat"),
            ]
        if mlp.shared_intermediate:
            renames += [
                (f"{ns}.mlp.shared.gate", f"{hf}mlp.shared_expert.gate_proj.weight"),
                (f"{ns}.mlp.shared.up", f"{hf}mlp.shared_expert.up_proj.weight"),
                (f"{ns}.mlp.shared.down", f"{hf}mlp.shared_expert.down_proj.weight"),
                (f"{ns}.mlp.shared.expert_gate", f"{hf}mlp.shared_expert_gate.weight"),
            ]
    else:
        renames += [
            (f"{ns}.mlp.gate", f"{hf}mlp.gate_proj.weight"),
            (f"{ns}.mlp.up", f"{hf}mlp.up_proj.weight"),
            (f"{ns}.mlp.down", f"{hf}mlp.down_proj.weight"),
        ]
    return renames, recipes


def hf_dialect_map(cfg: ModelConfig) -> DialectMap:
    """The materialized HF dialect map for this config: (logical-or-physical name, HF key) rows for
    every LM tensor of the checkpoint, plus the recipes that split HF's fused tensors."""
    renames: list[tuple[str, str]] = [
        ("lm.embed.weight", "model.language_model.embed_tokens.weight"),
        ("lm.final_norm.weight", "model.language_model.norm.weight"),
    ]
    if not cfg.tied_head:
        renames.append(("lm.head.weight", "lm_head.weight"))
    recipes: list[PackingRecipe] = []
    for i, layer in enumerate(decoder_rows(cfg)):
        r, p = _row_rows(cfg, i, layer)
        renames += r
        recipes += p
    if cfg.mtp is not None:
        if cfg.mtp.depth != 1:
            raise DialectError(
                f"{HF_DIALECT_NAME}: HF MTP glue names (mtp.fc, mtp.pre_fc_norm_*, mtp.norm) carry no depth index; "
                f"depth {cfg.mtp.depth} is not expressible in this dialect"
            )
        if cfg.mtp.proj != "fused_eh":
            raise DialectError(f"{HF_DIALECT_NAME}: mtp.fc is a fused_eh projection; got {cfg.mtp.proj!r}")
        renames += [
            ("mtp.0.enorm.weight", "mtp.pre_fc_norm_embedding.weight"),
            ("mtp.0.hnorm.weight", "mtp.pre_fc_norm_hidden.weight"),
            ("mtp.0.proj.weight", "mtp.fc.weight"),
            ("mtp.0.final_norm.weight", "mtp.norm.weight"),
        ]
        n = n_decoder(cfg)
        r, p = _row_rows(cfg, n, cfg.layers[n])
        renames += r
        recipes += p
    return DialectMap(name=HF_DIALECT_NAME, renames=tuple(renames), recipes=tuple(recipes))


def hf_key_to_logical(hf_key: str, dmap: DialectMap) -> tuple[str, ...] | None:
    """The logical tensor(s) an HF key feeds: a 1-tuple for a plain rename, the recipe members for a
    fused tensor, ``None`` for a known-and-ignored key (vision tower). Unknown keys REFUSE."""
    if any(hf_key.startswith(p) for p in IGNORED_HF_PREFIXES):
        return None
    by_hf = {hf: name for name, hf in dmap.renames}
    if hf_key not in by_hf:
        raise DialectError(
            f"{dmap.name}: unknown HF weight key {hf_key!r} (no rename row; refusing rather than guessing)"
        )
    name = by_hf[hf_key]
    for recipe in dmap.recipes:
        if recipe.physical == name:
            return recipe.members
    return (name,)


def check_dialect_covers(cfg: ModelConfig, dmap: DialectMap) -> None:
    """Every rename target is a logical tensor or a recipe physical; every recipe member is a logical
    tensor; every logical tensor is reachable from exactly one HF key (aliases excepted)."""
    table = sub_tensor_table(cfg)
    physical = {r.physical: r for r in dmap.recipes}
    reached: dict[str, str] = {}
    for name, hf in dmap.renames:
        targets = physical[name].members if name in physical else (name,)
        for t in targets:
            if t not in table:
                raise DialectError(f"{dmap.name}: rename/recipe target {t!r} is not a logical tensor")
            if t in reached:
                raise DialectError(f"{dmap.name}: logical {t!r} fed by both {reached[t]!r} and {hf!r}")
            reached[t] = hf
    missing = sorted(set(table) - set(reached))
    if missing:
        raise DialectError(
            f"{dmap.name}: logical tensors with no HF source: {missing[:10]}{'...' if len(missing) > 10 else ''}"
        )


__all__ = [
    "HF_DIALECT_NAME",
    "IGNORED_HF_PREFIXES",
    "CONV_W_SEGMENTS",
    "PACKING_NOTES",
    "ONES_TO_ZERO_CENTERED",
    "VALUE_TRANSFORMS",
    "hf_value_transforms",
    "LogicalTensor",
    "attention_vocabulary",
    "gdn_vocabulary",
    "moe_vocabulary",
    "dense_vocabulary",
    "row_vocabulary",
    "sub_tensor_table",
    "hf_dialect_map",
    "hf_key_to_logical",
    "check_dialect_covers",
]
