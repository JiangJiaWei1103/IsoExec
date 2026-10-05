"""Qwen checkpoint renames, packing recipes and held-value transforms. Attention packs q/gate per
head, GDN packs segmented q/k/v channels, and decoder experts use stacked tensors; MTP expert
keys remain per expert.
"""

from __future__ import annotations

from isoexec.schema import (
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
from isoexec.models.dialect import DialectError

HF_DIALECT_NAME = "hf_qwen3_5"

# HF key prefixes that are KNOWN and IGNORED by DESIGN (text-only v1 models no vision tower).
IGNORED_HF_PREFIXES: tuple[str, ...] = ("model.visual.",)

# conv1d's channel axis is the in_proj_qkv concat; shard() splits it per segment.
CONV_W_SEGMENTS: tuple[str, ...] = ("q", "k", "v")

PACKING_NOTES: dict[str, str] = {
    "q_gate_packed": "gqa_grouped with num_q_heads groups; per group: head_dim rows of q then head_dim rows of gate",
    "qkv_packed": "concat along dim 0: q [key_dim], k [key_dim], v [value_dim]",
    "gate_up_packed": "concat along dim 0 of (e.gate, e.up) for e in 0..E-1, viewed as [E, 2*I, H]",
    "down_packed": "concat along dim 0 of e.down for e in 0..E-1, viewed as [E, H, I]",
}


# The per-kind sub-tensor vocabularies (with ShardAxis and held dtype) are owned by the kind in
# ``schema/vocabulary.py`` (01 section 4.2 registration gate); this module re-exports them so the HF
# dialect map below is derived against the very rows the meta-constructed model registers.
from isoexec.schema import (  # noqa: E402
    LogicalTensor,
    attention_vocabulary,
    dense_vocabulary,
    gdn_vocabulary,
    moe_vocabulary,
    row_vocabulary,
    sub_tensor_table,
)

# Value transforms the HF dialect needs beyond renames/recipes (applied by the loader in fp32 before
# the cast to the held dtype; the inverse applies on export). Keyed by transform id.
ONES_TO_ZERO_CENTERED = "ones_centered_to_zero_centered"  # w_logical = w_hf - 1
VALUE_TRANSFORMS: dict[str, str] = {ONES_TO_ZERO_CENTERED: "logical = hf - 1.0 (fp32), then cast to the held dtype"}


def hf_value_transforms(cfg: ModelConfig) -> dict[str, str]:
    """logical FQN -> transform id, for every logical tensor whose HF value is not held as-is.
    Qwen3.5: every GDN ``out_norm`` (HF ones-centered gamma -> held zero-centered gamma - 1)."""
    out: dict[str, str] = {}
    for i, (mixer, _) in enumerate(cfg.layers):
        if isinstance(mixer, GDN) and mixer.out_norm == "gated_rms_zero_centered":
            out[f"{layer_ns(cfg, i)}.mixer.out_norm"] = ONES_TO_ZERO_CENTERED
    return out


# the HF dialect map (materialized per config)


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
        if in_mtp:  # per-expert 2-D under mtp.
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
    ignored = IGNORED_HF_PREFIXES + (("mtp.",) if cfg.mtp is None else ())
    return DialectMap(name=HF_DIALECT_NAME, renames=tuple(renames), recipes=tuple(recipes), ignored_prefixes=ignored)


def hf_key_to_logical(hf_key: str, dmap: DialectMap) -> tuple[str, ...] | None:
    """The logical tensor(s) an HF key feeds: a 1-tuple for a plain rename, the recipe members for a
    fused tensor, ``None`` for an owner-declared excluded namespace. Unknown keys refuse."""
    if any(hf_key.startswith(p) for p in (*IGNORED_HF_PREFIXES, *dmap.ignored_prefixes)):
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
