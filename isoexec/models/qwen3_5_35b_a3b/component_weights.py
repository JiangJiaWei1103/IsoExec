"""Qwen checkpoint mapping derived from the constructed model. Packing preserves per-head q/gate
order, segmented GDN q/k/v projections and decoder expert cubes; held gamma conventions
determine value transforms.
"""

from __future__ import annotations

from torch import nn

from isoexec.nn import GDN, MLP, Attention, MoE
from isoexec.schema import DialectMap, PackingRecipe
from isoexec.models.dialect import DialectError
from isoexec.models.qwen3_5_35b_a3b.model import Model

HF_DIALECT_NAME = "hf_qwen3_5"

#: HF key prefixes that are KNOWN and IGNORED by DESIGN (text-only v1 models no vision tower).
IGNORED_HF_PREFIXES: tuple[str, ...] = ("model.visual.",)

#: The HF prefixes of the three non-layer name spaces.
DECODER_PREFIX = "model.language_model."
MTP_PREFIX = "mtp."

#: ``conv1d.weight``'s channel axis is the ``in_proj_qkv`` concat; the shard splits it per segment
#: rather than uniformly. The segment sizes and unit counts are declared by the GDN
#: component's ``tensor_axes``; this names the segments for a reader.
CONV_W_SEGMENTS: tuple[str, ...] = ("q", "k", "v")

#: The three projections of a dense row's SwiGLU, in the checkpoint vocabulary's order. The 9B and
#: the 27B have these where the 35B-A3B has a router, an expert cube and a shared expert.
DENSE_MLP_ROLES: tuple[str, ...] = ("gate", "up", "down")

#: What each packed HF tensor is, in members-in-order form. The recipes below carry the geometry;
#: this is the sentence that geometry means.
PACKING_NOTES: dict[str, str] = {
    "q_gate_packed": "gqa_grouped with num_q_heads groups; per group: head_dim rows of q then head_dim rows of gate",
    "qkv_packed": "concat along dim 0: q [key_dim], k [key_dim], v [value_dim]",
    "gate_up_packed": "concat along dim 0 of (e.gate, e.up) for e in 0..E-1, viewed as [E, 2*I, H]",
    "down_packed": "concat along dim 0 of e.down for e in 0..E-1, viewed as [E, H, I]",
}

#: The one value transform this checkpoint needs. Applied by the loader in fp32 before the cast to
#: the held dtype; the inverse applies on export.
ONES_TO_ZERO_CENTERED = "ones_centered_to_zero_centered"
VALUE_TRANSFORMS: dict[str, str] = {
    ONES_TO_ZERO_CENTERED: "logical = hf - 1.0 (fp32), then cast to the held dtype",
}


# the mapping, derived from the model


def _attention_rows(mixer: Attention, ns: str, hf: str) -> tuple[list[tuple[str, str]], list[PackingRecipe]]:
    """A softmax row's renames, and the q|gate recipe when the row gates its output."""
    renames: list[tuple[str, str]] = []
    recipes: list[PackingRecipe] = []
    if mixer.out_gate is not None:
        renames.append((f"{ns}.mixer.q_gate_packed", f"{hf}self_attn.q_proj.weight"))
        recipes.append(
            PackingRecipe(f"{ns}.mixer.q_gate_packed", (f"{ns}.mixer.q", f"{ns}.mixer.gate"), "gqa_grouped")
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
    return renames, recipes


def _gdn_rows(mixer: GDN, ns: str, hf: str) -> tuple[list[tuple[str, str]], list[PackingRecipe]]:
    """A linear row's renames and the q|k|v in-projection recipe."""
    renames: list[tuple[str, str]] = [(f"{ns}.mixer.qkv_packed", f"{hf}linear_attn.in_proj_qkv.weight")]
    recipes = [
        PackingRecipe(
            f"{ns}.mixer.qkv_packed",
            tuple(f"{ns}.mixer.{role}" for role in CONV_W_SEGMENTS),
            "concat",
        )
    ]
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
    return renames, recipes


def _moe_rows(mlp: MoE, ns: str, hf: str, *, stacked: bool) -> tuple[list[tuple[str, str]], list[PackingRecipe]]:
    """A mixture's renames. ``stacked`` is the decoder's 3-D expert layout."""
    if mlp.ep_range is not None:
        # The map is a fact about the checkpoint, which holds every expert. Derived from a model
        # whose ``apply_placement`` has already pruned this rank's complement, it would silently
        # emit a partial rename table and the loader would report full coverage of half a model.
        raise DialectError(
            f"{ns}: this mixture has been placed at ep>1 and holds experts {mlp.ep_range}; the dialect map "
            f"is the global checkpoint's and must be derived from the unplaced (meta) model"
        )
    renames: list[tuple[str, str]] = [(f"{ns}.mlp.router.weight", f"{hf}mlp.gate.weight")]
    recipes: list[PackingRecipe] = []
    experts = range(mlp.num_experts)
    if not stacked:
        for e in experts:
            renames += [
                (f"{ns}.mlp.experts.{e}.gate", f"{hf}mlp.experts.{e}.gate_proj.weight"),
                (f"{ns}.mlp.experts.{e}.up", f"{hf}mlp.experts.{e}.up_proj.weight"),
                (f"{ns}.mlp.experts.{e}.down", f"{hf}mlp.experts.{e}.down_proj.weight"),
            ]
    else:
        renames += [
            (f"{ns}.mlp.experts.gate_up_packed", f"{hf}mlp.experts.gate_up_proj"),
            (f"{ns}.mlp.experts.down_packed", f"{hf}mlp.experts.down_proj"),
        ]
        gate_up = tuple(x for e in experts for x in (f"{ns}.mlp.experts.{e}.gate", f"{ns}.mlp.experts.{e}.up"))
        down = tuple(f"{ns}.mlp.experts.{e}.down" for e in experts)
        recipes += [
            PackingRecipe(f"{ns}.mlp.experts.gate_up_packed", gate_up, "concat"),
            PackingRecipe(f"{ns}.mlp.experts.down_packed", down, "concat"),
        ]
    if mlp.shared is not None:
        renames += [
            (f"{ns}.mlp.shared.gate", f"{hf}mlp.shared_expert.gate_proj.weight"),
            (f"{ns}.mlp.shared.up", f"{hf}mlp.shared_expert.up_proj.weight"),
            (f"{ns}.mlp.shared.down", f"{hf}mlp.shared_expert.down_proj.weight"),
        ]
        if mlp.shared.expert_gate is not None:
            renames.append((f"{ns}.mlp.shared.expert_gate", f"{hf}mlp.shared_expert_gate.weight"))
    return renames, recipes


def _dense_mlp_rows(mlp: MLP, ns: str, hf: str) -> tuple[list[tuple[str, str]], list[PackingRecipe]]:
    """Emit the dense MLP's three projection renames without expert packing."""
    del mlp
    return [(f"{ns}.mlp.{role}", f"{hf}mlp.{role}_proj.weight") for role in DENSE_MLP_ROLES], []


def _block_rows(block: nn.Module, *, ns: str, hf: str, stacked: bool):
    """Every rename and recipe of one decoder row, asked of the row's own modules."""
    renames: list[tuple[str, str]] = [(f"{ns}.pre_attn_norm.weight", f"{hf}input_layernorm.weight")]
    recipes: list[PackingRecipe] = []
    mixer = block.mixer
    if isinstance(mixer, Attention):
        r, p = _attention_rows(mixer, ns, hf)
    elif isinstance(mixer, GDN):
        r, p = _gdn_rows(mixer, ns, hf)
    else:
        raise DialectError(f"{ns}: no HF names for mixer {type(mixer).__name__}")
    renames += r
    recipes += p
    renames.append((f"{ns}.pre_mlp_norm.weight", f"{hf}post_attention_layernorm.weight"))
    # The MLP kind is read off the module, not off a config field: the map is derived from the
    # constructed model, so a row that was built dense names dense tensors and cannot be told
    # otherwise by a second reading of the checkpoint.
    if isinstance(block.mlp, MoE):
        r, p = _moe_rows(block.mlp, ns, hf, stacked=stacked)
    elif isinstance(block.mlp, MLP):
        r, p = _dense_mlp_rows(block.mlp, ns, hf)
    else:
        raise DialectError(f"{ns}: no HF names for mlp {type(block.mlp).__name__}")
    return renames + r, recipes + p


def hf_dialect_map(model: Model) -> DialectMap:
    """Build ordered renames and packing recipes for held model tensors, including unexecuted MTP
    tensors.
    """
    lm = model.lm
    renames: list[tuple[str, str]] = [
        ("lm.embed.weight", f"{DECODER_PREFIX}embed_tokens.weight"),
        ("lm.final_norm.weight", f"{DECODER_PREFIX}norm.weight"),
    ]
    if not lm.head.tied:
        renames.append(("lm.head.weight", "lm_head.weight"))
    recipes: list[PackingRecipe] = []
    for i, block in enumerate(lm.layers):
        r, p = _block_rows(block, ns=f"lm.layers.{i}", hf=f"{DECODER_PREFIX}layers.{i}.", stacked=True)
        renames += r
        recipes += p
    if len(model.mtp) > 1:
        raise DialectError(
            f"{HF_DIALECT_NAME}: the HF MTP glue names (mtp.fc, mtp.pre_fc_norm_*, mtp.norm) carry no depth "
            f"index, so depth {len(model.mtp)} is not expressible in this dialect (sharp edge 8)"
        )
    for d, row in enumerate(model.mtp):
        renames += [
            (f"mtp.{d}.enorm.weight", f"{MTP_PREFIX}pre_fc_norm_embedding.weight"),
            (f"mtp.{d}.hnorm.weight", f"{MTP_PREFIX}pre_fc_norm_hidden.weight"),
            (f"mtp.{d}.proj.weight", f"{MTP_PREFIX}fc.weight"),
            (f"mtp.{d}.final_norm.weight", f"{MTP_PREFIX}norm.weight"),
        ]
        r, p = _block_rows(
            row.get_submodule("layers"), ns=f"mtp.{d}.layers", hf=f"{MTP_PREFIX}layers.{d}.", stacked=False
        )
        renames += r
        recipes += p
    ignored = IGNORED_HF_PREFIXES + ((MTP_PREFIX,) if not model.mtp else ())
    return DialectMap(name=HF_DIALECT_NAME, renames=tuple(renames), recipes=tuple(recipes), ignored_prefixes=ignored)


def hf_value_transforms(model: Model) -> dict[str, str]:
    """Return checkpoint-to-held value transforms from each component's convention. The GDN output
    norm subtracts one when holding zero-centered gamma.
    """
    out: dict[str, str] = {}
    for ns, block in _rows(model):
        mixer = getattr(block, "mixer")
        if isinstance(mixer, GDN) and mixer.out_norm_convention == "gated_rms_zero_centered":
            out[f"{ns}.mixer.out_norm"] = ONES_TO_ZERO_CENTERED
    return out


def _rows(model: Model):
    """``(ns, block)`` for every row of the model, decoder rows then MTP rows."""
    for i, block in enumerate(model.lm.layers):
        yield f"lm.layers.{i}", block
    for d, row in enumerate(model.mtp):
        yield f"mtp.{d}.layers", row.get_submodule("layers")


def hf_key_to_logical(hf_key: str, dmap: DialectMap) -> tuple[str, ...] | None:
    """The logical tensor(s) an HF key feeds: a 1-tuple for a plain rename, the recipe members for a
    packed tensor, ``None`` for an owner-declared excluded namespace. Unknown keys refuse."""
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


def check_dialect_covers(model: Model, dmap: DialectMap) -> None:
    """Check that renames and recipes cover held parameters and synced buffers exactly once,
    accounting for tied aliases.
    """
    from isoexec.nn import inventory

    tensors = inventory(model)
    physical = {r.physical: r for r in dmap.recipes}
    reached: dict[str, str] = {}
    for name, hf in dmap.renames:
        for target in physical[name].members if name in physical else (name,):
            if target not in tensors:
                raise DialectError(f"{dmap.name}: rename/recipe target {target!r} is not a tensor of this model")
            if target in reached:
                raise DialectError(f"{dmap.name}: logical {target!r} fed by both {reached[target]!r} and {hf!r}")
            reached[target] = hf
    missing = sorted(set(tensors) - set(reached))
    if missing:
        raise DialectError(
            f"{dmap.name}: tensors with no HF source: {missing[:10]}{'...' if len(missing) > 10 else ''}"
        )


__all__ = [
    "CONV_W_SEGMENTS",
    "DECODER_PREFIX",
    "DENSE_MLP_ROLES",
    "HF_DIALECT_NAME",
    "IGNORED_HF_PREFIXES",
    "MTP_PREFIX",
    "ONES_TO_ZERO_CENTERED",
    "PACKING_NOTES",
    "VALUE_TRANSFORMS",
    "check_dialect_covers",
    "hf_dialect_map",
    "hf_key_to_logical",
    "hf_value_transforms",
]
