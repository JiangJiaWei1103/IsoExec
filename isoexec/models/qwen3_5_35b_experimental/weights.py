"""Qwen3.5/3.6 hybrid checkpoint mapping: HF names onto logical names, and every value transform.

The mapping is derived from the CONSTRUCTED MODEL, not from a config: :func:`hf_dialect_map` walks
``model.lm.layers`` and asks each row what its mixer and its MLP are. The logical names, the shapes,
the held dtypes and the shard axes all come from the modules that registered the parameters
(``isoexec.nn.inventory``), so this file owns exactly one thing -- what the CHECKPOINT calls each of
them, how HF packs several of them into one tensor, and where the stored value is not the held value.

Deriving from the MODEL is what lets one file serve the family: a dense 9B/27B row and a 35B-A3B
mixture row are told apart by asking the row what its ``mlp`` IS, not by re-reading a config field
beside the model that built it. Everything else on this page is common to all three.

=====================================================================================================
SHARP EDGES (the numbers below protect bits; read before touching any of them)
=====================================================================================================
1. ZERO-CENTERED NORMS. Every decoder RMSNorm (input_layernorm, post_attention_layernorm, the final
   norm, q_norm, k_norm, and the MTP enorm/hnorm/norm) is HF ``Qwen3_5*RMSNorm``, which computes
   ``x_hat * (1 + w)`` with ``w`` initialized to ZERO. The checkpoint stores ``w = gamma - 1``; the
   logical tensor holds exactly the stored ``w`` and the op executes ``(1 + w)``. There is NO value
   transform here -- the bytes are copied as they are. Never "fix" these weights by adding 1, and
   never load them into a plain RMSNorm. The convention is the parameter's identity and travels with
   its owner: ``RMSNorm(convention="rms_zero_centered")``, checked against the resolved kernel's own
   declaration at placement.
2. THE GDN OUT-NORM IS THE ONE THAT IS NOT. HF ``linear_attn.norm.weight`` is ``RMSNormGated``
   (weight initialized to ONES, ``w * x_hat * silu(z)``), stored fp32 with mean ~0.88. The
   PRODUCTION numerics -- the Megatron trainer through Megatron-Bridge's
   ``RMSNorm2ZeroCenteredRMSNormMapping``, and the engine after the first weight sync -- are
   ``(1 + w') * x_hat * silu(z)`` with ``w' = bf16(w_fp32 - 1)``. So the model declares
   ``out_norm="gated_rms_zero_centered"``, holds bf16 ``gamma - 1``, and the loader applies
   :data:`ONES_TO_ZERO_CENTERED`: subtract 1 IN FP32, then cast. Subtracting after the cast is a
   different rounding schedule and a different model.
3. ``A_log`` IS fp32 IN THE CHECKPOINT AND HELD bf16; ``dt_bias`` IS bf16 IN BOTH. The production
   trainer holds ``A_log`` as a bf16 parameter (params_dtype) and syncs THAT value to the engine, so
   bf16 IS the production semantics; the kernel computes
   ``g = -exp(A_log.float()) * softplus(a.float() + dt_bias)`` in fp32 from the bf16 values. The
   loader casts fp32 -> bf16 (round-to-nearest-even) at load. No value transform: a dtype cast is
   the loader's job and the held dtype is declared by ``isoexec/nn/gdn.py``.
4. THE ROUTER WEIGHT IS HELD fp32 while the checkpoint is bf16 -- an exact upcast, declared by
   ``isoexec/nn/moe.py::ROUTER_DTYPE``, because the router GEMM is fp32 and the top-k boundary is a
   DECISION: two logits a bf16 round apart select different experts.
5. ``q_proj`` CARRIES THE OUTPUT GATE PER HEAD. HF ``q_proj`` is ``[heads * head_dim * 2, H]``,
   viewed ``[heads, 2 * head_dim]``: per head, ``head_dim`` rows of q then ``head_dim`` rows of
   gate. The recipe is ``gqa_grouped`` with ONE HEAD PER GROUP; a plain concat split silently swaps
   q and gate for every head but the first.
6. ``conv1d.weight`` RUNS OVER A SEGMENTED CHANNEL AXIS. ``in_proj_qkv`` is the ``q | k | v`` concat
   (key_dim, key_dim, value_dim = 2048, 2048, 4096 on the shipped geometry) and ``conv1d.weight``
   ``[2*key_dim + value_dim, 1, 4]`` is one depthwise filter per channel of it. The three segments
   do NOT share a unit count -- q and k count KEY heads, v counts VALUE heads, and
   ``value_heads != key_heads`` on every shipped Qwen3.5 -- so the shard is segment-wise
   (:data:`CONV_W_SEGMENTS`, declared by ``isoexec/nn/gdn.py::tensor_axes``). One uniform column
   split cuts two of the three boundaries in the wrong place and still produces numbers. ``z``,
   ``a`` (alpha, decay) and ``b`` (beta, update gate) are SEPARATE tensors in Qwen3.5; Qwen3-Next
   fused them as ``in_proj_qkvz`` / ``in_proj_ba``, which is a different dialect and refuses here.
7. ROUTED EXPERTS ARE STACKED 3-D IN THE DECODER AND PER-EXPERT 2-D UNDER ``mtp.``. Decoder
   ``mlp.experts.gate_up_proj`` is ``[E, 2I, H]`` (per expert: I rows of gate then I rows of up) and
   ``mlp.experts.down_proj`` is ``[E, H, I]``; ``mtp.layers.0.mlp.experts.{e}.{gate,up,down}_proj``
   are ordinary 2-D. Both feed the SAME logical per-expert tensors.
8. MTP GLUE NAMES CARRY NO DEPTH INDEX: ``mtp.pre_fc_norm_embedding`` (enorm),
   ``mtp.pre_fc_norm_hidden`` (hnorm), ``mtp.fc`` (the fused-eh projection), ``mtp.norm`` (final
   norm), ``mtp.layers.0.*``. This dialect can therefore express depth 1 only, and says so.
   ``mtp_use_dedicated_embeddings=false``: MTP reads ``lm.embed.weight`` as a declared replica;
   there is no MTP embedding tensor.
9. ``tie_word_embeddings`` IS FALSE on this checkpoint: ``lm_head.weight`` is its own
   ``[248320, 2048]`` tensor and there are no ties. A tied checkpoint is one Parameter under two
   names, which the model expresses by identity and this file expresses by emitting no head rename.
=====================================================================================================
"""

from __future__ import annotations

from torch import nn

from ...nn import GDN, MLP, Attention, MoE
from ...schema import DialectMap, PackingRecipe
from ..dialect import DialectError
from .model import Model

HF_DIALECT_NAME = "hf_qwen3_5"

#: HF key prefixes that are KNOWN and IGNORED BY DESIGN (text-only v1 models no vision tower).
IGNORED_HF_PREFIXES: tuple[str, ...] = ("model.visual.",)

#: The HF prefixes of the three non-layer name spaces.
DECODER_PREFIX = "model.language_model."
MTP_PREFIX = "mtp."

#: ``conv1d.weight``'s channel axis is the ``in_proj_qkv`` concat; the shard splits it per segment
#: rather than uniformly (sharp edge 6). The segment sizes and unit counts are declared by the GDN
#: component's ``tensor_axes``; this names the segments for a reader.
CONV_W_SEGMENTS: tuple[str, ...] = ("q", "k", "v")

#: The three projections of a DENSE row's SwiGLU, in the checkpoint vocabulary's order. The 9B and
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

#: The one value transform this checkpoint needs. Applied by the loader in fp32 BEFORE the cast to
#: the held dtype; the inverse applies on export. Sharp edge 2.
ONES_TO_ZERO_CENTERED = "ones_centered_to_zero_centered"
VALUE_TRANSFORMS: dict[str, str] = {
    ONES_TO_ZERO_CENTERED: "logical = hf - 1.0 (fp32), then cast to the held dtype",
}


# --------------------------------------------------------------------------------------------------
# the mapping, derived from the model
# --------------------------------------------------------------------------------------------------


def _attention_rows(mixer: Attention, ns: str, hf: str) -> tuple[list[tuple[str, str]], list[PackingRecipe]]:
    """A softmax row's renames, and the q|gate recipe when the row gates its output (sharp edge 5)."""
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
    """A linear row's renames and the q|k|v in-projection recipe (sharp edge 6)."""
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
    """A mixture's renames. ``stacked`` is the decoder's 3-D expert layout (sharp edge 7)."""
    if mlp.ep_range is not None:
        # The map is a fact about the CHECKPOINT, which holds every expert. Derived from a model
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
    """A dense row's three projections -- the 9B and the 27B.

    Nothing is packed and nothing is stacked: ``gate`` and ``up`` are two HF tensors and two logical
    tensors, so there is no recipe to go with them. The mixture's SHARED expert has the same three
    roles under a different HF prefix, which is why the two are separate functions rather than one
    with a prefix argument -- the names are the checkpoint's, and the checkpoint spells them apart.
    """
    del mlp
    return [(f"{ns}.mlp.{role}", f"{hf}mlp.{role}_proj.weight") for role in DENSE_MLP_ROLES], []


def _block_rows(block: nn.Module, *, ns: str, hf: str, stacked: bool):
    """Every rename and recipe of ONE decoder row, asked of the row's own modules."""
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
    # The MLP kind is read off the MODULE, not off a config field: the map is derived from the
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
    """The materialized HF dialect map of ``model``: one ``(logical-or-physical name, HF key)`` row
    for every tensor of the checkpoint, plus the recipes that split HF's packed tensors.

    Materialized per row rather than expressed as patterns, so the key set the loader will accept is
    exactly the key set the deployment digest covers.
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
            row.layers, ns=f"mtp.{d}.layers", hf=f"{MTP_PREFIX}layers.{d}.", stacked=False
        )
        renames += r
        recipes += p
    return DialectMap(name=HF_DIALECT_NAME, renames=tuple(renames), recipes=tuple(recipes))


def hf_value_transforms(model: Model) -> dict[str, str]:
    """``logical FQN -> transform id`` for every tensor whose HF value is not the held value.

    Qwen3.5 has exactly one: the GDN gated out-norm, stored ones-centred and held zero-centred
    (sharp edge 2). It is keyed on the GDN component's OWN declared convention, so a row built with
    ``out_norm="gated_rms"`` -- which holds gamma itself -- gets no transform, and the two cannot
    disagree about which is which.
    """
    out: dict[str, str] = {}
    for ns, block in _rows(model):
        mixer = block.mixer
        if isinstance(mixer, GDN) and mixer.out_norm_convention == "gated_rms_zero_centered":
            out[f"{ns}.mixer.out_norm"] = ONES_TO_ZERO_CENTERED
    return out


def _rows(model: Model):
    """``(ns, block)`` for every row of the model, decoder rows then MTP rows."""
    for i, block in enumerate(model.lm.layers):
        yield f"lm.layers.{i}", block
    for d, row in enumerate(model.mtp):
        yield f"mtp.{d}.layers", row.layers


def hf_key_to_logical(hf_key: str, dmap: DialectMap) -> tuple[str, ...] | None:
    """The logical tensor(s) an HF key feeds: a 1-tuple for a plain rename, the recipe members for a
    packed tensor, ``None`` for a known-and-ignored key (the vision tower). Unknown keys REFUSE."""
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


def check_dialect_covers(model: Model, dmap: DialectMap) -> None:
    """Every rename target is a tensor of ``model`` or a recipe physical, every recipe member is a
    tensor, and every tensor is reachable from exactly one HF key.

    The inventory is the authority for what tensors exist -- the modules that registered them -- so
    this is a check between the checkpoint's names and the model, with no third table in between.
    """
    from ...nn import inventory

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
