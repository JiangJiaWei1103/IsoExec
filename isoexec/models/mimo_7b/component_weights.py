"""MiMo checkpoint names mapped from the constructed model. Each tensor is an ordinary rename with
unchanged values and plain-gamma conventions; auxiliary MTP keys are excluded explicitly.
"""

from __future__ import annotations

from torch import nn

from isoexec.nn import MLP, Attention
from isoexec.schema import DialectMap
from isoexec.models.dialect import DialectError
from isoexec.models.mimo_7b.model import Model

HF_DIALECT_NAME = "hf_mimo"

#: The HF prefix of the decoder's own tensors. The head sits outside it, as ``lm_head.weight``.
DECODER_PREFIX = "model."

#: The projection roles of one softmax row, in the order the checkpoint vocabulary lists them.
PROJECTION_ROLES: tuple[str, ...] = ("q", "k", "v", "o")

#: The roles that also carry a bias. ``o_proj`` has none on this architecture.
BIAS_ROLES: tuple[str, ...] = ("q", "k", "v")

#: The dense MLP's three projections.
MLP_ROLES: tuple[str, ...] = ("gate", "up", "down")

#: The MTP head's sixteen tensor suffixes, exactly as the released checkpoint spells them. Closed on
#: purpose: unknown keys under ``model.mtp_layers.`` still refuse.
EXCLUDED_MTP_ROLES: tuple[str, ...] = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "token_layernorm.weight",
    "hidden_layernorm.weight",
    "input_proj.weight",
    "final_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.q_proj.bias",
    "self_attn.k_proj.weight",
    "self_attn.k_proj.bias",
    "self_attn.v_proj.weight",
    "self_attn.v_proj.bias",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)

#: The exact HF keys the loader drops. ``model.mtp_layers.0.`` only: this dialect has read one MTP
#: depth and refuses a second rather than generalizing the index.
EXCLUDED_MTP_KEYS: frozenset[str] = frozenset(f"model.mtp_layers.0.{role}" for role in EXCLUDED_MTP_ROLES)

#: MiMo packs nothing. Named so that "this checkpoint has no packed tensors" is a statement a reader
#: can find, rather than the absence of a section.
PACKING_NOTES: dict[str, str] = {}

#: MiMo transforms nothing. Sharp edge 1 says why the plain-gamma convention is not one of these.
VALUE_TRANSFORMS: dict[str, str] = {}


# the mapping, derived from the model


def _attention_rows(mixer: Attention, ns: str, hf: str) -> list[tuple[str, str]]:
    """Emit four projection renames and three QKV biases. Reject gated or q/k-normalized rows,
    which require a different checkpoint dialect.
    """
    if mixer.out_gate is not None:
        raise DialectError(
            f"{ns}: this row gates its output ({mixer.out_gate!r}), and MiMo's ``q_proj`` is q alone; a "
            f"gated row's q|gate packing is the Qwen3.5 dialect's (q_gate_packed), not this one's"
        )
    if mixer.qk_norm is not None:
        raise DialectError(
            f"{ns}: this row has a q/k norm ({mixer.qk_norm!r}), which MiMo checkpoints do not ship and "
            f"this dialect has no names for"
        )
    renames = [(f"{ns}.mixer.{role}", f"{hf}self_attn.{role}_proj.weight") for role in PROJECTION_ROLES]
    if mixer.qkv_bias:
        renames += [(f"{ns}.mixer.{role}_bias", f"{hf}self_attn.{role}_proj.bias") for role in BIAS_ROLES]
    return renames


def _mlp_rows(mlp: MLP, ns: str, hf: str) -> list[tuple[str, str]]:
    """A dense row's three projections. Nothing is packed, so there is no recipe to go with them."""
    del mlp
    return [(f"{ns}.mlp.{role}", f"{hf}mlp.{role}_proj.weight") for role in MLP_ROLES]


def _block_rows(block: nn.Module, *, ns: str, hf: str) -> list[tuple[str, str]]:
    """Emit both norms, then mixer and MLP renames. This order is part of the deployment digest and
    differs from parameter-registration order.
    """
    renames: list[tuple[str, str]] = [
        (f"{ns}.pre_attn_norm.weight", f"{hf}input_layernorm.weight"),
        (f"{ns}.pre_mlp_norm.weight", f"{hf}post_attention_layernorm.weight"),
    ]
    mixer = block.mixer
    if not isinstance(mixer, Attention):
        raise DialectError(f"{ns}: no HF names for mixer {type(mixer).__name__}")
    renames += _attention_rows(mixer, ns, hf)
    if not isinstance(block.mlp, MLP):
        raise DialectError(f"{ns}: no HF names for mlp {type(block.mlp).__name__}")
    return renames + _mlp_rows(block.mlp, ns, hf)


def hf_dialect_map(model: Model) -> DialectMap:
    """Build the exact ordered checkpoint mapping for held model tensors. This family needs no
    packing recipes.
    """
    lm = model.lm
    renames: list[tuple[str, str]] = [
        ("lm.embed.weight", f"{DECODER_PREFIX}embed_tokens.weight"),
        ("lm.final_norm.weight", f"{DECODER_PREFIX}norm.weight"),
    ]
    if not lm.head.tied:
        renames.append(("lm.head.weight", "lm_head.weight"))
    for i, block in enumerate(lm.layers):
        renames += _block_rows(block, ns=f"lm.layers.{i}", hf=f"{DECODER_PREFIX}layers.{i}.")
    return DialectMap(name=HF_DIALECT_NAME, renames=tuple(renames), recipes=())


def hf_value_transforms(model: Model) -> dict[str, str]:
    """Validate plain-gamma conventions and return no value transforms. Checkpoint values are held
    unchanged.
    """
    out: dict[str, str] = {}
    for ns, block in _rows(model):
        for role, norm in (("pre_attn_norm", block.pre_attn_norm), ("pre_mlp_norm", block.pre_mlp_norm)):
            if norm.convention != "rms":
                raise DialectError(
                    f"{ns}.{role}: holds its gamma as {norm.convention!r}, but the MiMo checkpoint stores "
                    f"plain gamma; this dialect has no transform between the two conventions and will not "
                    f"invent one (weights.py sharp edge 1)"
                )
    if model.lm.final_norm.convention != "rms":
        raise DialectError(
            f"lm.final_norm: holds its gamma as {model.lm.final_norm.convention!r}, not 'rms' "
            f"(weights.py sharp edge 1)"
        )
    return out


def _rows(model: Model):
    """Yield decoder row namespaces and blocks in order."""
    for i, block in enumerate(model.lm.layers):
        yield f"lm.layers.{i}", block


def hf_key_to_logical(hf_key: str, dmap: DialectMap) -> tuple[str, ...] | None:
    """Return logical names for a checkpoint key, or ``None`` for an explicitly excluded MTP key.
    Raise ``DialectError`` for unknown keys, including unknown keys under the MTP prefix.
    """
    if hf_key in EXCLUDED_MTP_KEYS:
        return None
    by_hf = {hf: name for name, hf in dmap.renames}
    if hf_key not in by_hf:
        raise DialectError(
            f"{dmap.name}: unknown HF weight key {hf_key!r} (no rename row; refusing rather than guessing)"
        )
    name = by_hf[hf_key]
    for recipe in dmap.recipes:  # empty for MiMo; kept so the lookup reads the same as every other
        if recipe.physical == name:
            return recipe.members
    return (name,)


def check_dialect_covers(model: Model, dmap: DialectMap) -> None:
    """Check that the mapping covers held parameters and synced buffers exactly once, accounting
    for tied aliases.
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
    "BIAS_ROLES",
    "DECODER_PREFIX",
    "EXCLUDED_MTP_KEYS",
    "EXCLUDED_MTP_ROLES",
    "HF_DIALECT_NAME",
    "MLP_ROLES",
    "PACKING_NOTES",
    "PROJECTION_ROLES",
    "VALUE_TRANSFORMS",
    "check_dialect_covers",
    "hf_dialect_map",
    "hf_key_to_logical",
    "hf_value_transforms",
]
