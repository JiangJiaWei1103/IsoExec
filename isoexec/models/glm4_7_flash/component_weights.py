"""GLM checkpoint names mapped from the constructed model. Each tensor is an ordinary rename with
unchanged values and plain-gamma conventions; auxiliary MTP keys are excluded explicitly.
"""

from __future__ import annotations

from functools import lru_cache

from torch import nn

from isoexec.nn import MLP, LatentAttention, MoE
from isoexec.schema import DialectMap
from isoexec.models.dialect import DialectError
from isoexec.models.glm4_7_flash.model import Model

HF_DIALECT_NAME = "hf_glm4_7_flash"

#: The HF prefix of the decoder's own tensors. The head sits outside it, as ``lm_head.weight``.
DECODER_PREFIX = "model."

#: ``logical role -> HF sublayer name`` for the seven tensors of one MLA row, in the checkpoint
#: vocabulary's order.
MLA_ROLES: dict[str, str] = {
    "q_down": "q_a_proj",
    "q_norm": "q_a_layernorm",
    "q_up": "q_b_proj",
    "kv_down": "kv_a_proj_with_mqa",
    "kv_norm": "kv_a_layernorm",
    "kv_up": "kv_b_proj",
    "o": "o_proj",
}

#: The three projections of a SwiGLU -- a dense row's, a routed expert's and the shared expert's.
MLP_ROLES: tuple[str, ...] = ("gate", "up", "down")

#: The six tensors the auxiliary MTP head has that a decoder row does not.
MTP_BRIDGE_ROLES: tuple[str, ...] = (
    "embed_tokens.weight",
    "shared_head.head.weight",
    "shared_head.norm.weight",
    "eh_proj.weight",
    "enorm.weight",
    "hnorm.weight",
)

#: GLM packs nothing. Named so that "this checkpoint has no packed tensors" is a statement a reader
#: can find, rather than the absence of a section.
PACKING_NOTES: dict[str, str] = {}

#: GLM transforms nothing. Sharp edge 1 says why the plain-gamma convention is not one of these.
VALUE_TRANSFORMS: dict[str, str] = {}


# the mapping, derived from the model


def _mla_rows(mixer: LatentAttention, ns: str, hf: str) -> list[tuple[str, str]]:
    """Emit the seven low-rank MLA projection and norm renames."""
    del mixer
    return [(f"{ns}.mixer.{role}", f"{hf}self_attn.{name}.weight") for role, name in MLA_ROLES.items()]


def _moe_rows(mlp: MoE, ns: str, hf: str) -> list[tuple[str, str]]:
    """A mixture row's renames: the router and its correction bias, every expert, the shared expert."""
    if mlp.ep_range is not None:
        # The map is a fact about the checkpoint, which holds every expert. Derived from a model
        # whose ``apply_placement`` has already pruned this rank's complement, it would silently
        # emit a partial rename table and the loader would report full coverage of half a model.
        raise DialectError(
            f"{ns}: this mixture has been placed at ep>1 and holds experts {mlp.ep_range}; the dialect map "
            f"is the global checkpoint's and must be derived from the unplaced (meta) model"
        )
    renames: list[tuple[str, str]] = [(f"{ns}.mlp.router.weight", f"{hf}mlp.gate.weight")]
    if mlp.router.expert_bias is not None:
        renames.append((f"{ns}.mlp.router.expert_bias", f"{hf}mlp.gate.e_score_correction_bias"))
    for e in range(mlp.num_experts):
        renames += [
            (f"{ns}.mlp.experts.{e}.{role}", f"{hf}mlp.experts.{e}.{role}_proj.weight") for role in MLP_ROLES
        ]
    if mlp.shared is not None:
        if mlp.shared.expert_gate is not None:
            raise DialectError(
                f"{ns}: this mixture's shared expert carries a sigmoid gate, which no GLM checkpoint ships "
                f"and this dialect has no name for (the Qwen3.5 dialect calls it mlp.shared_expert_gate)"
            )
        renames += [(f"{ns}.mlp.shared.{role}", f"{hf}mlp.shared_experts.{role}_proj.weight") for role in MLP_ROLES]
    return renames


def _dense_mlp_rows(mlp: MLP, ns: str, hf: str) -> list[tuple[str, str]]:
    """A dense row's three projections. GLM's first ``first_k_dense_replace`` rows have these."""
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
    if not isinstance(mixer, LatentAttention):
        raise DialectError(
            f"{ns}: no HF names for mixer {type(mixer).__name__}; this dialect's ``self_attn`` keys are "
            f"an MLA row's low-rank projections and mean nothing to a grouped-query row"
        )
    renames += _mla_rows(mixer, ns, hf)
    if isinstance(block.mlp, MoE):
        return renames + _moe_rows(block.mlp, ns, hf)
    if isinstance(block.mlp, MLP):
        return renames + _dense_mlp_rows(block.mlp, ns, hf)
    raise DialectError(f"{ns}: no HF names for mlp {type(block.mlp).__name__}")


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


@lru_cache(maxsize=8)
def excluded_mtp_keys(dmap: DialectMap) -> frozenset[str]:
    """Derive excluded auxiliary keys from the final decoder row plus the six MTP bridge tensors.
    Match exact keys at the declared auxiliary row; unknown keys under that prefix still refuse.
    """
    rows = f"{DECODER_PREFIX}layers."
    indices = {int(key[len(rows) :].split(".", 1)[0]) for _, key in dmap.renames if key.startswith(rows)}
    if not indices:
        raise DialectError(f"{dmap.name}: this map names no decoder row, so it names no MTP head either")
    last = max(indices)
    prefix, mtp = f"{rows}{last}.", f"{rows}{last + 1}."
    mirrored = {mtp + key[len(prefix) :] for _, key in dmap.renames if key.startswith(prefix)}
    return frozenset(mirrored | {mtp + role for role in MTP_BRIDGE_ROLES})


def hf_value_transforms(model: Model) -> dict[str, str]:
    """Validate plain-gamma conventions and return no value transforms. Checkpoint values are held
    unchanged.
    """
    for ns, block in _rows(model):
        for role in ("pre_attn_norm", "pre_mlp_norm"):
            norm = getattr(block, role)
            if norm.convention != "rms":
                raise DialectError(
                    f"{ns}.{role}: holds its gamma as {norm.convention!r}, but the GLM checkpoint stores "
                    f"plain gamma; this dialect has no transform between the two conventions and will not "
                    f"invent one (weights.py sharp edge 1)"
                )
        if not isinstance(block.mixer, LatentAttention):
            raise DialectError(
                f"{ns}.mixer: {type(block.mixer).__name__} is not an MLA row, so this dialect cannot say "
                f"what its gammas are or whether the checkpoint's bytes mean what it reads them to mean"
            )
        if block.mixer.norm_convention != "rms":
            raise DialectError(
                f"{ns}.mixer: holds its latent gammas as {block.mixer.norm_convention!r}, not 'rms' "
                f"(weights.py sharp edge 1)"
            )
    if model.lm.final_norm.convention != "rms":
        raise DialectError(
            f"lm.final_norm: holds its gamma as {model.lm.final_norm.convention!r}, not 'rms' "
            f"(weights.py sharp edge 1)"
        )
    return {}


def _rows(model: Model):
    """Yield decoder row namespaces and blocks in order."""
    for i, block in enumerate(model.lm.layers):
        yield f"lm.layers.{i}", block


def hf_key_to_logical(hf_key: str, dmap: DialectMap) -> tuple[str, ...] | None:
    """Return logical names for a checkpoint key, or ``None`` for an explicitly excluded MTP key.
    Raise ``DialectError`` for unknown keys, including unknown keys under the MTP prefix.
    """
    if hf_key in excluded_mtp_keys(dmap):
        return None
    by_hf = {hf: name for name, hf in dmap.renames}
    if hf_key not in by_hf:
        raise DialectError(
            f"{dmap.name}: unknown HF weight key {hf_key!r} (no rename row; refusing rather than guessing)"
        )
    name = by_hf[hf_key]
    for recipe in dmap.recipes:  # empty for GLM; kept so the lookup reads the same as every other
        if recipe.physical == name:
            return recipe.members
    return (name,)


def check_dialect_covers(model: Model, dmap: DialectMap) -> None:
    """Check that the mapping covers held parameters and synced buffers exactly once, accounting
    for tied aliases.
    """
    from isoexec.nn import inventory

    inv = inventory(model)
    tensors = {**inv.tensors, **inv.buffers}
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
    "DECODER_PREFIX",
    "HF_DIALECT_NAME",
    "MLA_ROLES",
    "MLP_ROLES",
    "MTP_BRIDGE_ROLES",
    "PACKING_NOTES",
    "VALUE_TRANSFORMS",
    "check_dialect_covers",
    "excluded_mtp_keys",
    "hf_dialect_map",
    "hf_key_to_logical",
    "hf_value_transforms",
]
