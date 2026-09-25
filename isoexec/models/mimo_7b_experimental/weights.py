"""MiMo-7B-RL checkpoint mapping: HF names onto logical names, and every value transform.

The mapping is derived from the CONSTRUCTED MODEL, not from a config: :func:`hf_dialect_map` walks
``model.lm.layers`` and asks each row what its mixer and its MLP are. The logical names, the shapes,
the held dtypes and the shard axes all come from the modules that registered the parameters
(``isoexec.nn.inventory``), so this file owns exactly one thing -- what the CHECKPOINT calls each of
them, how HF packs several of them into one tensor, and where the stored value is not the held value.

For MiMo the answer to the last two is NONE, and that is a result rather than an omission:

* **no packing recipe.** Every HF tensor is one logical tensor. ``q_proj`` is q (Qwen3.5 hides the
  output gate in it), ``k_proj`` and ``v_proj`` are k and v (Qwen3.5's GDN row concatenates q|k|v
  into ``in_proj_qkv``), and the MLP is three separate projections (no stacked expert cube). So
  ``DialectMap.recipes`` is empty and :func:`hf_key_to_logical` always returns a 1-tuple.
* **no value transform.** Every tensor is held in the dtype and the convention the checkpoint stores
  it in, bit for bit. ``hf_value_transforms`` returns ``{}``.

Neither of those is true of Qwen3.5 (four held-dtype/convention differences and 121 recipes on the
35B), which is what makes MiMo the useful second port: it exercises the path where ``weights.py`` is
only a rename table, and the shared loader supplies the rest.

=====================================================================================================
SHARP EDGES (the numbers below protect bits; read before touching any of them)
=====================================================================================================
1. PLAIN GAMMA, AND THEREFORE NO TRANSFORM. MiMo's ``input_layernorm`` / ``post_attention_layernorm``
   / ``model.norm`` are HF ``Qwen2RMSNorm``: the stored value IS gamma, initialized to ONE, and the
   kernel computes ``x_hat * gamma``. The bytes are copied as they are, exactly as they are for the
   Qwen3.5 decoder norms -- but for the OPPOSITE reason, and the two must never be swapped. Qwen3.5
   stores ``gamma - 1`` and executes ``(1 + w)``; MiMo stores ``gamma`` and executes ``gamma``.
   Loading either checkpoint under the other convention shifts every normalized activation by a
   factor the weights do not carry, produces entirely plausible numbers, and diverges slowly.
   The convention is therefore the parameter's identity and travels with its owner --
   ``isoexec.nn.RMSNorm(convention="rms")``, from ``config.py::NORM`` -- and is checked against the
   resolved kernel's own declaration at placement. There is nothing for this file to do about it,
   and that is the design: a value transform here would be the SECOND place the fact lives.
2. THE MTP TENSORS ARE EXCLUDED BY A CLOSED ALLOWLIST, NOT BY A PREFIX. The released checkpoint
   ships sixteen tensors under ``model.mtp_layers.0.`` and IsoExec's MiMo contract does not hold
   them (``model.py``, "MTP"). :data:`EXCLUDED_MTP_KEYS` names all sixteen exactly; an unlisted key
   under the SAME prefix still refuses. A ``startswith("model.mtp_layers.")`` skip would silently
   admit a seventeenth tensor a future revision added -- which is the shape of thing that ends up
   being the parameter nobody loaded. (Qwen3.5 ignores its vision tower by prefix, which is the
   right call there: a vision tower is an open-ended subtree that the text-only model models none
   of, while this is a fixed sixteen-tensor head that a deliberate decision drops.)
3. BIASED QKV. ``q_proj.bias`` / ``k_proj.bias`` / ``v_proj.bias`` are ordinary renames, and their
   shard rules are the PROJECTIONS' -- ``col()`` for q, ``col(units=kv_heads)`` for k and v -- so a
   bias always travels with the rows of the projection it is added to. That is declared by
   ``isoexec/nn/attention.py::tensor_axes`` and read here rather than restated; PROOF 1 compares it
   against the incumbent vocabulary field for field.
4. ``tie_word_embeddings`` IS FALSE on this checkpoint: ``lm_head.weight`` is its own
   ``[151680, 4096]`` tensor and there are no ties. A tied checkpoint is one Parameter under two
   names, which the model expresses by identity and this file expresses by emitting no head rename.
=====================================================================================================
"""

from __future__ import annotations

from torch import nn

from ...nn import MLP, Attention
from ...schema import DialectMap
from ..dialect import DialectError
from .model import Model

HF_DIALECT_NAME = "hf_mimo"

#: The HF prefix of the decoder's own tensors. The head sits outside it, as ``lm_head.weight``.
DECODER_PREFIX = "model."

#: The projection roles of one softmax row, in the order the checkpoint vocabulary lists them.
PROJECTION_ROLES: tuple[str, ...] = ("q", "k", "v", "o")

#: The roles that also carry a bias (sharp edge 3). ``o_proj`` has none on this architecture.
BIAS_ROLES: tuple[str, ...] = ("q", "k", "v")

#: The dense MLP's three projections.
MLP_ROLES: tuple[str, ...] = ("gate", "up", "down")

#: The MTP head's sixteen tensor suffixes, exactly as the released checkpoint spells them. Closed on
#: purpose: see sharp edge 2. Anything else under ``model.mtp_layers.`` refuses.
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

#: MiMo transforms nothing. Sharp edge 1 says why the plain-gamma convention is NOT one of these.
VALUE_TRANSFORMS: dict[str, str] = {}


# --------------------------------------------------------------------------------------------------
# the mapping, derived from the model
# --------------------------------------------------------------------------------------------------


def _attention_rows(mixer: Attention, ns: str, hf: str) -> list[tuple[str, str]]:
    """A softmax row's renames: the four projections, then the three biases.

    Refuses a gated or q/k-normed row by name. Those rows exist in the fleet and have HF names of
    their own (``q_proj`` carries the gate per head on Qwen3.5, and ``q_norm`` / ``k_norm`` are two
    more tensors); emitting THIS dialect's plain names for one would map the gate's rows onto q and
    lose two gammas, which is correct numbers computed from the wrong bytes.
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
    """Every rename of ONE decoder row, asked of the row's own modules.

    Both norms come FIRST, then the mixer, then the MLP. That is the order the incumbent's
    ``hf_dialect_map`` emits and therefore the order the deployment digest covers; it is not the
    order ``named_parameters()`` walks (which interleaves the norms with their sublayers), and the
    two being different is exactly why PROOF 3 compares the rename list as an ORDERED sequence
    instead of as a set.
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
    """The materialized HF dialect map of ``model``: one ``(logical name, HF key)`` row for every
    tensor of the checkpoint this model holds.

    Materialized per row rather than expressed as patterns, so the key set the loader will accept is
    exactly the key set the deployment digest covers. ``recipes`` is empty: MiMo packs nothing.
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
    """``logical FQN -> transform id`` for every tensor whose HF value is not the held value.

    MiMo has none, and sharp edge 1 is the reason the plain-gamma norm is not one: the convention is
    the parameter's identity and lives on its owner, so the bytes are copied unchanged. The argument
    is taken (and the model walked) rather than the mapping being a module-level ``{}``, because a
    row whose component declared a DIFFERENT convention must be able to say so here -- and this
    function is where a reader looks for whether it did.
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
    """``(ns, block)`` for every row of the model. MiMo holds no MTP row, so this is the decoder."""
    for i, block in enumerate(model.lm.layers):
        yield f"lm.layers.{i}", block


def hf_key_to_logical(hf_key: str, dmap: DialectMap) -> tuple[str, ...] | None:
    """The logical tensor an HF key feeds: a 1-tuple for a rename, ``None`` for a key that is KNOWN
    and DELIBERATELY DROPPED (the MTP head). Unknown keys REFUSE.

    The drop set is exact (sharp edge 2). ``model.mtp_layers.0.unknown.weight`` refuses even though
    it shares the prefix, because "this is the MTP head we decided not to hold" and "this is a
    tensor nobody has looked at" are different statements and only one of them is safe to ignore.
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
    """Every rename target is a tensor of ``model``, and every tensor is reachable from exactly one
    HF key.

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
