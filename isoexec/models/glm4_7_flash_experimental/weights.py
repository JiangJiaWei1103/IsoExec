"""GLM-4.7-Flash checkpoint mapping: HF names onto logical names, and every value transform.

The mapping is derived from the CONSTRUCTED MODEL, not from a config: :func:`hf_dialect_map` walks
``model.lm.layers`` and asks each row what its mixer and its MLP are. The logical names, the shapes,
the held dtypes and the shard axes all come from the modules that registered the parameters
(``isoexec.nn.inventory``), so this file owns exactly one thing -- what the CHECKPOINT calls each of
them, how HF packs several of them into one tensor, and where the stored value is not the held value.

For GLM the answer to the last two is NONE, and that is a result rather than an omission:

* **no packing recipe.** Every HF tensor is one logical tensor. The MLA row's seven projections are
  seven keys, the routed experts are per-expert 2-D tensors rather than a stacked cube, and the
  shared expert is three more. So ``DialectMap.recipes`` is empty and :func:`hf_key_to_logical`
  always returns a 1-tuple.
* **no value transform.** Every tensor is held in the dtype and the convention the checkpoint stores
  it in, bit for bit -- the gammas included, because GLM stores plain gamma and the model holds
  plain gamma (sharp edge 1).

=====================================================================================================
SHARP EDGES (the numbers below protect bits; read before touching any of them)
=====================================================================================================
1. PLAIN GAMMA, AND THEREFORE NO TRANSFORM. GLM's ``input_layernorm`` / ``post_attention_layernorm``
   / ``model.norm``, and the MLA row's ``q_a_layernorm`` / ``kv_a_layernorm``, all store gamma
   itself and the kernel computes ``x_hat * gamma``. The Qwen3.5 families store ``gamma - 1`` and
   execute ``(1 + w)``. The two differ by exactly one, both are plausible, and loading either under
   the other shifts every normalized activation by a factor the weights do not carry and diverges
   slowly. The convention is the parameter's identity and travels with its owner --
   ``isoexec.nn.RMSNorm(convention="rms")`` for the row norms and
   ``mla.LatentAttention(norm_convention="rms")`` for the two latent norms -- and is checked against
   the resolved kernel's own declaration at placement. A value transform here would be the SECOND
   place the fact lives.
2. THE ROUTER'S CORRECTION BIAS IS A SYNCED BUFFER, NOT A PARAMETER, AND IT IS fp32.
   ``mlp.gate.e_score_correction_bias`` steers SELECTION only: it is added to the sigmoid scores to
   pick the top-k and is then DISCARDED, so the probabilities that reach the combine are the
   unbiased ones. It therefore never receives a gradient, which is why ``isoexec.nn.MoE`` holds it
   as a synced buffer where the incumbent holds it as a zero-grad parameter. Its logical row --
   name, shape, fp32, replicated -- is identical either way; only which half of ``Inventory``
   carries it changes, which is why :func:`check_dialect_covers` below reads BOTH halves.
   fp32 like the router weight, and for the same reason: the top-k boundary is a DECISION, and two
   scores a bf16 round apart select different experts.
3. THE MTP TENSORS ARE EXCLUDED BY A SET DERIVED FROM THE LAST DECODER ROW. The released checkpoint
   ships its auxiliary next-token head at ``model.layers.{num_layers}.`` -- one index past the
   decoder -- with the SAME tensor vocabulary the last decoder row has, plus six bridge tensors
   (``embed_tokens``, ``shared_head.head``, ``shared_head.norm``, ``eh_proj``, ``enorm``,
   ``hnorm``). 212 keys on the released model. :func:`excluded_mtp_keys` builds that set from the
   model's own last row rather than listing it, and the choice is deliberate in the other direction
   from MiMo's: MiMo's sixteen MTP keys are a FIXED head that a closed allowlist can name, while
   GLM's are a FUNCTION of the decoder row -- 64 experts wide -- so a hand-written list would be a
   second statement of the row's vocabulary that a config change silently invalidates. What both
   have in common is that they are exact: a key under the same prefix that the set does not contain
   still refuses, because "the MTP head we decided not to hold" and "a tensor nobody has looked at"
   are different statements and only one is safe to ignore.
4. ``tie_word_embeddings`` IS FALSE on this checkpoint, and the importer pins it there:
   ``lm_head.weight`` is its own ``[154880, 2048]`` tensor and there are no ties. A tied checkpoint
   is one Parameter under two names, which the model expresses by identity and this file expresses
   by emitting no head rename.
5. THE MLA PROJECTION NAMES ARE NOT THE GQA ONES. ``q_a_proj`` / ``q_b_proj`` are the query's down
   and up projections, ``kv_a_proj_with_mqa`` is the down projection whose output is
   ``[c_kv | k_pe]`` concatenated, and ``kv_b_proj`` is the up projection the absorbed core splits
   into ``(w_uk, w_uv)``. There is no ``k_proj`` and no ``v_proj`` at all. A row that is not an MLA
   row refuses here rather than borrowing these names.
=====================================================================================================
"""

from __future__ import annotations

from functools import lru_cache

from torch import nn

from ...nn import MLP, MoE
from ...schema import DialectMap
from ..dialect import DialectError
from .mla import LatentAttention
from .model import Model

HF_DIALECT_NAME = "hf_glm4_7_flash"

#: The HF prefix of the decoder's own tensors. The head sits outside it, as ``lm_head.weight``.
DECODER_PREFIX = "model."

#: ``logical role -> HF sublayer name`` for the seven tensors of one MLA row, in the checkpoint
#: vocabulary's order. Sharp edge 5.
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

#: The six tensors the auxiliary MTP head has that a decoder row does not. Sharp edge 3.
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

#: GLM transforms nothing. Sharp edge 1 says why the plain-gamma convention is NOT one of these.
VALUE_TRANSFORMS: dict[str, str] = {}


# --------------------------------------------------------------------------------------------------
# the mapping, derived from the model
# --------------------------------------------------------------------------------------------------


def _mla_rows(mixer: LatentAttention, ns: str, hf: str) -> list[tuple[str, str]]:
    """An MLA row's seven renames, in the checkpoint vocabulary's order (sharp edge 5)."""
    del mixer
    return [(f"{ns}.mixer.{role}", f"{hf}self_attn.{name}.weight") for role, name in MLA_ROLES.items()]


def _moe_rows(mlp: MoE, ns: str, hf: str) -> list[tuple[str, str]]:
    """A mixture row's renames: the router and its correction bias, every expert, the shared expert."""
    if mlp.ep_range is not None:
        # The map is a fact about the CHECKPOINT, which holds every expert. Derived from a model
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
    """The materialized HF dialect map of ``model``: one ``(logical name, HF key)`` row for every
    tensor of the checkpoint this model holds.

    Materialized per row rather than expressed as patterns, so the key set the loader will accept is
    exactly the key set the deployment digest covers. ``recipes`` is empty: GLM packs nothing.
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
    """The exact HF keys the loader DROPS: the auxiliary next-token head. Sharp edge 3.

    Derived from the LAST decoder row of ``dmap`` -- the auxiliary head sits one row index past the
    decoder and has the same tensor vocabulary -- plus the six bridge tensors that are its own.
    Derived rather than listed because the set is a function of that row (212 keys on the released
    checkpoint, 64 experts of it), and a hand-written list would be a second statement of the row's
    vocabulary that a config change silently invalidates.

    Derived from the MAP rather than from the model because the map is the model's own materialized
    statement of its keys (:func:`hf_dialect_map` walks the modules to build it), and because it
    keeps :func:`hf_key_to_logical` to the two arguments every other family's takes -- which is what
    lets a generic loader call this dialect without knowing which family it is talking to.

    It is still EXACT: nothing here matches by prefix, so a key under ``model.layers.{n}.`` that
    this set does not contain refuses in :func:`hf_key_to_logical` like any other unknown key.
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
    """``logical FQN -> transform id`` for every tensor whose HF value is not the held value.

    GLM has none, and sharp edge 1 is the reason the plain-gamma norms are not among them: the
    convention is the parameter's identity and lives on its owner, so the bytes are copied
    unchanged. The model is WALKED rather than the mapping being a module-level ``{}``, because a
    component that declared a DIFFERENT convention must be able to say so here -- and this function
    is where a reader looks for whether it did.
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
    """``(ns, block)`` for every row of the model. GLM holds no MTP row, so this is the decoder."""
    for i, block in enumerate(model.lm.layers):
        yield f"lm.layers.{i}", block


def hf_key_to_logical(hf_key: str, dmap: DialectMap) -> tuple[str, ...] | None:
    """The logical tensor an HF key feeds: a 1-tuple for a rename, ``None`` for a key that is KNOWN
    and DELIBERATELY DROPPED (the auxiliary MTP head). Unknown keys REFUSE.

    The drop set is exact (sharp edge 3). ``model.layers.47.unknown.weight`` refuses even though it
    shares the prefix, because "this is the MTP head we decided not to hold" and "this is a tensor
    nobody has looked at" are different statements and only one of them is safe to ignore.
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
    """Every rename target is a tensor of ``model``, and every tensor is reachable from exactly one
    HF key.

    The inventory is the authority for what tensors exist -- the modules that registered them -- so
    this is a check between the checkpoint's names and the model, with no third table in between.
    BOTH halves of the inventory are read: the router's correction bias is a synced BUFFER on this
    tier and a parameter on the incumbent (sharp edge 2), it is a row of the checkpoint either way,
    and a check that looked only at parameters would report it as a rename with no target.
    """
    from ...nn import inventory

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
