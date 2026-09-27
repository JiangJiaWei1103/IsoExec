"""Direct GLM MLA/MoE decoder weight mapping with explicit MTP exclusions."""
from functools import lru_cache

from isoexec.schema import DialectMap
from isoexec.models.dialect import DialectError

MLA_ROLES = {"q_down": "q_a_proj", "q_norm": "q_a_layernorm", "q_up": "q_b_proj",
             "kv_down": "kv_a_proj_with_mqa", "kv_norm": "kv_a_layernorm", "kv_up": "kv_b_proj", "o": "o_proj"}


def _row(ns, hf, mlp):
    result = [(f"{ns}.pre_attn_norm.weight", f"{hf}.input_layernorm.weight"),
              (f"{ns}.pre_mlp_norm.weight", f"{hf}.post_attention_layernorm.weight")]
    result += [(f"{ns}.mixer.{role}", f"{hf}.self_attn.{physical}.weight") for role, physical in MLA_ROLES.items()]
    if mlp.is_moe:
        result += [(f"{ns}.mlp.router.weight", f"{hf}.mlp.gate.weight"),
                   (f"{ns}.mlp.router.expert_bias", f"{hf}.mlp.gate.e_score_correction_bias")]
        for e in range(mlp.num_experts):
            result += [(f"{ns}.mlp.experts.{e}.{role}", f"{hf}.mlp.experts.{e}.{role}_proj.weight")
                       for role in ("gate", "up", "down")]
        if mlp.shared_intermediate:
            result += [(f"{ns}.mlp.shared.{role}", f"{hf}.mlp.shared_experts.{role}_proj.weight")
                       for role in ("gate", "up", "down")]
    else:
        result += [(f"{ns}.mlp.{role}", f"{hf}.mlp.{role}_proj.weight") for role in ("gate", "up", "down")]
    return result


def hf_dialect_map(cfg):
    renames = [("lm.embed.weight", "model.embed_tokens.weight"),
               ("lm.final_norm.weight", "model.norm.weight"), ("lm.head.weight", "lm_head.weight")]
    for i, (_, mlp) in enumerate(cfg.layers):
        renames += _row(f"lm.layers.{i}", f"model.layers.{i}", mlp)
    return DialectMap(name="hf_glm4_7_flash", renames=tuple(renames), recipes=())


def hf_value_transforms(cfg):
    return {}


@lru_cache(maxsize=8)
def _names(dmap):
    names = {hf: name for name, hf in dmap.renames}
    layer_ids = [int(hf.split('.')[2]) for hf in names if hf.startswith("model.layers.")]
    last = max(layer_ids)
    # The auxiliary row has the same attention/expert vocabulary as the final
    # decoder row, plus its explicit bridge and tied embedding/head tensors.
    prefix, mtp = f"model.layers.{last}.", f"model.layers.{last + 1}."
    ignored = {mtp + key[len(prefix):] for key in names if key.startswith(prefix)}
    ignored |= {mtp + role for role in ("embed_tokens.weight", "shared_head.head.weight", "shared_head.norm.weight",
                                        "eh_proj.weight", "enorm.weight", "hnorm.weight")}
    return names, ignored


def hf_key_to_logical(key, dmap):
    names, ignored = _names(dmap)
    if key in names:
        return (names[key],)
    if key in ignored:
        return None
    raise DialectError(f"{dmap.name}: unknown HF weight key {key!r}")
