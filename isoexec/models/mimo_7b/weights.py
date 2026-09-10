"""MiMo decoder checkpoint names; MTP is deliberately outside the decoder contract."""
from ...schema import DialectMap, n_decoder


def hf_dialect_map(cfg):
    renames = [("lm.embed.weight", "model.embed_tokens.weight"),
               ("lm.final_norm.weight", "model.norm.weight"), ("lm.head.weight", "lm_head.weight")]
    for i in range(n_decoder(cfg)):
        ns, hf = f"lm.layers.{i}", f"model.layers.{i}"
        renames += [(f"{ns}.pre_attn_norm.weight", f"{hf}.input_layernorm.weight"),
                    (f"{ns}.pre_mlp_norm.weight", f"{hf}.post_attention_layernorm.weight")]
        for role in ('q', 'k', 'v', 'o'):
            renames.append((f"{ns}.mixer.{role}", f"{hf}.self_attn.{role}_proj.weight"))
        for role in ('q', 'k', 'v'):
            renames.append((f"{ns}.mixer.{role}_bias", f"{hf}.self_attn.{role}_proj.bias"))
        for role in ('gate', 'up', 'down'):
            renames.append((f"{ns}.mlp.{role}", f"{hf}.mlp.{role}_proj.weight"))
    return DialectMap(name="hf_mimo", renames=tuple(renames), recipes=())


def hf_value_transforms(cfg):
    return {}


def hf_key_to_logical(key, dmap):
    from ..dialect import DialectError
    # Exact known auxiliary vocabulary, not a broad unknown-key escape hatch.
    mtp_roles = ('input_layernorm.weight', 'post_attention_layernorm.weight',
                 'token_layernorm.weight', 'hidden_layernorm.weight', 'input_proj.weight',
                 'final_layernorm.weight', 'self_attn.q_proj.weight', 'self_attn.q_proj.bias',
                 'self_attn.k_proj.weight', 'self_attn.k_proj.bias', 'self_attn.v_proj.weight',
                 'self_attn.v_proj.bias', 'self_attn.o_proj.weight', 'mlp.gate_proj.weight',
                 'mlp.up_proj.weight', 'mlp.down_proj.weight')
    if key in {f"model.mtp_layers.0.{role}" for role in mtp_roles}:
        return None
    names = {hf: name for name, hf in dmap.renames}
    if key not in names:
        raise DialectError(f"{dmap.name}: unknown HF weight key {key!r}")
    return (names[key],)
