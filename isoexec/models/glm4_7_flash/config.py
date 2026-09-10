"""Strict GLM-4.7-Flash decoder config import; auxiliary MTP is not executed."""
from ...schema import MLA, Mlp, ModelConfig, validate_config
from ..dialect import HFConfigReader, DialectError


def import_hf_report(raw):
    r = HFConfigReader(raw, dialect="hf_glm4_7_flash")
    r.take_pinned("model_type", ("glm4_moe_lite",))
    if r.take("architectures") != ["Glm4MoeLiteForCausalLM"]:
        raise DialectError("expected Glm4MoeLiteForCausalLM architecture")
    hidden, layers = int(r.take("hidden_size")), int(r.take("num_hidden_layers"))
    heads = int(r.take("num_attention_heads"))
    if int(r.take("num_key_value_heads")) != heads:
        raise DialectError("GLM MLA checkpoint num_key_value_heads must equal num_attention_heads")
    r.take_pinned("attention_bias", (False,))
    r.take_pinned("hidden_act", ("silu",))
    r.take_pinned("topk_method", ("noaux_tc",))
    r.take_pinned("norm_topk_prob", (True,))
    r.take_pinned("n_group", (1,))
    r.take_pinned("topk_group", (1,))
    r.take_pinned("rope_scaling", (None,), None)
    r.take_pinned("partial_rotary_factor", (1.0,), 1.0)
    rope_interleave = r.take_pinned("rope_interleave", (False, True), True)
    r.ignore("max_position_embeddings", "runtime context capacity")
    depth = r.take_pinned("num_nextn_predict_layers", (0, 1), 0)
    r.assumed_defaults["num_nextn_predict_layers"] = f"{depth} auxiliary checkpoint rows excluded; MTP training unsupported"
    spec = MLA(num_q_heads=heads, q_lora_rank=int(r.take("q_lora_rank")),
        kv_lora_rank=int(r.take("kv_lora_rank")), qk_nope_head_dim=int(r.take("qk_nope_head_dim")),
        qk_rope_head_dim=int(r.take("qk_rope_head_dim")), v_head_dim=int(r.take("v_head_dim")),
        rope_theta=float(r.take("rope_theta")),
        rope_style="interleaved" if rope_interleave else "neox")
    dense = Mlp(intermediate_size=int(r.take("intermediate_size")))
    expert_width = int(r.take("moe_intermediate_size"))
    mixture = Mlp(intermediate_size=expert_width, num_experts=int(r.take("n_routed_experts")),
        top_k=int(r.take("num_experts_per_tok")), shared_intermediate=int(r.take("n_shared_experts")) * expert_width,
        routing="sigmoid_noaux_bias_select", routed_scale=float(r.take("routed_scaling_factor")), shared_expert_gate=False)
    first = int(r.take("first_k_dense_replace"))
    if not 0 <= first <= layers:
        raise DialectError("first_k_dense_replace outside decoder layer range")
    vocab = int(r.take("vocab_size"))
    cfg = ModelConfig(model_id=f"glm4_7_flash/{layers}x{hidden}", hidden=hidden, vocab=vocab, padded_vocab=vocab,
        norm="rms", rms_eps=float(r.take("rms_norm_eps")), tied_head=r.take_pinned("tie_word_embeddings", (False,)),
        layers=tuple((spec, dense if i < first else mixture) for i in range(layers)))
    r.finish()
    validate_config(cfg)
    return cfg, dict(r.assumed_defaults)


def config_from_hf(raw):
    return import_hf_report(raw)[0]


import_hf = config_from_hf
