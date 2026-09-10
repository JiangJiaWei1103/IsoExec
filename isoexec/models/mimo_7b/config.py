"""Strict import of the released MiMo dense decoder (MTP training is not admitted)."""
from ...schema import Attn, Mlp, ModelConfig, validate_config
from ..dialect import HFConfigReader, DialectError, normalize_rope, round_up


def import_hf_report(raw):
    r = HFConfigReader(raw, dialect="hf_mimo")
    r.take_pinned("model_type", ("mimo",))
    if r.take("architectures") != ["MiMoForCausalLM"]:
        raise DialectError("hf_mimo: expected MiMoForCausalLM")
    r.ignore("auto_map", "HF remote-code registration; decoder geometry is read explicitly")
    h, n = int(r.take("hidden_size")), int(r.take("num_hidden_layers"))
    nq, nk = int(r.take("num_attention_heads")), int(r.take("num_key_value_heads"))
    d = int(r.take("head_dim", h // nq))
    r.take_pinned("hidden_act", ("silu",))
    r.take_pinned("use_mrope", (False,), False)
    r.take_pinned("use_sliding_window", (False,), False)
    r.ignore("sliding_window", "inactive because use_sliding_window=False")
    r.ignore("max_window_layers", "inactive because use_sliding_window=False")
    r.ignore("max_position_embeddings", "host capacity")
    depth = int(r.take("num_nextn_predict_layers", 0))
    if depth not in (0, 1):
        raise DialectError("hf_mimo: unsupported next-token depth")
    r.assumed_defaults["num_nextn_predict_layers"] = "decoder-only: checkpoint MTP tensors excluded; MTP training unsupported"
    rope = normalize_rope(r)
    if rope['scaling'] is not None or rope['partial_rotary_factor'] != 1 or rope['mrope_section'] is not None:
        raise DialectError("hf_mimo: only full default RoPE is supported")
    a = Attn(num_q_heads=nq, num_kv_heads=nk, head_dim=d, rope_theta=rope['rope_theta'],
             qk_norm=None, qkv_bias=r.take_pinned("attention_bias", (True,), True), out_gate=None)
    m = Mlp(intermediate_size=int(r.take("intermediate_size")))
    v = int(r.take("vocab_size"))
    c = ModelConfig(model_id=f"mimo/{n}x{h}", hidden=h, vocab=v, padded_vocab=round_up(v, 128),
                    norm="rms", rms_eps=float(r.take("rms_norm_eps")),
                    tied_head=r.take_pinned("tie_word_embeddings", (False,), False), layers=((a, m),) * n)
    r.finish()
    validate_config(c)
    return c, dict(r.assumed_defaults)


def import_hf(raw):
    return import_hf_report(raw)[0]

config_from_hf = import_hf
