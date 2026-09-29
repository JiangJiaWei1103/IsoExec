"""L0: ``validate_config`` -- the arithmetic every model must satisfy.

Model-specific structure (Qwen3.5's 3:1 hybrid, its vocab granule) is the profile's business and is
tested there. What is here is what no model could violate and still be built.
"""

import pytest

from isoexec.schema import (
    GDN,
    Attn,
    Mlp,
    ModelConfig,
    Mtp,
    SchemaValidationError,
    validate_config,
)

ATTN = Attn(num_q_heads=4, num_kv_heads=2, head_dim=64, rope_theta=1e7, partial_rotary=0.25)
GDN_ROW = GDN(num_key_heads=4, num_value_heads=8, key_head_dim=32, value_head_dim=32, conv_kernel=4)
DENSE = Mlp(intermediate_size=512)
MOE = Mlp(intermediate_size=128, num_experts=8, top_k=2, shared_intermediate=128)


def cfg(**over) -> ModelConfig:
    base = dict(model_id="t/2x256", hidden=256, vocab=2048, padded_vocab=2048, layers=((GDN_ROW, DENSE), (ATTN, DENSE)))
    base.update(over)
    return ModelConfig(**base)


def bad(field: str, **over):
    with pytest.raises(SchemaValidationError) as ei:
        validate_config(cfg(**over))
    assert ei.value.field == field, f"expected {field}, got {ei.value.field}"


def test_the_shipped_shape_validates():
    validate_config(cfg())
    validate_config(cfg(layers=((GDN_ROW, MOE), (ATTN, MOE), (ATTN, MOE)), mtp=Mtp(depth=1)))


def test_model_level_arithmetic():
    bad("model_id", model_id="")
    bad("hidden", hidden=0)
    bad("vocab", vocab=0)
    bad("padded_vocab", vocab=2048, padded_vocab=2047)
    bad("rms_eps", rms_eps=0.0)
    bad("layers", layers=())


def test_mtp_depth_must_leave_decoder_rows():
    bad("mtp.depth", mtp=Mtp(depth=2), layers=((ATTN, DENSE), (ATTN, DENSE)))
    validate_config(cfg(mtp=Mtp(depth=1), layers=((ATTN, DENSE), (ATTN, DENSE))))


def test_attention_heads_must_group():
    import dataclasses

    bad("layers[1].mixer.num_q_heads", layers=((GDN_ROW, DENSE), (dataclasses.replace(ATTN, num_kv_heads=3), DENSE)))
    bad("layers[1].mixer.head_dim", layers=((GDN_ROW, DENSE), (dataclasses.replace(ATTN, head_dim=0), DENSE)))


def test_rotary_dim_must_be_even_and_the_mrope_sections_must_cover_it():
    import dataclasses

    # head_dim 64 * 0.1 = 6 rotary dims -> sections must sum to 3
    a = dataclasses.replace(ATTN, partial_rotary=0.25, mrope_section=(3, 3, 3), mrope_interleaved=True)
    bad("layers[1].mixer.mrope_section", layers=((GDN_ROW, DENSE), (a, DENSE)))
    ok = dataclasses.replace(ATTN, mrope_section=(3, 3, 2), mrope_interleaved=True)
    validate_config(cfg(layers=((GDN_ROW, DENSE), (ok, DENSE))))
    lone = dataclasses.replace(ATTN, mrope_interleaved=True)
    bad("layers[1].mixer.mrope_interleaved", layers=((GDN_ROW, DENSE), (lone, DENSE)))
    odd = dataclasses.replace(ATTN, partial_rotary=1 / 64)
    bad("layers[1].mixer.partial_rotary", layers=((GDN_ROW, DENSE), (odd, DENSE)))


def test_gdn_value_heads_must_group_over_key_heads():
    import dataclasses

    bad(
        "layers[0].mixer.num_value_heads",
        layers=((dataclasses.replace(GDN_ROW, num_value_heads=6), DENSE), (ATTN, DENSE)),
    )
    bad("layers[0].mixer.conv_kernel", layers=((dataclasses.replace(GDN_ROW, conv_kernel=1), DENSE), (ATTN, DENSE)))


def test_top_k_lies_inside_the_expert_count():
    import dataclasses

    bad("layers[0].mlp.top_k", layers=((GDN_ROW, dataclasses.replace(MOE, top_k=9)), (ATTN, MOE)))
    bad("layers[0].mlp.top_k", layers=((GDN_ROW, dataclasses.replace(MOE, top_k=0)), (ATTN, MOE)))
    bad("layers[0].mlp.top_k", layers=((GDN_ROW, Mlp(intermediate_size=8, top_k=2)), (ATTN, DENSE)))
    bad("layers[0].mlp.intermediate_size", layers=((GDN_ROW, Mlp(intermediate_size=0)), (ATTN, DENSE)))


def test_an_unknown_row_type_refuses_rather_than_being_skipped():
    with pytest.raises(SchemaValidationError) as ei:
        validate_config(cfg(layers=(("not a mixer", DENSE),)))
    assert ei.value.field == "layers[0].mixer"
    with pytest.raises(SchemaValidationError) as ei:
        validate_config(cfg(layers=((ATTN, "not an mlp"),)))
    assert ei.value.field == "layers[0].mlp"
