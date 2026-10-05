"""Check canonical config JSON and its SHA256 digest, including kind tags, row order, and versioned
defaults.
"""

import hashlib
import json
from dataclasses import replace
from typing import Any

import pytest

from isoexec.schema import (
    GDN,
    Attn,
    ConfigFormatError,
    Mlp,
    ModelConfig,
    Mtp,
    config_digest,
    config_from_json,
    config_json,
)

ATTN = Attn(num_q_heads=4, num_kv_heads=2, head_dim=64, rope_theta=1e7, partial_rotary=0.25)
GDN_ROW = GDN(num_key_heads=4, num_value_heads=8, key_head_dim=32, value_head_dim=32, conv_kernel=4)
DENSE = Mlp(intermediate_size=512)
MOE = Mlp(intermediate_size=128, num_experts=8, top_k=2, shared_intermediate=128)


def small(**over: Any) -> ModelConfig:
    base: dict[str, Any] = dict(
        model_id="t/2x256",
        hidden=256,
        vocab=2048,
        padded_vocab=2048,
        layers=((GDN_ROW, MOE), (ATTN, MOE)),
    )
    base.update(over)
    return ModelConfig(**base)


def test_json_is_sorted_and_carries_the_kind_tag():
    text = config_json(small())
    plain = json.loads(text)
    assert text == json.dumps(plain, sort_keys=True)
    assert [row[0]["kind"] for row in plain["layers"]] == ["gdn", "attn"]
    assert plain["layers"][1][1]["num_experts"] == 8
    assert plain["mtp"] is None


def test_digest_is_the_sha256_of_exactly_that_text():
    cfg = small()
    assert config_digest(cfg) == hashlib.sha256(config_json(cfg).encode("utf-8")).hexdigest()
    assert len(config_digest(cfg)) == 64


def test_legacy_gdn_defaults_to_silu_but_nondefault_activation_is_hashed():
    cfg = small()
    document = json.loads(config_json(cfg))
    assert "output_activation" not in document["layers"][0][0]
    assert config_from_json(json.dumps(document)) == cfg
    explicit = json.loads(config_json(cfg))
    explicit["layers"][0][0]["output_activation"] = "silu"
    assert config_from_json(json.dumps(explicit)) == cfg
    changed = replace(cfg, layers=((replace(GDN_ROW, output_activation="sigmoid"), MOE), (ATTN, MOE)))
    assert config_from_json(config_json(changed)) == changed
    assert config_digest(changed) != config_digest(cfg)


def test_round_trip_restores_tuples_and_the_union():
    cfg = small(mtp=Mtp(depth=1), layers=((GDN_ROW, DENSE), (ATTN, DENSE), (ATTN, DENSE)))
    back = config_from_json(config_json(cfg))
    assert back == cfg
    assert isinstance(back.layers[0][0], GDN) and isinstance(back.layers[1][0], Attn)
    assert back.layers == cfg.layers  # tuples, not lists


def test_mrope_section_round_trips_as_a_tuple():
    a = Attn(
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=64,
        rope_theta=1e7,
        partial_rotary=0.25,
        mrope_section=(3, 3, 2),
        mrope_interleaved=True,
    )
    cfg = small(layers=((a, DENSE),))
    back = config_from_json(config_json(cfg))
    assert isinstance(back.layers[0][0], Attn)
    assert back.layers[0][0].mrope_section == (3, 3, 2)
    assert config_digest(back) == config_digest(cfg)


@pytest.mark.parametrize(
    "over",
    [
        {"rms_eps": 1e-5},
        {"norm": "rms"},
        {"padded_vocab": 2176},
        {"tied_head": True},
        {"layers": ((ATTN, MOE), (GDN_ROW, MOE))},  # row ORDER is semantic
        {"mtp": Mtp(depth=1)},
    ],
)
def test_every_field_rotates_the_digest(over):
    assert config_digest(small(**over)) != config_digest(small())


def test_a_mixer_field_rotates_the_digest():
    gated = GDN(num_key_heads=4, num_value_heads=8, key_head_dim=32, value_head_dim=32, conv_kernel=4, chunk_size=32)
    assert config_digest(small(layers=((gated, MOE), (ATTN, MOE)))) != config_digest(small())


def test_from_json_refuses_a_document_that_is_not_a_config():
    with pytest.raises(ConfigFormatError):
        config_from_json(json.dumps({"model_id": "x"}))  # no layers
    with pytest.raises(ConfigFormatError):
        config_from_json(config_json(small()).replace('"kind": "gdn"', '"kind": "mamba"'))
    plain = json.loads(config_json(small()))
    plain["nonsense"] = 1
    with pytest.raises(ConfigFormatError):
        config_from_json(json.dumps(plain))


def test_legacy_extensions_preserve_original_wire_document():
    import dataclasses
    cfg = small()
    original = dataclasses.asdict(cfg)
    for mixer, mlp in original['layers']:
        mixer.pop('qkv_bias', None)
        mixer.pop('output_activation', None)
        mlp.pop('routed_scale')
        mlp.pop('shared_expert_gate')
    text = json.dumps(original, sort_keys=True)
    assert config_json(cfg) == text
    assert config_digest(cfg) == hashlib.sha256(text.encode()).hexdigest()
    assert config_from_json(text) == cfg


@pytest.mark.parametrize('field,value', [('qkv_bias', True), ('routed_scale', 2.5),
                                         ('shared_expert_gate', False)])
def test_nondefault_extensions_roundtrip_and_change_fingerprint(field, value):
    from dataclasses import replace
    before = small(layers=((ATTN, MOE),))
    if field == 'qkv_bias':
        after = replace(before, layers=((replace(ATTN, qkv_bias=value), MOE),))
        record = 0
    else:
        after = replace(before, layers=((ATTN, replace(MOE, **{field: value})),))
        record = 1
    assert config_digest(after) != config_digest(before)
    assert json.loads(config_json(after))['layers'][0][record][field] == value
    assert config_from_json(config_json(after)) == after


def test_explicit_extension_defaults_canonicalize_without_accepting_truncation():
    plain = json.loads(config_json(small(layers=((ATTN, MOE),))))
    plain['layers'][0][0]['qkv_bias'] = False
    plain['layers'][0][1].update(routed_scale=1.0, shared_expert_gate=True)
    cfg = config_from_json(json.dumps(plain))
    assert config_json(cfg) == config_json(small(layers=((ATTN, MOE),)))
    del plain['layers'][0][0]['qk_norm']
    with pytest.raises(ConfigFormatError, match='qk_norm'):
        config_from_json(json.dumps(plain))
