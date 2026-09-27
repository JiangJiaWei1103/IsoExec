import copy

import pytest
import torch

from isoexec.models.glm4_7_flash import config_from_hf, hf_dialect_map, hf_key_to_logical
from isoexec.models.dialect import DialectError
from isoexec.schema import config_json, config_from_json, census, SequenceContext
from isoexec.schema import sub_tensor_table
from isoexec.ops.moe.routing import sigmoid_noaux_bias_select
from isoexec.schema import state_specs


HF = dict(model_type='glm4_moe_lite', architectures=['Glm4MoeLiteForCausalLM'],
    hidden_size=16, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
    attention_bias=False, hidden_act='silu', topk_method='noaux_tc', norm_topk_prob=True,
    n_group=1, topk_group=1, rope_scaling=None, partial_rotary_factor=1.0,
    max_position_embeddings=1024, num_nextn_predict_layers=1, q_lora_rank=16,
    kv_lora_rank=32, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=16,
    rope_theta=1000000, intermediate_size=32, moe_intermediate_size=16,
    n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2,
    routed_scaling_factor=1.8, first_k_dense_replace=1, vocab_size=32,
    rms_norm_eps=1e-5, tie_word_embeddings=False)


def test_config_vocabulary_and_roundtrip():
    raw = copy.deepcopy(HF)
    cfg = config_from_hf(raw)
    assert raw == HF
    assert config_from_json(config_json(cfg)) == cfg
    assert cfg.mtp is None and len(cfg.layers) == 2
    assert not cfg.layers[0][1].is_moe and cfg.layers[1][1].is_moe
    (kv,) = state_specs(cfg)["lm.layers.0"]
    assert (kv.name, kv.granularity) == ("kv_latent", "per_token")
    vocabulary = sub_tensor_table(cfg)
    dialect = hf_dialect_map(cfg)
    assert set(vocabulary) == {name for name, _ in dialect.renames}
    assert 'attention.core.mla' in {region.op_family for region in census(cfg)}
    assert all('expert_gate' not in name for name in vocabulary)
    for name, physical in dialect.renames:
        assert hf_key_to_logical(physical, dialect) == (name,)
    assert hf_key_to_logical('model.layers.2.eh_proj.weight', dialect) is None
    with pytest.raises(DialectError):
        hf_key_to_logical('model.layers.2.unknown.weight', dialect)


@pytest.mark.parametrize('key,value', [('n_group', 2), ('topk_group', 2), ('attention_bias', True),
    ('num_key_value_heads', 1), ('topk_method', 'greedy'), ('norm_topk_prob', False),
    ('rope_scaling', {'rope_type': 'yarn'}), ('unknown_architecture_key', 7)])
def test_unsupported_config_refuses(key, value):
    with pytest.raises(DialectError):
        config_from_hf({**HF, key: value})


def test_mla_census_refuses_fractional_head_shards():
    from isoexec.models.qwen3_5_35b_a3b.profile import gemm_census
    cfg = config_from_hf(HF)
    assert gemm_census(cfg, tp=2, etp=1)
    # Total projection width divides four, but two heads cannot form four shards.
    with pytest.raises(ValueError, match='MLA head count'):
        gemm_census(cfg, tp=4, etp=1)


@pytest.mark.parametrize('theta', [float('nan'), float('inf'), float('-inf'), 0., -1.])
def test_mla_refuses_nonfinite_or_nonpositive_rotary_base(theta):
    from isoexec.schema.validate import SchemaValidationError
    with pytest.raises(SchemaValidationError, match='rope_theta'):
        config_from_hf({**HF, 'rope_theta': theta})


def test_sigmoid_bias_only_selects_and_batches_are_invariant():
    spec = config_from_hf(HF).layers[1][1]
    logits = torch.tensor([[4., 3., -2., -3.], [0., 0., 0., 0.]], requires_grad=True)
    bias = torch.tensor([0., 0., 10., 10.])
    result = sigmoid_noaux_bias_select(logits, spec, expert_bias=bias)
    assert result.indices[0].tolist() == [2, 3]
    assert result.indices[1].tolist() == [2, 3]
    selected = torch.sigmoid(logits[0, 2:])
    assert torch.equal(result.probs[0], selected / (selected.sum() + 1e-20) * 1.8)
    single = sigmoid_noaux_bias_select(logits[:1], spec, expert_bias=bias)
    assert torch.equal(single.probs[0], result.probs[0])
    result.probs[:, 0].sum().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[0, :2].count_nonzero() == 0


def test_tiny_glm_reference_forward_backward():
    from isoexec.tests.incumbent import build_unified_model
    from isoexec.ops.norms.reference import ref_rms
    from isoexec.tests.incumbent.bindings import reference_table
    from isoexec.tests.incumbent.bindings import OpBinding, OpTable
    cfg = config_from_hf(HF)
    ref = reference_table()
    entries = {name: ref[name] for name in ref.op_ids()}
    for name in ('norms.rms.pre_attn', 'norms.rms.pre_mlp', 'norms.rms.final'):
        entries[name] = OpBinding(ref_rms, 'ref.rms', pins={'convention': 'rms'})
    model = build_unified_model(cfg, OpTable(entries)).to_empty(device='cpu')
    torch.manual_seed(9)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if 'norm' in name:
                parameter.fill_(1)
            else:
                parameter.normal_(0, .1)
    tokens = torch.tensor([1, 2, 3, 4])
    seq = SequenceContext(torch.tensor([0, 1, 0, 1]), torch.tensor([0, 2, 4], dtype=torch.int32), 2)
    out = model(model.embed_input_ids(tokens), seq)
    assert out.shape == (4, 16) and torch.isfinite(out).all()
    out.float().square().mean().backward()
    for name, p in model.named_parameters():
        if 'mixer' in name:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_tiny_glm_logits_match_native_hf_architecture():
    transformers = pytest.importorskip('transformers')
    from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteForCausalLM
    from isoexec.tests.incumbent import build_unified_model
    from isoexec.ops.norms.reference import ref_rms
    from isoexec.tests.incumbent.bindings import reference_table
    from isoexec.tests.incumbent.bindings import OpBinding
    cfg = config_from_hf(HF)
    table = reference_table().with_entries({name: OpBinding(ref_rms, 'ref.rms', pins={'convention': 'rms'})
        for name in ('norms.rms.pre_attn', 'norms.rms.pre_mlp', 'norms.rms.final')})
    ours = build_unified_model(cfg, table).to_empty(device='cpu')
    native_cfg = transformers.Glm4MoeLiteConfig(**{**HF, 'pad_token_id': 0})
    native_cfg._attn_implementation = 'eager'
    native = Glm4MoeLiteForCausalLM(native_cfg).to(dtype=torch.bfloat16).eval()
    torch.manual_seed(102)
    with torch.no_grad():
        for name, param in ours.named_parameters():
            param.fill_(1) if 'norm' in name else param.normal_(0, .05)
        names = dict(ours.named_parameters())
        mapping = {physical: logical for logical, physical in hf_dialect_map(cfg).renames}
        for name, parameter in native.named_parameters():
            if name.endswith('mlp.experts.gate_up_proj'):
                index = int(name.split('.')[2])
                parameter.copy_(ours.lm.layers[index].mlp.gate_up_view())
            elif name.endswith('mlp.experts.down_proj'):
                index = int(name.split('.')[2])
                parameter.copy_(ours.lm.layers[index].mlp.down_view())
            else:
                parameter.copy_(names[mapping[name]])
        for name, buffer in native.named_buffers():
            if name.endswith('e_score_correction_bias'):
                buffer.copy_(names[mapping[name]])
        ids = torch.tensor([[1, 2, 3, 4, 5]])
        native_out = native(ids).logits.float()
        seq = SequenceContext(torch.arange(5), torch.tensor([0, 5], dtype=torch.int32), 5)
        actual = ours.compute_logits(ours(ours.embed_input_ids(ids[0]), seq)).unsqueeze(0)
    relative = (actual - native_out).norm() / native_out.norm()
    assert relative < .02, relative.item()
    assert torch.equal(actual.argmax(-1), native_out.argmax(-1))


@pytest.mark.parametrize('interleave', [None, True, False])
def test_glm_rotary_checkpoint_lane_order(interleave):
    """Check the actual projected lanes, not weak random end-logit agreement."""
    from isoexec.tests.incumbent.bindings import reference_table
    from isoexec.tests.incumbent.bindings import OpBinding
    raw = dict(HF)
    if interleave is not None:
        raw['rope_interleave'] = interleave
    cfg = config_from_hf(raw)
    expected_interleave = interleave is not False
    assert cfg.layers[0][0].rope_style == ('interleaved' if expected_interleave else 'neox')
    captured = {}
    def capture_rope(q, k, angles, *, style, rotary_dim, seq):
        captured.update(q=q.clone(), k=k.clone(), style=style)
        return q, k
    table = reference_table().with_entries({'rope.apply': OpBinding(capture_rope, 'test.capture')})
    from isoexec.tests.incumbent.mla import LatentAttention
    mixer = LatentAttention(cfg, cfg.layers[0][0], 'lm.layers.0', table, torch.device('cpu'))
    torch.manual_seed(471)
    with torch.no_grad():
        for name, param in mixer.named_parameters():
            param.fill_(1) if 'norm' in name else param.normal_(0, .2)
        x = torch.randn(3, cfg.hidden, dtype=torch.bfloat16)
        spec = mixer.spec
        q = mixer.mm(mixer.norm(mixer.mm(x, mixer.q_down), mixer.q_norm, mixer.eps), mixer.q_up)
        q = q.view(3, spec.num_q_heads, spec.head_dim)[..., spec.qk_nope_head_dim:]
        k = mixer.mm(x, mixer.kv_down)[..., spec.kv_lora_rank:].unsqueeze(1)
        if expected_interleave:
            # Independent explicit even/odd indexing, as released HF MLA uses.
            q = torch.cat((q[..., ::2], q[..., 1::2]), dim=-1)
            k = torch.cat((k[..., ::2], k[..., 1::2]), dim=-1)
        seq = SequenceContext(torch.tensor([0, 31, 511]), torch.tensor([0, 3], dtype=torch.int32), 3)
        mixer(x, seq)
    assert captured['style'] == 'neox'
    assert torch.equal(captured['q'], q)
    assert torch.equal(captured['k'], k)
