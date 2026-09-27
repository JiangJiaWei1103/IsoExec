import copy
import json
from pathlib import Path
import pytest
from isoexec.models.mimo_7b import import_hf, import_hf_report, hf_dialect_map
from isoexec.schema import sub_tensor_table
from isoexec.schema.kinds import mixer_sites
from isoexec.models.dialect import DialectError

RAW = json.loads((Path(__file__).parent / 'config.json').read_text())

def test_released_decoder_geometry_and_weight_coverage():
    cfg, report = import_hf_report(RAW)
    assert cfg.hidden == 4096 and len(cfg.layers) == 36 and cfg.mtp is None
    assert cfg.norm == 'rms' and cfg.rms_eps == 1e-5
    spec = cfg.layers[0][0]
    assert spec.qkv_bias and spec.qk_norm is None and spec.out_gate is None
    assert 'qk_norm' not in dict(mixer_sites(spec))
    mapping = hf_dialect_map(cfg)
    assert {x[0] for x in mapping.renames} == set(sub_tensor_table(cfg))
    assert 'MTP training unsupported' in report['num_nextn_predict_layers']

@pytest.mark.parametrize('key,value', [('use_sliding_window', True), ('use_mrope', True),
                                        ('hidden_act', 'gelu'), ('attention_bias', False),
                                        ('unknown_math', 1)])
def test_unsupported_numerics_refuse(key, value):
    raw = copy.deepcopy(RAW)
    raw[key] = value
    with pytest.raises(DialectError):
        import_hf(raw)

def test_import_does_not_mutate_checkpoint():
    raw = copy.deepcopy(RAW)
    import_hf(raw)
    assert raw == RAW

def test_biased_attention_forward_and_backward_without_qk_norm():
    import dataclasses
    import torch
    from isoexec.tests.incumbent.attention import Attention
    from isoexec.ops.mm.reference import ref_mm
    from isoexec.tests.incumbent.bindings import reference_table
    from isoexec.schema import SequenceContext
    cfg = import_hf(RAW)
    spec = dataclasses.replace(cfg.layers[0][0], num_q_heads=4, num_kv_heads=2, head_dim=8)
    cfg = dataclasses.replace(cfg, hidden=32, layers=((spec, cfg.layers[0][1]),))
    layer = Attention(cfg, spec, 'lm.layers.0', reference_table(), 'cpu')
    torch.manual_seed(7)
    with torch.no_grad():
        for p in layer.parameters():
            p.copy_(torch.randn_like(p) * 0.1)
    x = torch.randn(3, 32, dtype=torch.bfloat16, requires_grad=True)
    seq = SequenceContext(torch.arange(3), torch.tensor([0, 3], dtype=torch.int32), 3)
    seen = {}
    def core(q, k, v, *args):
        seen.update(q=q, k=k, v=v)
        return q + k.repeat_interleave(2, 1) + v.repeat_interleave(2, 1)
    layer.core = core
    y = layer(x, seq)
    assert 'norms.qk' not in layer.describe()
    assert torch.equal(seen['v'], (ref_mm(x, layer.v).view(3, 2, 8) + layer.v_bias.view(2, 8)))
    y.float().square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name in ('q_bias', 'k_bias', 'v_bias'):
        grad = getattr(layer, name).grad
        assert grad is not None and torch.count_nonzero(grad) > 0

def test_auxiliary_weight_allowlist_is_closed():
    from isoexec.models.mimo_7b.weights import hf_key_to_logical
    dmap = hf_dialect_map(import_hf(RAW))
    assert hf_key_to_logical('model.mtp_layers.0.input_proj.weight', dmap) is None
    for key in ('model.mtp_layers.0.unknown.weight', 'model.layers.0.self_attn.q_norm.weight'):
        with pytest.raises(DialectError):
            hf_key_to_logical(key, dmap)

def _decoder_logits_vs_hf_qwen2(base_table):
    """``(ours, hf)`` logits for the same tiny MiMo decoder, ours composed over ``base_table``.

    ONE harness for both cases below, so the only difference between them is the leaf dtype: the
    config, the seed, the weight transfer and the token ids are shared, and a divergence therefore
    has exactly one cause. Everything except the leaf plan is fp32 -- the HF side is an fp32 model
    and ours is ``.float()`` -- so the bf16 arm isolates the leaf rounding rather than mixing it
    with a bf16 forward.
    """
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from isoexec.tests.incumbent import build_unified_model
    from isoexec.ops.norms.reference import ref_rms
    from isoexec.tests.incumbent.bindings import OpBinding, OpTable
    from isoexec.schema import SequenceContext
    raw = dict(RAW, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
               num_key_value_heads=2, head_dim=8, intermediate_size=64, vocab_size=128)
    cfg = import_hf(raw)
    table = {op: base_table[op] for op in base_table.op_ids()}
    for op in ('norms.rms.pre_attn', 'norms.rms.pre_mlp', 'norms.rms.final'):
        table[op] = OpBinding(ref_rms, 'ref.rms', pins={'convention': 'rms'})
    model = build_unified_model(cfg, OpTable(table)).to_empty(device='cpu').float()
    hf_cfg = Qwen2Config(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                        vocab_size=128, rms_norm_eps=1e-5, rope_theta=640000,
                        tie_word_embeddings=False, attention_bias=True)
    hf_cfg._attn_implementation = 'eager'
    torch.manual_seed(173)
    hf = Qwen2ForCausalLM(hf_cfg).eval()
    with torch.no_grad():
        source = hf.state_dict()
        params = dict(model.named_parameters())
        for name, key in hf_dialect_map(cfg).renames:
            params[name].copy_(source[key])
        ids = torch.tensor([1, 17, 42, 91, 2])
        seq = SequenceContext(torch.arange(5), torch.tensor([0, 5], dtype=torch.int32), 5)
        actual = model.compute_logits(model(model.embed_input_ids(ids), seq))
        expected = hf(ids.unsqueeze(0)).logits[0]
    return actual, expected


def test_decoder_matches_independent_hf_qwen2_reference():
    """THE ARITHMETIC IS RIGHT: MiMo's released remote code inherits the ordinary Qwen2 decoder
    unchanged, so our composition and an independent HF Qwen2 must agree to fp32 round-off.

    fp32 LEAVES, deliberately. This case asks an ALGEBRAIC question of an fp32 HF model at a 2e-6
    tolerance, and the production leaf plan rounds every row-parallel leaf partial to bf16
    (``collectives.row_parallel``, o_proj and fc2) -- a real part of the contract, and a rounding
    this comparison is not about. Stating the same fixed 8-leaf tree with fp32 leaves keeps the op
    id and the tree and removes only that. The size of what it removes is not left to a comment:
    the test below measures it on the DEFAULT table, which is the composition every other test uses.
    """
    import torch
    from isoexec.tests.incumbent.bindings import reference_table
    actual, expected = _decoder_logits_vs_hf_qwen2(reference_table(leaf_dtype='fp32'))
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_production_leaf_rounding_perturbs_the_decoder_by_one_bf16_round():
    """THE PRODUCTION COMPOSITION'S LEAF ROUNDING IS THE SIZE WE BELIEVE, measured against the same
    independent oracle, on ``reference_table()`` exactly as every other test builds it.

    Without this case the only independent check of the reference decoder would run on a
    composition nothing ships, and the bf16 leaf rounding -- which every other reference test does
    carry -- would be unmeasured against anything outside this repo.

    The band, and why it is a band. The leaf tree sums eight fp32 partials and narrows each to bf16
    before folding, at o_proj and fc2 of both layers. bf16 carries 8 mantissa bits, so one narrowing
    is a relative perturbation of up to 2**-9 = 2.0e-3; the logits here reach 0.312, which puts a
    single round at ~6e-4 absolute, and the measured worst case is 4.9e-4. An UPPER bound alone
    would pass if the rounding silently stopped happening, so the lower bound is the half that keeps
    this a measurement: below 1e-4 the leaves are no longer being narrowed and the leaf plan is not
    what the composition says it is. Neither bound is a tolerance to widen -- a value outside them
    means the leaf plan changed, and the thing to do is find out why.
    """
    import torch
    from isoexec.tests.incumbent.bindings import reference_table
    # `reference_table()` with no argument: the leaf plan the module itself states, so if
    # REF_LEAF_DTYPE ever moves this case follows it instead of restating the old answer.
    actual, expected = _decoder_logits_vs_hf_qwen2(reference_table())
    worst = (actual - expected).abs().max().item()
    assert 1e-4 < worst < 1e-3, worst
    # And it is genuinely coarser than the algebraic case: the same comparison at that tolerance
    # fails, which is why the case above pins fp32 leaves rather than widening 2e-6 to cover both.
    with pytest.raises(AssertionError):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
