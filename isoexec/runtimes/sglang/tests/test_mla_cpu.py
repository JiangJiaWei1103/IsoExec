"""Native latent-pool transport geometry and initialization lifetime, without CUDA."""
from types import SimpleNamespace
import torch
from isoexec.runtimes.sglang.mla import LatentSGLangBinding
from isoexec.runtimes.sglang.bindings import step_facts


def test_native_latent_pool_is_zeroed_once_and_preserves_previous_tokens(monkeypatch):
    from isoexec.ops.attention import mla_absorbed as absorbed
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    monkeypatch.setattr(absorbed, 'absorb_query', lambda q, w: q)
    monkeypatch.setattr(absorbed, 'unabsorb_output', lambda o, w: o)
    captured = []
    def kernel(q, pe, cache, table, cu, lengths, max_q, max_k, **kwargs):
        captured.append((cache.clone(), table.clone(), cu.clone(), lengths.clone()))
        return q
    monkeypatch.setattr(absorbed, 'absorbed_kernel', kernel)
    class Pool:
        dtype = torch.bfloat16
        def __init__(self):
            self.buffer = torch.full((48, 1, 576), float('nan'), dtype=self.dtype)
        def get_key_buffer(self, layer_id):
            assert layer_id == 0
            return self.buffer
        def set_mla_kv_buffer(self, layer, loc, latent, rope):
            self.buffer[loc] = torch.cat((latent, rope), dim=-1)
    pool = Pool()
    binding = LatentSGLangBinding()
    binding.bind('lm.layers.0', SimpleNamespace(layer_id=0))
    request_map = torch.arange(32).reshape(2, 16)
    fb = SimpleNamespace(forward_mode=SimpleNamespace(name='EXTEND'), batch_size=2,
        input_ids=torch.tensor([1,2,3]), req_pool_indices=torch.tensor([0,1]),
        seq_lens=torch.tensor([2,1], dtype=torch.int32), seq_lens_cpu=[2,1],
        out_cache_loc=torch.tensor([0,1,16]), positions=torch.tensor([0,1,0]),
        extend_seq_lens_cpu=[2,1], extend_prefix_lens_cpu=[0,0])
    binding.begin_step(step_facts(fb), pool, request_map, 16)
    q = torch.ones(3, 2, 512, dtype=torch.bfloat16)
    c = torch.full((3,512), 2., dtype=torch.bfloat16)
    rope = torch.full((3,64), 3., dtype=torch.bfloat16)
    binding.run_mla(q, rope[:,None], c, rope, None, None, None, 1., layer_ref='lm.layers.0')
    assert torch.isfinite(pool.buffer).all()
    assert torch.count_nonzero(pool.buffer[2:16]) == 0
    assert torch.equal(captured[0][1], torch.tensor([[0],[1]], dtype=torch.int32))
    assert captured[0][2].tolist() == [0,2,3]
    pool.buffer[5].fill_(7.)
    # Captured decode may reuse warmed native storage, but cannot initialize a
    # new allocation from inside capture (the fill would replay every step).
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    binding.run_mla(q, rope[:,None], c, rope, None, None, None, 1., layer_ref='lm.layers.0')
    assert torch.all(pool.buffer[5] == 7.)
    assert binding.calls == 2
    pool.buffer = pool.buffer.clone()
    import pytest
    from isoexec.runtimes.engine_ops import BindingError
    with pytest.raises(BindingError, match='initialized before capture'):
        binding.run_mla(q, rope[:,None], c, rope, None, None, None, 1., layer_ref='lm.layers.0')


