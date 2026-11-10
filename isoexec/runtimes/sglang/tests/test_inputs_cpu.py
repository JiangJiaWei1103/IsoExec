"""SGLang batch facts the native model reads before its graph runs."""

from types import SimpleNamespace

import pytest
import torch

from isoexec.runtimes.engine_ops import BindingError


def test_attention_dp_padding_is_not_a_request_token(monkeypatch):
    pytest.importorskip("sglang")
    from sglang.srt import runtime_context
    from sglang.srt.model_executor import forward_context

    from isoexec.runtimes.sglang._inputs import step_state

    backend = SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=torch.arange(32).view(2, 16)),
                              token_to_kv_pool=object())
    monkeypatch.setattr(forward_context, "get_attn_backend", lambda: backend)
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: SimpleNamespace(attn_dcp_size=1))
    # One 1-token request, padded to the attention-TP2 multiple by SGLang's MLP sync.
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(name="EXTEND"), batch_size=1, input_ids=torch.tensor([5, 0]),
        positions=torch.tensor([0, 0]), req_pool_indices=torch.tensor([1]), req_pool_indices_cpu=[1],
        seq_lens=torch.tensor([1]), seq_lens_cpu=[1], extend_seq_lens_cpu=[1], extend_prefix_lens_cpu=[0],
        out_cache_loc=torch.tensor([7, 0]), out_cache_loc_is_physical=False, global_num_tokens_cpu=[2, 2],
    )
    state = step_state(batch, page_size=16)
    assert state.tokens == 1
    assert state.write_loc.loc.tolist() == [7]

    batch.global_num_tokens_cpu = None
    with pytest.raises(BindingError, match="do not cover"):
        step_state(batch, page_size=16)

